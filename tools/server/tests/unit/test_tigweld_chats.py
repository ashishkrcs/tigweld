import os
import random
import shutil
import tempfile

import pytest
from utils import *

# the switches TIGWELD_SKIP_COMPACTED, TIGWELD_KEEP_SPLITS and TIGWELD_LOOP_GUARD

server = ServerPreset.tinyllama2()

# a reply is the text between two special tokens
TEMPLATE = (
    "{{ bos_token }}"
    "{% for m in messages %}"
    "{% if m['role'] == 'assistant' %}{{ m['content'] + eos_token }}{% else %}{{ '[' + m['content'] + ']' }}{% endif %}"
    "{% endfor %}"
)

TAG_SAVE = "saving prompt with length"


def rand_tokens(seed: int, n: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(10, 500) for _ in range(n)]


def read_log() -> str:
    with open(server.log_path, encoding="utf-8", errors="replace") as f:
        return f.read()


def process_prompt(prompt):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    return res.body["timings"]


def chat(messages, **kwargs):
    res = server.make_request("POST", "/chat/completions", data={
        "messages": messages,
        "cache_prompt": True,
        **kwargs,
    })
    assert res.status_code == 200, res.body
    return res.body


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 1
    server.n_ctx = 2048
    server.n_batch = 512
    server.n_predict = 1024
    server.temperature = 0.0
    server.debug = True
    server.cache_ram = 100
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    if "TIGWELD_TINY_MODEL" in os.environ:
        server.model_hf_repo = None
        server.model_file = os.environ["TIGWELD_TINY_MODEL"]
    yield
    server.stop()
    os.unlink(server.log_path)


@pytest.mark.parametrize("skip", [0, 1])
def test_skip_compacted(monkeypatch, skip):
    monkeypatch.setenv("TIGWELD_SKIP_COMPACTED", str(skip))
    server.start()

    head = rand_tokens(1, 100)
    tail = rand_tokens(2, 150)

    # the middle is replaced by a short summary
    process_prompt(head + rand_tokens(3, 500) + tail)
    timings = process_prompt(head + rand_tokens(4, 30) + tail)
    assert timings["cache_n"] == len(head)

    server.stop()
    assert read_log().count(TAG_SAVE) == 1 - skip


@pytest.mark.parametrize("skip", [0, 1])
def test_skip_compacted_other_chat(monkeypatch, skip):
    monkeypatch.setenv("TIGWELD_SKIP_COMPACTED", str(skip))
    server.start()

    head = rand_tokens(1, 100)
    chat_a = head + rand_tokens(3, 500)
    chat_b = head + rand_tokens(4, 200)

    # another chat with the same system prompt: the old one is still needed
    process_prompt(chat_a)
    process_prompt(chat_b)
    timings = process_prompt(chat_a + [7, 8, 9])
    assert timings["cache_n"] == len(chat_a)


def test_needed_state_is_not_dropped_to_make_room():
    # room for one of the two states, the longer one is worth more
    server.cache_ram = 1
    server.start()

    chat_a = rand_tokens(5, 1100)
    chat_b = rand_tokens(6, 700)

    process_prompt(chat_a)
    process_prompt(chat_b)
    timings = process_prompt(chat_a + [7, 8, 9])
    assert timings["cache_n"] == len(chat_a)


def tokenize(text: str) -> list[int]:
    res = server.make_request("POST", "/tokenize", data={"content": text})
    assert res.status_code == 200
    return res.body["tokens"]


def start_chat(messages, text):
    # the model must write the text without the tokens that the tokenizer uses for it
    banned = [tok for tok in tokenize(text) if tok >= 259 and tok not in tokenize(" ")]
    body = chat(messages, max_tokens=300, grammar=f'root ::= "{text}"', logit_bias=[[tok, False] for tok in banned])
    choice = body["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert choice["message"]["content"] == text

    messages += [{"role": "assistant", "content": text}, {"role": "user", "content": "And then"}]
    return body


REPLIES = [
    "once upon a time there was a little girl named lily",
    "she liked to play with her big red ball in the park",
    "one day she saw a small dog and wanted to play with him",
]


@pytest.mark.parametrize("keep", [0, 1])
def test_keep_splits(monkeypatch, keep):
    monkeypatch.setenv("TIGWELD_KEEP_SPLITS", str(keep))
    server.chat_template = TEMPLATE
    server.jinja = True
    server.start()

    messages = [{"role": "user", "content": "Tell me a story"}]
    for text in REPLIES:
        body = start_chat(messages, text)
        n_memory = body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"] - 1

        # reads the reply again without the switch
        timings = chat(messages, max_tokens=1)["timings"]
        if keep:
            assert timings["cache_n"] == n_memory
        else:
            assert timings["cache_n"] < n_memory


def test_keep_splits_after_restart(monkeypatch):
    monkeypatch.setenv("TIGWELD_KEEP_SPLITS", "1")
    server.chat_template = TEMPLATE
    server.jinja = True
    server.cache_disk = tempfile.mkdtemp(prefix="llama_cache_disk_")
    server.cache_disk_min_tokens = 0

    try:
        server.start()
        messages = [{"role": "user", "content": "Tell me a story"}]
        start_chat(messages, REPLIES[0])
        body = start_chat(messages, REPLIES[1])
        server.stop()

        # the first reply is in the saved chat, behind the second one there is no end
        server.start()
        timings = chat(messages, max_tokens=1)["timings"]
        assert timings["cache_n"] >= body["usage"]["prompt_tokens"]
    finally:
        shutil.rmtree(server.cache_disk, ignore_errors=True)


@pytest.mark.parametrize("window", [0, 64])
def test_loop_guard(monkeypatch, window):
    monkeypatch.setenv("TIGWELD_LOOP_GUARD", str(window))
    with open("../../../models/templates/Qwen-QwQ-32B.jinja", encoding="utf-8") as f:
        template = f.read()
    # the tokenizer of the tiny model writes the tag alone with a space in front of it
    server.chat_template = template.replace("\\n<think>", "\\n <think>")
    assert server.chat_template != template
    server.jinja = True
    server.reasoning_format = "deepseek"
    server.start()

    # one piece of a word again and again
    body = chat([{"role": "user", "content": "Hi"}], max_tokens=300, logit_bias=[[tokenize("day")[-1], 100.0]])
    message = body["choices"][0]["message"]
    server.stop()

    assert message["reasoning_content"]
    if window:
        assert len(message["reasoning_content"]) < len(message["content"])
        assert "the thinking goes in circles" in read_log()
    else:
        assert not message["content"]
        assert "the thinking goes in circles" not in read_log()
