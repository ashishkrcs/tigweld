import os
import random
import re
import shutil
import tempfile

import pytest
from utils import *

# the switches TIGWELD_SKIP_COMPACTED, TIGWELD_CKPT_SYSTEM, TIGWELD_KEEP_SPLITS and TIGWELD_LOOP_GUARD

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


@pytest.mark.parametrize("step", [0, 400])
def test_start_of_a_long_saved_chat(monkeypatch, step):
    monkeypatch.setenv("TIGWELD_CKPT_SYSTEM", str(step))
    server.n_ctx = 4096
    server.start()

    head = rand_tokens(1, 300)
    chat_a = head + rand_tokens(2, 1500)

    process_prompt(chat_a)
    process_prompt(rand_tokens(3, 400))

    # less than 25% of the saved chat is needed, it stays in the cache
    timings = process_prompt(head + rand_tokens(4, 200))
    assert timings["cache_n"] == (len(head) if step else 0)
    timings = process_prompt(chat_a + [7, 8, 9])
    assert timings["cache_n"] == len(chat_a)


@pytest.mark.parametrize("step", [0, 400])
def test_same_chat_without_its_last_tokens(monkeypatch, step):
    monkeypatch.setenv("TIGWELD_CKPT_SYSTEM", str(step))
    server.n_ctx = 4096
    server.start()

    # the client drops the old thinking: the same chat goes on, there is nothing to save
    chat_a = rand_tokens(1, 2000)
    process_prompt(chat_a)
    timings = process_prompt(chat_a[:-300] + rand_tokens(2, 100))
    assert timings["cache_n"] == len(chat_a) - 300

    server.stop()
    assert read_log().count(TAG_SAVE) == 0


def words(seed: int, n: int) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(["red", "blue", "dog", "cat", "tree", "house", "sun", "moon", "car", "road"]) for _ in range(n))


TEMPLATE_SYSTEM = (
    "{{ bos_token }}"
    "{% for m in messages %}<start_of_turn>{{ m['role'] }}\n{{ m['content'] }}<end_of_turn>\n{% endfor %}"
    "{% if add_generation_prompt %}<start_of_turn>assistant\n{% endif %}"
)


# the model can only go back to a checkpoint
def use_swa_model():
    server.model_hf_repo = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
    server.model_hf_file = None
    server.model_file = os.environ.get("TIGWELD_TINY_SWA_MODEL")
    if server.model_file:
        server.model_hf_repo = None
    server.override_kv = "gemma3.attention.sliding_window=int:64"
    server.n_batch = 64
    server.n_ubatch = 64
    server.n_ctx = 4096
    server.jinja = True
    server.chat_template = TEMPLATE_SYSTEM


def new_session(system: str, user: str = "Hello"):
    return chat([{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens=1)["timings"]


@pytest.mark.parametrize("step", [0, 400])
def test_checkpoints_in_the_system_prompt(monkeypatch, step):
    monkeypatch.setenv("TIGWELD_CKPT_SYSTEM", str(step))
    use_swa_model()
    server.start()

    head = words(1, 750)
    new_session(head + " " + words(2, 300))
    n_step = new_session(head + " " + words(3, 300))["cache_n"]
    n_fork = new_session(head + " " + words(4, 300))["cache_n"]
    n_same = new_session(head + " " + words(4, 300), "Good morning")["cache_n"]

    if step:
        # the second chat goes back to a checkpoint and makes a new one where it leaves the first chat
        assert step <= n_step < step + server.n_batch
        assert 750 <= n_fork < 760
    else:
        assert n_step == 0 and n_fork == 0
    assert n_same > 1050


def test_start_of_a_long_saved_chat_swa(monkeypatch):
    monkeypatch.setenv("TIGWELD_CKPT_SYSTEM", "400")
    use_swa_model()
    server.start()

    head = words(1, 400)
    long_text = words(2, 2000)
    n_long = new_session(head, long_text)["prompt_n"]
    new_session(words(3, 300))

    timings = new_session(head, "Hello")
    assert timings["cache_n"] >= 400
    timings = new_session(head, long_text)
    assert timings["prompt_n"] < 100 and timings["cache_n"] > n_long - 100


# most of the old chat is common, but its end is long
@pytest.mark.parametrize("same_system", [False, True])
def test_end_of_the_other_chat_is_kept(monkeypatch, same_system):
    monkeypatch.setenv("TIGWELD_CKPT_SYSTEM", "400")
    use_swa_model()
    server.start()

    head = words(1, 1500)
    end = words(2, 1200)
    chat_a = (head, end) if same_system else (head + " " + end, "Hello")
    chat_b = (head, "Hello") if same_system else (head + " " + words(3, 300), "Hello")

    n_a = new_session(*chat_a)["prompt_n"]
    assert new_session(*chat_b)["cache_n"] >= 1500 - 400
    for _ in range(2):
        timings = new_session(*chat_a)
        assert timings["cache_n"] > n_a - 100
        timings = new_session(*chat_b)
        assert timings["prompt_n"] < 100


def test_system_checkpoints_on_disk(monkeypatch, tmp_path):
    monkeypatch.setenv("TIGWELD_CKPT_SYSTEM", "400")
    use_swa_model()
    server.cache_disk = str(tmp_path)
    server.start()

    head = words(1, 1500)
    n_a = new_session(head + " " + words(2, 1300))["prompt_n"]
    # the task that made the checkpoints is not the last one
    new_session(head + " " + words(2, 1300), "Good morning")
    server.stop()

    server.start()
    timings = new_session(head + " " + words(3, 300))
    assert timings["cache_n"] >= 1500 - 400
    timings = new_session(head + " " + words(2, 1300), "Good morning")
    assert timings["cache_n"] > n_a - 100


def fixed_start_chats():
    # clients often start each chat with the same text, so two chats have a bit more than the system prompt in common
    fixed = words(7, 200)
    return (fixed + " " + words(2, 1200), fixed + " Hello")


@pytest.mark.parametrize("disk", [False, True])
def test_same_start_of_the_user_message(monkeypatch, tmp_path, disk):
    monkeypatch.setenv("TIGWELD_CKPT_SYSTEM", "400")
    use_swa_model()
    if disk:
        server.cache_disk = str(tmp_path)
        server.cache_disk_min_tokens = 100
    server.start()

    head = words(1, 1500)
    user_a, user_b = fixed_start_chats()
    n_a = new_session(head, user_a)["prompt_n"]
    assert new_session(head, user_b)["cache_n"] >= 1500
    if disk:
        server.stop()
        server.start()
    for _ in range(2):
        timings = new_session(head, user_a)
        assert timings["cache_n"] > n_a - 100
        timings = new_session(head, user_b)
        assert timings["prompt_n"] < 100


@pytest.mark.parametrize("n_ckpt", [2, 3, 5])
def test_few_checkpoints(monkeypatch, n_ckpt):
    monkeypatch.setenv("TIGWELD_CKPT_SYSTEM", "100")
    monkeypatch.setenv("LLAMA_ARG_CTX_CHECKPOINTS", str(n_ckpt))
    use_swa_model()
    server.start()

    # the checkpoint at the end of the system prompt stays, there are many more in front of it
    head = words(1, 1500)
    new_session(head, words(2, 600))
    messages = [{"role": "system", "content": head}, {"role": "user", "content": words(2, 600)}]
    for i in range(4):
        messages += [{"role": "assistant", "content": words(10 + i, 150)}, {"role": "user", "content": words(20 + i, 150)}]
        assert chat(messages, max_tokens=1)["timings"]["cache_n"] >= 1500 + 600
    assert new_session(head)["cache_n"] >= 1500


def test_first_request_with_two_user_messages(monkeypatch):
    monkeypatch.setenv("TIGWELD_CKPT_SYSTEM", "400")
    use_swa_model()
    server.start()

    head = {"role": "system", "content": words(1, 1500)}
    chat([head, {"role": "user", "content": words(2, 100)}, {"role": "user", "content": words(3, 300)}], max_tokens=1)
    assert new_session(head["content"])["cache_n"] >= 1500


def test_fork_after_a_later_user_message(monkeypatch):
    monkeypatch.setenv("TIGWELD_CKPT_SYSTEM", "400")
    use_swa_model()
    server.start()

    head = [{"role": "system", "content": words(1, 1000)}, {"role": "user", "content": words(2, 100)}, {"role": "assistant", "content": words(3, 100)}]
    end_a = [{"role": "user", "content": words(4, 1200)}]
    end_b = [{"role": "user", "content": words(5, 100)}]
    n_a = chat(head + end_a, max_tokens=1)["timings"]["prompt_n"]
    assert chat(head + end_b, max_tokens=1)["timings"]["cache_n"] >= 1200
    assert chat(head + end_a, max_tokens=1)["timings"]["cache_n"] > n_a - 100
    assert chat(head + end_b, max_tokens=1)["timings"]["prompt_n"] < 100


# the RAM has room for one of the two chats
def test_chats_with_the_same_start_do_not_fit(monkeypatch, tmp_path):
    monkeypatch.setenv("TIGWELD_CKPT_SYSTEM", "400")
    server.n_ctx = 4096
    server.cache_ram = 2
    server.cache_disk = str(tmp_path)
    server.cache_disk_min_tokens = 100
    server.start()

    head = rand_tokens(1, 600)
    chat_a = head + rand_tokens(2, 1300)
    chat_b = rand_tokens(3, 1800)

    process_prompt(chat_a)
    process_prompt(chat_b)
    # takes the start of the first chat, the second one must not be lost for that
    timings = process_prompt(head + rand_tokens(4, 200))
    assert timings["cache_n"] == len(head)
    for prompt in [chat_b, chat_a, chat_b]:
        timings = process_prompt(prompt + [7, 8, 9])
        assert timings["cache_n"] >= len(prompt)


# no chat fits into the RAM, and the files have room for three chats. The save of the open chat must not remove the file that is needed next
def test_needed_file_is_not_removed_to_make_room(monkeypatch, tmp_path):
    monkeypatch.setenv("TIGWELD_KV_RAM_MIN_MIB", "100000000")
    server.cache_disk = str(tmp_path)
    server.cache_disk_max_size = 2
    server.cache_disk_min_tokens = 100
    server.start()

    chats = [rand_tokens(i, 950) for i in range(4)]
    for prompt in chats:
        process_prompt(prompt)
    sizes = [f.stat().st_size for f in tmp_path.glob("*.cache")]
    assert len(sizes) == 3 and sum(sizes) <= 2 * 1024 * 1024 < sum(sizes) + min(sizes)

    # the oldest one
    timings = process_prompt(chats[0] + [7, 8, 9])
    assert timings["cache_n"] >= len(chats[0])
    # its place came from the next one
    timings = process_prompt(chats[1] + [7, 8, 9])
    assert timings["cache_n"] == 0


# the checkpoints inside of a batch are at the same tokens as the ones that end a batch, and hold the same state
def test_late_checkpoints(monkeypatch):
    system = {"role": "system", "content": words(1, 900)}
    long_chat = [system, {"role": "user", "content": words(2, 300)}, {"role": "assistant", "content": words(3, 30)}]
    chats = [
        long_chat[:2],
        [system, {"role": "user", "content": words(4, 70)}],
        long_chat + [{"role": "user", "content": words(5, 90)}],
        long_chat + [{"role": "user", "content": words(6, 20)}],
        long_chat[:2],
    ]
    runs = []
    for late in ["0", "1"]:
        monkeypatch.setenv("TIGWELD_CKPT_LATE", late)
        use_swa_model()
        server.n_batch = 256
        server.server_metrics = True
        server.start()

        def answer(messages, **kwargs):
            res = chat(messages, max_tokens=8, temperature=0.0, logprobs=True, top_logprobs=1, **kwargs)
            return res["timings"]["cache_n"], [(t["id"], t["logprob"]) for t in res["choices"][0]["logprobs"]["content"]]

        cached = [answer(c) for c in chats]
        res = server.make_request("GET", "/metrics")
        n_decode = int(re.search(r"^llamacpp:n_decode_total (\d+)", res.body, re.M)[1])
        for i, c in enumerate(chats):
            _, fresh = answer(c, cache_prompt=False)
            assert [t for t, _ in cached[i][1]] == [t for t, _ in fresh]
            # another split into batches changes the last digits
            assert [p for _, p in cached[i][1]] == pytest.approx([p for _, p in fresh], abs=0.1)
        server.stop()
        runs.append(([n for n, _ in cached], n_decode))

    assert runs[1][0] == runs[0][0] and min(runs[1][0][1:]) >= 900
    assert runs[1][1] <= runs[0][1] - len(chats)


def test_stop_during_an_answer(monkeypatch, tmp_path):
    use_swa_model()
    server.n_predict = -1
    server.cache_disk = str(tmp_path)
    server.cache_disk_min_tokens = 0
    server.start()

    messages = [{"role": "system", "content": words(1, 1000)}, {"role": "user", "content": "Hello"}]
    n_chunks = 0
    try:
        for _ in server.make_stream_request("POST", "/chat/completions", data={
            "messages": messages,
            "stream": True,
            "cache_prompt": True,
            "max_tokens": 2500,
            "ignore_eos": True,
        }):
            n_chunks += 1
            if n_chunks == 40:
                server.stop()
    except requests.exceptions.RequestException:
        pass
    assert n_chunks >= 40 and server.process is None

    server.start()
    assert chat(messages, max_tokens=1)["timings"]["prompt_n"] < 100
