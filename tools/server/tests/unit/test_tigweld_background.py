import http.client
import json
import os
import random
import re
import socket
import tempfile
import threading
import time

import pytest
from utils import *

# the switch TIGWELD_BACKGROUND=min[-max]: a request that is not part of a chat gives the slot to a chat, then it goes on

server = ServerPreset.tinyllama2()

QUIET_S = 2
N_MIN = 1000
N_JOB = 4000


def rand_tokens(seed: int, n: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(10, 500) for _ in range(n)]


def read_log() -> str:
    with open(server.log_path, encoding="utf-8", errors="replace") as f:
        return f.read()


def wait_for(cond, timeout: float = 30.0):
    t_end = time.time() + timeout
    while not cond():
        assert time.time() < t_end, "timeout"
        time.sleep(0.01)


# a streamed request in its own thread
class Stream(threading.Thread):
    def __init__(self, data: dict, path: str = "/completion"):
        super().__init__(daemon=True)
        self.times: list[float] = []
        self.events: list[dict] = []
        self.closed = False
        self.t_start = time.time()
        self.conn = http.client.HTTPConnection(server.server_host, server.server_port)
        self.conn.request("POST", path, json.dumps({**data, "stream": True}), {"Content-Type": "application/json"})
        self.start()

    def run(self):
        try:
            response = self.conn.getresponse()
            assert response.status == 200, response.read()
            for line in response:
                if line.startswith(b"data: ") and b"[DONE]" not in line:
                    self.events.append(json.loads(line[6:]))
                    self.times.append(time.time())
        except (OSError, http.client.HTTPException):
            assert self.closed

    @property
    def tokens(self) -> list[int]:
        return [t for e in self.events for t in e.get("tokens", [])]

    def close(self):
        self.closed = True
        self.conn.sock.shutdown(socket.SHUT_RDWR)

    def finish(self) -> dict:
        self.join(60)
        assert not self.is_alive()
        assert self.events[-1]["stop"], self.events[-1]
        return self.events[-1]


def use_swa_model():
    server.model_hf_repo = "ggml-org-dev/tinygemma3-GGUF:Q8_0"
    server.model_hf_file = None
    server.model_file = os.environ.get("TIGWELD_TINY_SWA_MODEL")
    if server.model_file:
        server.model_hf_repo = None
    server.override_kv = "gemma3.attention.sliding_window=int:64,gemma3.context_length=int:8192"
    server.no_mmproj = True


# recurrent layers, attention that reads some of the tokens, and a layer for the drafts. make_tiny_nemochonk.py makes it
def use_hybrid_model(monkeypatch, drafts: bool = True):
    server.model_file = os.environ.get("TIGWELD_TINY_HYBRID_MODEL")
    if server.model_file is None:
        pytest.skip("TIGWELD_TINY_HYBRID_MODEL is not set")
    server.model_hf_repo = None
    server.override_kv = None
    if drafts:
        server.spec_type = "draft-mtp"
        server.spec_draft_n_max = 2
        monkeypatch.setenv("TIGWELD_SPEC_MERGE", "1")
        monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_SAMPLING", "probabilistic")


def job(prompt=None, **kwargs) -> dict:
    return {"prompt": prompt or rand_tokens(1, 50), "n_predict": N_JOB, "ignore_eos": True, "cache_prompt": True, **kwargs}


def chat(prompt=None, **kwargs) -> dict:
    res = server.make_request("POST", "/completion", data={"prompt": prompt or rand_tokens(2, 60), "n_predict": 8, "cache_prompt": True, **kwargs})
    assert res.status_code == 200, res.body
    return res.body


@pytest.fixture(autouse=True)
def create_server(monkeypatch):
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 1
    server.n_ctx = 8192
    server.override_kv = "llama.context_length=int:8192"
    server.n_batch = 64
    server.n_predict = -1
    server.temperature = 0.0
    server.server_metrics = True
    server.cache_ram = 100
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)
    if "TIGWELD_TINY_MODEL" in os.environ:
        server.model_hf_repo = None
        server.model_file = os.environ["TIGWELD_TINY_MODEL"]
    monkeypatch.setenv("TIGWELD_BACKGROUND", str(N_MIN))
    monkeypatch.setenv("TIGWELD_BACKGROUND_QUIET_S", str(QUIET_S))
    yield
    server.stop()
    os.unlink(server.log_path)


@pytest.mark.parametrize("on", [False, True])
def test_chat_goes_first(monkeypatch, on):
    if not on:
        monkeypatch.delenv("TIGWELD_BACKGROUND")
    server.start()

    background = Stream(job())
    wait_for(lambda: len(background.events) > 100)
    chat()
    assert background.finish()["timings"]["predicted_n"] == N_JOB

    # it waits until the chat has been quiet for some time, the log has one decimal
    pauses = [float(t) for t in re.findall(r"goes on after a pause of (.*) s,", read_log())]
    assert read_log().count("paused at") == len(pauses) == (1 if on else 0)
    assert all(QUIET_S <= t < QUIET_S + 2 for t in pauses)


@pytest.mark.parametrize("model", ["llama", "swa", "hybrid"])
@pytest.mark.parametrize("kind", ["greedy", "sampled", "drafts"])
@pytest.mark.parametrize("reading", [False, True])
def test_same_text(monkeypatch, model, kind, reading):
    if model == "swa":
        use_swa_model()
    if model == "hybrid":
        use_hybrid_model(monkeypatch, drafts=kind == "drafts")
    elif kind == "drafts":
        # the model is its own drafter, so it needs its own state to be right
        server.spec_type = "draft-simple"
        server.model_draft = server.model_file
        server.model_draft_hf_repo = None if server.model_file else server.model_hf_repo
    server.start()

    data = job(rand_tokens(1, 3000 if reading else 50), n_predict=3000, return_progress=reading, return_tokens=True)
    if kind == "sampled":
        data |= {"temperature": 0.8, "seed": 42, "repeat_penalty": 1.1}
    background = Stream(data)
    n_pauses = 1 if reading else 3
    for i in range(n_pauses):
        n = len(background.events)
        wait_for(lambda: len(background.events) > n + (2 if reading else 100))
        chat(rand_tokens(10 + i, 200))
        assert background.is_alive()
    paused = background.finish()

    # nothing was computed twice
    log = read_log()
    n_paused = re.findall(r"paused at (\d+) tokens", log)
    assert re.findall(r"goes on after a pause of .* s, (\d+) of (\d+) tokens are there", log) == [(n, n) for n in n_paused]
    assert len(n_paused) == n_pauses
    assert all((int(n) < len(data["prompt"])) == reading for n in n_paused)
    assert "recomputed" not in log
    assert paused["timings"]["prompt_n"] == len(data["prompt"])
    assert paused["timings"]["predicted_n"] == data["n_predict"]

    # the pauses are not in the timings
    assert paused["timings"]["prompt_ms"] + paused["timings"]["predicted_ms"] < 1000 * (background.times[-1] - background.t_start - n_pauses * (QUIET_S - 0.5))

    server.stop()
    server.start()
    full = Stream(data)
    timings = full.finish()["timings"]

    # the cells of the window can have another order after a pause, so the sums are rounded in another way
    # this model has 8 bits, there it can change a token some time later
    n_same = len(full.tokens)
    if model == "swa" and (kind != "greedy" or reading):
        n_same = max(0, int(n_paused[0]) - len(data["prompt"])) + 16
    assert background.tokens[:n_same] == full.tokens[:n_same]

    assert (timings.get("draft_n", 0) > 0) == (kind == "drafts")
    if kind == "drafts":
        rates = [t["draft_n_accepted"] / t["draft_n"] for t in (paused["timings"], timings)]
        assert rates[0] == pytest.approx(rates[1], abs=0.02)


# the job can start like the chat, or repeat all of it
@pytest.mark.parametrize("model", ["llama", "hybrid"])
@pytest.mark.parametrize("n_same", [0, 200, 500])
@pytest.mark.parametrize("first", ["chat", "job"])
def test_chat_keeps_its_state(monkeypatch, model, first, n_same):
    if model == "hybrid":
        use_hybrid_model(monkeypatch)
    server.start()
    prompt = rand_tokens(3, 500)

    if first == "chat":
        chat(prompt)
    background = Stream(job(prompt[:n_same] + rand_tokens(1, 50)))
    wait_for(lambda: len(background.events) > 100)
    if first == "job":
        chat(prompt)
        n = len(background.events)
        wait_for(lambda: len(background.events) > n + 100)

    # the job took the slot in between
    res = chat(prompt + rand_tokens(4, 30))
    assert background.is_alive()
    assert read_log().count("goes on after a pause") == (1 if first == "job" else 0)
    # a recurrent state can only go back to a checkpoint, the last one is 4 tokens before the end
    assert res["timings"]["cache_n"] == len(prompt) - (4 if model == "hybrid" else 0)
    assert background.finish()["timings"]["predicted_n"] == N_JOB


# a side turn has all of the chat, then the chat goes on without it
@pytest.mark.parametrize("model", ["llama", "swa", "hybrid"])
@pytest.mark.parametrize("n_job", [0, 20, 300])
def test_chat_goes_on_after_a_side_turn(monkeypatch, tmp_path, model, n_job):
    if model == "swa":
        use_swa_model()
    if model == "hybrid":
        use_hybrid_model(monkeypatch)
    monkeypatch.setenv("TIGWELD_CKPT_SYSTEM", "1024")
    server.cache_disk = str(tmp_path)
    server.start()

    prompt = rand_tokens(3, 500)
    answer = chat(prompt, return_tokens=True, n_predict=100, ignore_eos=True)["tokens"]
    if n_job > 0:
        Stream(job(prompt + answer + rand_tokens(1, n_job), n_predict=N_MIN)).finish()
    res = chat(prompt + answer + rand_tokens(4, 30))
    assert res["timings"]["cache_n"] >= len(prompt) + len(answer) - 2


# the file of a chat has all of its state
@pytest.mark.parametrize("model", ["llama", "swa", "hybrid"])
def test_same_text_after_a_restart(monkeypatch, tmp_path, model):
    if model == "swa":
        use_swa_model()
    if model == "hybrid":
        use_hybrid_model(monkeypatch)
    monkeypatch.setenv("TIGWELD_CKPT_SYSTEM", "1024")

    texts = []
    for restart in (False, True):
        server.cache_disk = str(tmp_path / str(restart))
        os.mkdir(server.cache_disk)
        server.cache_disk_min_tokens = 0
        server.start()
        prompt = rand_tokens(3, 500)
        prompt += chat(prompt, return_tokens=True, n_predict=100, ignore_eos=True)["tokens"]
        if restart:
            server.stop()
            server.start()
        res = chat(prompt + rand_tokens(4, 30), return_tokens=True, n_predict=200, ignore_eos=True)
        assert res["timings"]["cache_n"] >= len(prompt) - 2
        texts.append(res["tokens"])
        server.stop()
    assert texts[0] == texts[1]


# the state goes from the slot to its file and back, it is never in the RAM as a whole
@pytest.mark.parametrize("model", ["llama", "swa", "hybrid"])
def test_same_text_without_room_in_the_ram(monkeypatch, tmp_path, model):
    if model == "swa":
        use_swa_model()
    if model == "hybrid":
        use_hybrid_model(monkeypatch)
    monkeypatch.setenv("TIGWELD_CKPT_SYSTEM", "1024")
    monkeypatch.setenv("TIGWELD_RAM_KEEP_MIB", "100000000")

    texts = []
    for switch in (False, True):
        server.cache_disk = str(tmp_path / str(switch))
        os.mkdir(server.cache_disk)
        server.cache_disk_min_tokens = 0
        server.start()
        prompt = rand_tokens(3, 500)
        prompt += chat(prompt, return_tokens=True, n_predict=100, ignore_eos=True)["tokens"]
        n_files = len(os.listdir(server.cache_disk))
        if switch:
            chat(rand_tokens(5, 300))
            assert "goes straight to the disk" in read_log()
            assert len(os.listdir(server.cache_disk)) > n_files
        res = chat(prompt + rand_tokens(4, 30), return_tokens=True, n_predict=200, ignore_eos=True)
        assert res["timings"]["cache_n"] >= len(prompt) - 2
        texts.append(res["tokens"])
        server.stop()
    assert texts[0] == texts[1]


def test_quiet_time_before_a_new_job():
    server.start()

    # nothing has used the server, so it does not wait
    first = Stream(job(n_predict=N_MIN))
    first.finish()
    assert first.times[0] - first.t_start < QUIET_S / 2

    # it does not wait for another job either
    second = Stream(job(rand_tokens(5, 50), n_predict=N_MIN))
    second.finish()
    assert second.times[0] - second.t_start < QUIET_S / 2

    chat()
    third = Stream(job(rand_tokens(6, 50), n_predict=N_MIN))
    third.finish()
    assert QUIET_S - 0.5 < third.times[0] - third.t_start < QUIET_S + 2


# some clients send a title request just before their chat
def test_chat_just_after_a_new_job():
    server.start()

    background = Stream(job(n_predict=N_MIN))
    time.sleep(0.05)
    chat()
    assert len(background.events) == 0
    assert background.finish()["timings"]["predicted_n"] == N_MIN
    assert "paused at" not in read_log()


def test_two_jobs():
    server.start()

    jobs = [Stream(job())]
    wait_for(lambda: len(jobs[0].events) > 100)
    jobs.append(Stream(job(rand_tokens(5, 50), n_predict=N_MIN)))
    time.sleep(0.2)
    chat()
    assert [j.is_alive() for j in jobs] == [True, True]
    assert len(jobs[1].events) == 0
    res = server.make_request("GET", "/metrics")
    assert "llamacpp:requests_deferred 2\n" in res.body

    # in the order they came
    assert [j.finish()["timings"]["predicted_n"] for j in jobs] == [N_JOB, N_MIN]
    assert re.findall(r"processing task|paused at|goes on|stop processing", read_log()) == [
        "processing task", "paused at", "processing task", "stop processing", "goes on", "stop processing", "processing task", "stop processing"]


@pytest.mark.parametrize("started", [False, True])
def test_cancel(started):
    server.start()

    if not started:
        chat()
    background = Stream(job())
    if started:
        wait_for(lambda: len(background.events) > 100)
        chat()
    else:
        time.sleep(0.2)
    background.close()

    # it does not come back
    time.sleep(QUIET_S + 1.5)
    assert read_log().count("processing task") == (2 if started else 1)
    res = server.make_request("GET", "/metrics")
    n_tokens = int(re.search(r"llamacpp:tokens_predicted_total (\d+)", res.body)[1])
    assert (n_tokens > 100) == started
    assert "llamacpp:requests_deferred 0\n" in res.body
    assert "llamacpp:requests_processing 0\n" in res.body
    assert ("cancelled while it was paused" in read_log()) == started
    assert "goes on" not in read_log()

    # and the next one works
    assert Stream(job(n_predict=N_MIN)).finish()["timings"]["predicted_n"] == N_MIN


TOOL = {"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}


@pytest.mark.parametrize("api", ["completions", "responses"])
@pytest.mark.parametrize("extra,is_job", [
    ({}, True),
    ({"tools": [], "prompt_cache_key": ""}, True),
    ({"tools": [TOOL]}, False),
    ({"prompt_cache_key": "a"}, True),
    ({"n": N_MIN - 1}, False),
    ({"n": N_JOB + 1}, False),
])
def test_which_requests(monkeypatch, api, extra, is_job):
    monkeypatch.setenv("TIGWELD_BACKGROUND", f"{N_MIN}-{N_JOB}")
    server.jinja = True
    server.start()

    extra = {**extra}
    n = extra.pop("n", N_JOB)
    data = {"ignore_eos": True, **extra}
    if api == "completions":
        data |= {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": n}
    else:
        data |= {"input": "Hi", "max_output_tokens": n}
        if "tools" in extra:
            data["tools"] = [{"type": "function", **t["function"]} for t in extra["tools"]]

    background = Stream(data, f"/v1/{'chat/' if api == 'completions' else ''}{api}")
    wait_for(lambda: len(background.events) > 20)
    chat()
    background.join(60)
    assert not background.is_alive()
    assert ("paused at" in read_log()) == is_job
    if api == "completions":
        assert [e["choices"][0]["finish_reason"] for e in background.events if e.get("choices")][-1] == "length"
    else:
        assert background.events[-1]["type"] in ("response.completed", "response.incomplete")


ANSWER = "Ok"


def waits_for_the_chat(api: str, texts: list[str], n: int, extra: dict) -> bool:
    server.jinja = True
    server.start()

    def request(texts: list[str], n: int, **kwargs) -> Stream:
        roles = ["assistant" if t is ANSWER else "user" for t in texts]
        if api == "completions":
            return Stream({"messages": [{"role": r, "content": t} for r, t in zip(roles, texts)], "max_tokens": n, **kwargs}, "/v1/chat/completions")
        if "tools" in kwargs:
            kwargs["tools"] = [{"type": "function", **t["function"]} for t in kwargs["tools"]]
        types = ["output_text" if t is ANSWER else "input_text" for t in texts]
        messages = [{"type": "message", "role": r, "content": [{"type": y, "text": t}]} for r, y, t in zip(roles, types, texts)]
        return Stream({"input": messages, "max_output_tokens": n, **kwargs}, "/v1/responses")

    request(["Hi"], 8, tools=[TOOL], prompt_cache_key="chat").join(60)
    stream = request(texts, n, **extra)
    stream.join(60)
    assert not stream.is_alive()
    return stream.times[0] - stream.t_start > QUIET_S - 0.5


# an agent has more requests than its chat: they have another cache key, and no tools or one that the model must call
@pytest.mark.parametrize("api", ["completions", "responses"])
@pytest.mark.parametrize("extra,is_job", [
    ({"prompt_cache_key": "a"}, True),
    ({"prompt_cache_key": "chat"}, False),
    ({"tools": [TOOL], "prompt_cache_key": "a"}, False),
    ({"tools": [TOOL], "tool_choice": "none"}, False),
    ({"tools": [TOOL], "tool_choice": "required"}, True),
    ({"tools": [TOOL], "tool_choice": {"type": "function", "function": {"name": "f"}}}, True),
    ({"tools": [TOOL], "tool_choice": "required", "prompt_cache_key": "a"}, True),
    ({"tools": [TOOL], "tool_choice": "required", "prompt_cache_key": "chat"}, False),
])
def test_waits_for_the_chat(monkeypatch, api, extra, is_job):
    monkeypatch.setenv("TIGWELD_BACKGROUND", "1-1000")
    assert waits_for_the_chat(api, ["Hi"], 50, extra) == is_job


# a side turn of an agent has all of its chat, with the tools and the cache key, and then a message that says what it is
@pytest.mark.parametrize("api", ["completions", "responses"])
@pytest.mark.parametrize("texts,is_job", [
    (["Hi"], False),
    (["Hi", "<side turn> no tools"], True),
    (["Hi", "<side turn> no tools", "Write a title"], True),
    (["Name this chat:\n\nHi"], True),
    (["Hi", "What is a <side turn>"], False),
    (["Hi", "<side turn> no tools", ANSWER, "Write a title"], False),
])
def test_side_turn_of_a_chat(monkeypatch, api, texts, is_job):
    monkeypatch.setenv("TIGWELD_BACKGROUND_START", "<side turn>\nName this chat:")
    assert waits_for_the_chat(api, texts, 50, {"tools": [TOOL], "prompt_cache_key": "chat"}) == is_job


@pytest.mark.parametrize("n_slots,cache_ram", [(2, 100), (1, 0)])
def test_ignored(n_slots, cache_ram):
    server.n_slots = n_slots
    server.cache_ram = cache_ram
    server.start()

    background = Stream(job(n_predict=N_MIN))
    wait_for(lambda: len(background.events) > 20)
    chat()
    assert background.finish()["timings"]["predicted_n"] == N_MIN
    assert "TIGWELD_BACKGROUND needs" in read_log()
    assert "paused at" not in read_log()


@pytest.mark.parametrize("parts", ["text", "thinking", "both"])
def test_responses_stream(monkeypatch, parts):
    monkeypatch.setenv("TIGWELD_BACKGROUND_QUIET_S", "4")
    data = {"input": "Hi", "max_output_tokens": N_JOB, "sse_ping_interval": 1}
    if parts != "text":
        # the prompt ends with <think>
        server.jinja = True
        server.chat_template_file = "../../../models/templates/deepseek-ai-DeepSeek-R1-Distill-Qwen-32B.jinja"
    if parts == "both":
        # this text has no end
        data["grammar"] = 'root ::= "a</think>b" text\ntext ::= [a-z ] text'
    else:
        data["ignore_eos"] = True
    server.start()

    background = Stream(data, "/v1/responses")
    for i in range(2):
        n = len(background.events)
        wait_for(lambda: len(background.events) > n + 100)
        chat(rand_tokens(10 + i, 60))
        assert background.is_alive()
    background.join(60)

    # some clients count only events with content, so a paused one sends empty ones
    kind = "response.reasoning_text.delta" if parts == "thinking" else "response.output_text.delta"
    empty = [e for e in background.events if e.get("delta") == ""]
    assert 2 <= len(empty) <= 6
    item = next(e for e in background.events if e["type"] == kind)
    assert item["delta"] != ""
    assert item["output_index"] == (1 if parts == "both" else 0)
    assert all({**e, "delta": item["delta"]} == item for e in empty)
    # the server looks once per second if it is time for one
    assert max(t - t_prev for t_prev, t in zip(background.times, background.times[1:])) < 2.5

    types = [e["type"] for e in background.events]
    assert types[0] == "response.created"
    assert types.count("response.created") == 1
    assert types[-1] in ("response.completed", "response.incomplete")
    assert background.events[-1]["response"]["usage"]["output_tokens"] == N_JOB
    deltas = "".join(e["delta"] for e in background.events if e["type"] == kind)
    if parts == "thinking":
        done = [e["item"]["content"][0]["text"] for e in background.events if e["type"] == "response.output_item.done"]
    else:
        done = [e["text"] for e in background.events if e["type"] == "response.output_text.done"]
    assert [deltas] == done


def test_stop_with_a_paused_job():
    server.start()

    background = Stream(job())
    wait_for(lambda: len(background.events) > 100)
    waiting = Stream(job(rand_tokens(5, 50)))
    time.sleep(0.2)
    chat()
    background.closed = waiting.closed = True

    process = server.process
    assert process is not None
    t_start = time.time()
    process.terminate()
    assert process.wait(10) == 0
    assert time.time() - t_start < 5


@pytest.mark.parametrize("on,has_state", [(False, True), (True, True), (True, False)])
def test_silent_job_gets_a_turn(monkeypatch, on, has_state):
    if on:
        monkeypatch.setenv("TIGWELD_BACKGROUND_SILENT_S", "1")
    if not has_state:
        # keep this much RAM free: nothing can be saved
        monkeypatch.setenv("TIGWELD_RAM_KEEP_MIB", "100000000")
    server.start()

    # the chat never pauses for the quiet time, and the client of the job gives up when nothing comes for too long
    background = Stream(job())
    wait_for(lambda: len(background.events) > 100)
    t_chat = time.time()
    while time.time() - t_chat < 5.0:
        chat()
        time.sleep(0.1)

    assert background.is_alive()
    times = [*background.times, time.time()]
    gap = max(t - t_prev for t_prev, t in zip(times, times[1:]))
    n_turns = read_log().count("goes on after a pause")
    if on and has_state:
        assert gap < 1.8
        assert 3 <= n_turns <= 5
    else:
        # a short turn is not enough to compute all of its tokens again
        assert gap > 4.5
        assert n_turns == 0
        assert "no room to save the chat" not in read_log()


def test_no_room_for_the_chat(monkeypatch, tmp_path):
    # keep this much RAM free: nothing can be saved
    monkeypatch.setenv("TIGWELD_RAM_KEEP_MIB", "100000000")
    server.slot_save_path = str(tmp_path)
    server.start()

    data = job(n_predict=1500, return_tokens=True)
    prompt = rand_tokens(3, 500)
    background = Stream(data)
    wait_for(lambda: len(background.events) > 100)
    chat(prompt)

    # the chat is worth more than the job
    time.sleep(QUIET_S + 1.5)
    assert background.is_alive()
    log = read_log()
    assert log.count("no room to save the chat") == 1
    assert "goes on" not in log
    assert chat(prompt + rand_tokens(4, 30))["timings"]["cache_n"] == len(prompt)

    # the state of the job was not saved either, so it is computed again
    res = server.make_request("POST", "/slots/0?action=erase")
    assert res.status_code == 200, res.body
    background.finish()
    assert re.search(r"goes on after a pause of .* s, 0 of \d+ tokens are there", read_log())

    full = Stream(data)
    full.finish()
    assert background.tokens == full.tokens


def test_paused_job_gives_its_ram(monkeypatch, tmp_path):
    # keep this much RAM free: there is never enough
    monkeypatch.setenv("TIGWELD_RAM_KEEP_MIB", "100000000")
    use_swa_model()
    server.slot_save_path = str(tmp_path)
    server.start()

    # both have checkpoints
    background = Stream(job(rand_tokens(1, 500), n_predict=N_MIN))
    wait_for(lambda: len(background.events) > 100)
    chat(rand_tokens(3, 500))
    assert read_log().count("the state of the paused request is dropped") == 1

    res = server.make_request("POST", "/slots/0?action=erase")
    assert res.status_code == 200, res.body
    assert background.finish()["timings"]["predicted_n"] == N_MIN
