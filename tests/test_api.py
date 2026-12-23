"""The API over real HTTP, so disconnects are real too. Tiny model on CPU; one byte is one token."""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
import uvicorn

import miniserve.engine as engine_module
from miniserve.detok import Detokenizer
from miniserve.engine import Engine
from miniserve.server import create_app
from tests.test_equivalence import tiny_model

TEXT = "नमस्ते 🎉 café 👩‍💻"


class ByteTokenizer:
    """Every Hindi letter or emoji spans several tokens: the hardest case for streaming."""

    def apply_chat_template(self, messages, **kwargs):
        return messages[-1]["content"]

    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode("utf-8", errors="replace")


@pytest.fixture
def engine():
    engine = Engine(tiny_model(), ByteTokenizer(), slots=16, queue_limit=4)
    engine.eos = set()  # random weights must not stop early
    yield engine
    if engine.thread.is_alive():
        engine.stop()


@pytest.fixture
def client(engine):
    engine.start()
    server = uvicorn.Server(uvicorn.Config(create_app(engine), port=0, log_level="error", timeout_graceful_shutdown=1))
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
        yield client
    server.should_exit = True
    thread.join()


def body(content="hello", **kwargs):
    return {"messages": [{"role": "user", "content": content}], **kwargs}


def read_stream(client, **kwargs):
    with client.stream("POST", "/v1/chat/completions", json=body(stream=True, **kwargs)) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        return [line.removeprefix("data: ") for line in response.iter_lines() if line]


def wait_until(condition, timeout=10):
    end = time.time() + timeout
    while not condition():
        assert time.time() < end, "timed out"
        time.sleep(0.01)


def spell(monkeypatch, text):
    """Make the model 'say' text, one byte per token."""
    data, position = text.encode(), {}

    def fake(logits, temperatures, top_ps, draws):
        # one request at a time in these tests
        position["i"] = position.get("i", -1) + 1
        return [data[position["i"] % len(data)]] * len(temperatures)

    monkeypatch.setattr(engine_module, "sample", fake)
    return len(data)


@pytest.mark.parametrize("bad, words", [
    (body(max_tokens=0), "max_tokens"),
    (body(max_tokens=1024), "max_tokens"),
    (body(temperature=2.1), "temperature"),
    (body(top_p=0), "top_p"),
    ({"messages": []}, "messages"),
    ({"messages": [{"role": "robot", "content": "hi"}]}, "role"),
    (body("x" * 1000, max_tokens=100), "76 over"),
])
def test_bad_requests_get_400(client, bad, words):
    response = client.post("/v1/chat/completions", json=bad)
    assert response.status_code == 400
    assert words in response.json()["error"]["message"]


def test_full_queue_gets_429(client, engine):
    engine.scheduler.limit = 0  # nothing is admitted, so the queue fills up
    with ThreadPoolExecutor(4) as pool:
        waiting = [pool.submit(client.post, "/v1/chat/completions", json=body(max_tokens=2)) for _ in range(4)]
        wait_until(lambda: len(engine.scheduler.waiting) == 4)
        response = client.post("/v1/chat/completions", json=body(max_tokens=2))
        assert response.status_code == 429 and response.headers["retry-after"]
        engine.scheduler.limit = 16
        assert all(w.result().status_code == 200 for w in waiting)


def test_stream_format(client):
    lines = read_stream(client, max_tokens=20)
    assert lines[-1] == "[DONE]"
    chunks = [json.loads(line) for line in lines[:-1]]
    assert {c["object"] for c in chunks} == {"chat.completion.chunk"} and len({c["id"] for c in chunks}) == 1
    reasons = [c["choices"][0]["finish_reason"] for c in chunks]
    assert reasons[-1] == "length" and set(reasons[:-1]) <= {None}


def test_hindi_and_emoji_stay_whole(client, monkeypatch):
    count = spell(monkeypatch, TEXT)
    chunks = [json.loads(line) for line in read_stream(client, max_tokens=count)[:-1]]
    pieces = [c["choices"][0]["delta"].get("content", "") for c in chunks]
    assert "".join(pieces) == TEXT and not any("\ufffd" in p for p in pieces)


def test_character_cut_off_by_max_tokens_is_dropped(client, monkeypatch):
    spell(monkeypatch, "ok🎉")
    reply = client.post("/v1/chat/completions", json=body(max_tokens=4)).json()
    assert reply["choices"][0]["message"]["content"] == "ok"
    assert reply["usage"] == {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}


def test_real_tokenizer_streams_whole_characters():
    from transformers import AutoTokenizer

    from miniserve.config import MODEL

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    detok = Detokenizer(tokenizer)
    pieces = [detok.push(t) for t in tokenizer.encode(TEXT)] + [detok.flush()]
    assert "".join(pieces) == TEXT and not any("\ufffd" in p for p in pieces)


def test_16_streams_at_once(client, engine):
    with ThreadPoolExecutor(16) as pool:
        engine.queue_limit = 16
        results = list(pool.map(lambda i: read_stream(client, max_tokens=40, seed=i), range(16)))
    assert all(r[-1] == "[DONE]" for r in results)


@pytest.mark.parametrize("stream", [True, False])
def test_disconnect_frees_the_slot(client, engine, monkeypatch, stream):
    real = engine_module.forward
    monkeypatch.setattr(engine_module, "forward", lambda *args: (time.sleep(0.01), real(*args))[1])
    try:
        with client.stream("POST", "/v1/chat/completions", json=body(stream=stream, max_tokens=1000),
                           timeout=httpx.Timeout(30, read=0.3)) as response:
            next(response.iter_lines())
    except httpx.ReadTimeout:
        pass  # the non-streaming client gives up waiting
    wait_until(lambda: not engine.scheduler.running())
    assert engine.last[0].finish_reason == "cancelled"
    assert engine.cache.lengths[0] == 0


def test_health_reports_a_dead_engine(client, engine):
    assert client.get("/health").status_code == 200
    engine.stop()
    assert client.get("/health").status_code == 503
    assert client.post("/v1/chat/completions", json=body()).status_code == 503


def test_metrics_events_mode_and_page(client):
    client.post("/v1/chat/completions", json=body(max_tokens=5))
    metrics = client.get("/metrics").json()
    assert metrics["ttft_p95_s"] > 0 and metrics["queue_length"] == metrics["active_requests"] == 0
    assert client.post("/mode", json={"continuous": False}).json() == {"continuous": False, "limit": 1}
    with client.stream("GET", "/events") as response:
        event = json.loads(next(response.iter_lines()).removeprefix("data: "))
    assert len(event["slots"]) == 16 and event["continuous"] is False
    assert event["slots"][0]["state"] == "length" and event["slots"][0]["tokens"] == 5
    assert "MiniServe" in client.get("/").text


def test_metrics_count_reused_prompt_tokens(client):
    for _ in range(2):
        client.post("/v1/chat/completions", json=body("x" * 100, max_tokens=2))
    assert client.get("/metrics").json()["prefix_tokens_reused"] == 99


def test_demo_fills_16_slots_at_once(client, engine):
    engine.queue_limit = 16
    assert len(client.post("/demo", json={"prompt": "hi", "count": 16}).json()["ids"]) == 16
    wait_until(lambda: len(engine.scheduler.running()) == 16)
    assert client.post("/demo", json={"prompt": "hi", "count": 17}).status_code == 400
