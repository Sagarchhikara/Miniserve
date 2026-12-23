"""Continuous batching rules, run step by step on a tiny random model on CPU."""
import random

import pytest
import torch

import miniserve.engine as engine_module
from bench.baseline import generate_no_cache
from miniserve.engine import Engine, QueueFull
from miniserve.sampling import sample
from miniserve.scheduler import Request, Scheduler
from tests.test_equivalence import tiny_model


@pytest.fixture(scope="module")
def model():
    return tiny_model()


def make_engine(model, slots=4, **kwargs):
    return Engine(model, slots=slots, **kwargs)


def request(length, max_tokens, prompt_seed=0, **kwargs):
    kwargs.setdefault("ignore_eos", True)
    return Request([random.Random(prompt_seed + i).randrange(256) for i in range(length)], max_tokens, **kwargs)


def drain(engine):
    while engine.scheduler.has_work():
        engine.step()


def test_40_mixed_requests_match_one_at_a_time(model):
    engine = make_engine(model)
    rng = random.Random(3)
    requests = [request(rng.choice([1, 5, 40, 300]), rng.randint(1, 40), prompt_seed=i * 1000) for i in range(40)]
    joined_mid_decode = 0
    for r in requests:
        engine.submit(r)
    while engine.scheduler.has_work():
        decoding, before = len(engine.scheduler.decoding()), len(engine.scheduler.waiting)
        engine.step()
        joined_mid_decode += decoding > 0 and len(engine.scheduler.waiting) < before
    assert joined_mid_decode > 0
    for r in requests:
        assert r.tokens == generate_no_cache(model, r.prompt, r.max_tokens)[0], r.id
        assert r.finish_reason == "length"
    assert engine.cache.lengths == [0] * 4


def test_first_come_first_served_into_lowest_slot():
    scheduler = Scheduler(3)
    requests = [Request([1], 1) for _ in range(5)]
    scheduler.waiting.extend(requests)
    for expected in requests[:3]:
        assert scheduler.admit() is expected
        assert scheduler.admit() is None, "only one request may prefill at a time"
        expected.state = "decode"
    assert [r.slot for r in requests[:3]] == [0, 1, 2]
    assert scheduler.admit() is None
    scheduler.remove(requests[2])
    scheduler.remove(requests[1])
    assert scheduler.admit() is requests[3] and requests[3].slot == 1


def test_no_starvation(model):
    """A long request finishes although short ones keep arriving, and starts keep queue order."""
    engine = make_engine(model, slots=2)
    long, short = request(300, 30), [request(3, 2, prompt_seed=i) for i in range(20)]
    for r in [short[0], long, *short[1:]]:
        engine.submit(r)
    drain(engine)
    order = sorted([short[0], long, *short[1:]], key=lambda r: r.token_times[0])
    assert order == [short[0], long, *short[1:]]


def test_long_prompt_does_not_block_decoding(model):
    engine = make_engine(model, prefill_chunk=64)
    first, long = request(3, 60), request(640, 5)
    engine.submit(first)
    engine.step()
    engine.submit(long)
    for chunk in range(1, 11):
        before = len(first.tokens)
        engine.step()
        assert long.prefilled == chunk * 64
        assert len(first.tokens) == before + 1


def test_one_token_request_gets_exactly_one(model):
    engine = make_engine(model)
    r = request(5, 1)
    engine.submit(r)
    engine.step()
    assert len(r.tokens) == 1 and r.finish_reason == "length" and engine.scheduler.running() == []


def test_stop_token_ends_request(model):
    engine = make_engine(model)
    prompt = request(5, 1).prompt
    engine.eos = {generate_no_cache(model, prompt, 3)[0][2]}
    r = Request(prompt, 50)
    engine.submit(r)
    drain(engine)
    assert r.finish_reason == "stop" and r.tokens[-1] in engine.eos and len(r.tokens) <= 3


@pytest.mark.parametrize("state", ["queued", "prefill", "decode"])
def test_cancel_frees_the_slot_on_the_next_step(model, state):
    engine = make_engine(model, slots=1, prefill_chunk=64)
    events = []
    r = request(200 if state == "prefill" else 5, 50, on_event=lambda text, reason: events.append(reason))
    if state == "queued":
        engine.submit(request(5, 50))
        engine.step()
    engine.submit(r)
    engine.step()
    assert r.state == state
    r.cancelled = True
    engine.step()
    assert r.finish_reason == "cancelled" and events[-1] == "cancelled"
    assert r not in engine.scheduler.slots and r not in engine.scheduler.waiting
    after = request(7, 10, prompt_seed=50)
    engine.submit(after)
    drain(engine)
    assert after.tokens == generate_no_cache(model, after.prompt, 10)[0]


def test_failed_forward_pass_ends_running_requests_only(model, monkeypatch):
    engine = make_engine(model, slots=2)
    running, waiting = [request(5, 20, prompt_seed=i) for i in range(2)], request(6, 8, prompt_seed=9)
    for r in running:
        engine.submit(r)
        engine.step()
    engine.submit(waiting)

    def broken(*args):
        raise RuntimeError("out of memory")

    with monkeypatch.context() as patch:
        patch.setattr(engine_module, "forward", broken)
        engine.step()
    assert [r.finish_reason for r in running] == ["error", "error"]
    assert engine.cache.lengths == [0, 0]
    drain(engine)
    assert waiting.tokens == generate_no_cache(model, waiting.prompt, 8)[0]


def test_one_bad_request_does_not_stop_the_others(model):
    def explode(text, reason):
        raise RuntimeError("client code failed")

    engine = make_engine(model)
    bad, good = request(5, 20, on_event=explode), request(6, 20, prompt_seed=7)
    engine.submit(bad)
    engine.submit(good)
    drain(engine)
    assert bad.finish_reason == "error"
    assert good.tokens == generate_no_cache(model, good.prompt, 20)[0]


def test_queue_limit_and_length_limit(model):
    engine = make_engine(model, queue_limit=2)
    engine.submit(request(1, 1))
    engine.submit(request(1, 1))
    with pytest.raises(QueueFull):
        engine.submit(request(1, 1))
    with pytest.raises(ValueError):
        engine.submit(request(1000, 25))


def test_limit_of_one_lets_running_requests_finish(model):
    engine = make_engine(model)
    requests = [request(3, 10, prompt_seed=i) for i in range(6)]
    for r in requests:
        engine.submit(r)
    for _ in range(3):
        engine.step()
    engine.scheduler.limit = 1
    most_after_drain = 0
    while engine.scheduler.has_work():
        engine.step()
        if all(r.state == "finished" for r in requests[:3]):
            most_after_drain = max(most_after_drain, len(engine.scheduler.running()))
    assert most_after_drain == 1
    assert all(r.finish_reason == "length" for r in requests)


def test_sampling():
    logits = torch.log(torch.tensor([[0.1, 0.6, 0.3]])).repeat(4, 1)
    # greedy, top_p cutting to the best token, then low and high draws from the full set
    assert sample(logits, [0, 1, 1, 1], [1, 0.5, 1, 1], [0.99, 0.99, 0.0, 0.95]) == [1, 1, 1, 0]
    assert sample(logits, [1] * 4, [0.8] * 4, [0.0, 0.6, 0.7, 0.999]) == [1, 1, 2, 2]
    assert sample(logits, [1e-6] * 4, [1.0] * 4, [0.5] * 4) == [1] * 4


def test_seeded_request_ignores_its_neighbours(model):
    alone, shared = [request(8, 30, temperature=0.9, top_p=0.95, seed=5) for _ in range(2)]
    engine = make_engine(model)
    engine.submit(alone)
    drain(engine)
    engine.submit(request(20, 30, prompt_seed=77, temperature=1.5))
    engine.submit(shared)
    drain(engine)
    assert alone.tokens == shared.tokens


def serve(engine, *requests):
    """Run these to the end, check each against the baseline, and return the prompt tokens reused."""
    before = engine.metrics.prefix_tokens_reused
    for r in requests:
        engine.submit(r)
    drain(engine)
    for r in requests:
        assert r.tokens == generate_no_cache(engine.model, r.prompt, r.max_tokens)[0]
    return engine.metrics.prefix_tokens_reused - before


def with_prefix(prompt, n, seed):
    return Request(prompt[:n] + request(20, 1, prompt_seed=seed).prompt, 10, ignore_eos=True)


def test_prefix_reuse_after_the_source_finished(model):
    engine = make_engine(model)
    # slot 0 frees early, then sits idle under the decode passes of slot 1
    source, longer = request(300, 3), request(50, 30, prompt_seed=9000)
    assert serve(engine, source, longer) == 0, "nothing in common"
    assert serve(engine, with_prefix(source.prompt, 280, 5000)) == 280


def test_whole_prompt_match_still_runs_the_last_token(model):
    engine = make_engine(model)
    assert serve(engine, request(300, 10)) == 0
    assert serve(engine, request(300, 10)) == 299


def test_short_match_is_ignored(model):
    engine = make_engine(model)
    prompt = request(300, 10)
    serve(engine, prompt)
    assert serve(engine, with_prefix(prompt.prompt, 31, 5000)) == 0


def test_prefix_reuse_while_the_source_is_running(model):
    engine = make_engine(model)
    source = request(300, 40)
    sharers = [with_prefix(source.prompt, 200, seed) for seed in (5000, 6000)]
    assert serve(engine, source, *sharers) == 400


def test_overwritten_or_unfinished_prompts_are_not_reused(model):
    engine = make_engine(model, slots=1, prefill_chunk=64)
    old = request(300, 5)
    serve(engine, old)
    unfinished = request(200, 5, prompt_seed=5000)
    engine.submit(unfinished)
    engine.step()  # one chunk of 64 replaces the start of the old prompt
    unfinished.cancelled = True
    engine.step()
    again = request(200, 5, prompt_seed=5000)
    assert serve(engine, again) == 64, "only the chunk that was written"
    assert serve(engine, request(300, 5)) == 0, "the old prompt is gone"


def test_prefix_cache_off(model):
    engine = make_engine(model, prefix_cache=False)
    assert serve(engine, request(300, 5), request(300, 5)) == 0
