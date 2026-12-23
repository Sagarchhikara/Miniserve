"""Token-for-token checks in float32. A tiny random Qwen3 runs on CPU; the GPU tests use the real model."""
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from bench.baseline import MODEL, generate_cached, generate_no_cache
from miniserve.engine import Engine
from miniserve.model import forward, load_model, make_cache
from miniserve.scheduler import Request


def tiny_model():
    torch.set_num_threads(1)  # faster for a model this small
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=1024,
    )
    config._attn_implementation = "sdpa"
    return Qwen3ForCausalLM(config).to(torch.float32).eval()


@pytest.fixture(scope="module")
def model():
    return tiny_model()


@pytest.mark.parametrize("prompt_len", [1, 17, 300])
def test_baseline_is_greedy(model, prompt_len):
    """One causal pass over the finished text must predict every token the loop picked."""
    prompt = torch.randint(0, 256, (prompt_len,), generator=torch.Generator().manual_seed(1)).tolist()
    tokens, times = generate_no_cache(model, prompt, 20)

    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([prompt + tokens]), use_cache=False).logits[0]
    assert tokens == logits[prompt_len - 1 : -1].argmax(-1).tolist()
    assert len(times) == 20 and times == sorted(times)


@pytest.mark.parametrize("prompt_len", [1, 17, 300])
def test_cache_matches_baseline(model, prompt_len):
    prompt = torch.randint(0, 256, (prompt_len,), generator=torch.Generator().manual_seed(1)).tolist()
    expected, _ = generate_no_cache(model, prompt, 40)
    cache = make_cache(model, slots=2, max_len=1024)
    assert generate_cached(model, cache, prompt, 40)[0] == expected
    assert generate_cached(model, cache, prompt, 40)[0] == expected, "reusing the slot changed the output"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")
def test_cache_matches_baseline_real_model():
    model = load_model(MODEL, torch.float32)
    prompt = list(range(1000, 1300))  # 300 tokens, so prefill takes two chunks
    expected, _ = generate_no_cache(model, prompt, 50)
    cache = make_cache(model, slots=4, max_len=1024)
    assert generate_cached(model, cache, prompt, 50)[0] == expected


def batched(model, prompts, max_tokens):
    """Prefill each prompt into its own slot, then decode all of them in one pass per token."""
    cache = make_cache(model, slots=len(prompts), max_len=1024)
    tokens = []
    for slot, prompt in enumerate(prompts):
        ids = torch.tensor([prompt], device=model.device)
        for part in ids.split(256, dim=1):
            logits = forward(model, cache, slice(slot, slot + 1), part)
            cache.commit(slot, part.shape[1])
        tokens.append([logits.argmax(-1).item()])
    for _ in range(max_tokens - 1):
        ids = torch.tensor([[t[-1]] for t in tokens], device=model.device)
        logits = forward(model, cache, slice(0, len(prompts)), ids)
        for slot, token in enumerate(logits.argmax(-1).tolist()):
            cache.commit(slot, 1)
            tokens[slot].append(token)
    return tokens


def test_batch_matches_each_alone(model):
    generator = torch.Generator().manual_seed(2)
    prompts = [torch.randint(0, 256, (n,), generator=generator).tolist() for n in (1, 17, 300)]
    assert batched(model, prompts, 40) == [generate_no_cache(model, p, 40)[0] for p in prompts]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")
def test_batch_matches_each_alone_real_model():
    model = load_model(MODEL, torch.float32)
    prompts = [[9707], list(range(2000, 2017)), list(range(1000, 1300))]
    assert batched(model, prompts, 50) == [generate_no_cache(model, p, 50)[0] for p in prompts]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")
def test_prefix_reuse_matches_baseline_real_model():
    model = load_model(MODEL, torch.float32)
    engine = Engine(model, slots=4)
    shared = list(range(1000, 1300))
    requests = [Request(shared + list(range(start, start + 20)), 50, ignore_eos=True) for start in (2000, 3000, 4000)]
    for request in requests:
        engine.submit(request)
    while engine.scheduler.has_work():
        engine.step()
    assert engine.metrics.prefix_tokens_reused == 600
    for request in requests:
        assert request.tokens == generate_no_cache(model, request.prompt, 50)[0]
