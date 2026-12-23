"""One greedy request at a time, with no KV cache or (--cached) with the slot cache.

Run from the repo root: python -m bench.baseline [--cached]
"""
import argparse
import json
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch
import transformers
from transformers import AutoTokenizer

from miniserve.model import forward, load_model, make_cache

MODEL = "Qwen/Qwen3-0.6B"
PROMPT = "Explain how a hash table works, with one example."
RESULTS = Path(__file__).parent / "results"


@torch.inference_mode()
def generate_no_cache(model, prompt_ids: list[int], max_tokens: int) -> tuple[list[int], list[float]]:
    """Return the new tokens and the seconds from the start until each one was ready.

    Every step re-reads the whole sequence. Stop tokens are ignored, so runs have equal length.
    """
    ids = torch.tensor([prompt_ids], device=model.device)
    tokens, times = [], []
    start = time.perf_counter()
    for _ in range(max_tokens):
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
        next_id = logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(next_id.item())  # .item() waits for the GPU, so the clock below is honest
        times.append(time.perf_counter() - start)
        ids = torch.cat([ids, next_id], dim=1)
    return tokens, times


def generate_cached(model, cache, prompt_ids: list[int], max_tokens: int,
                    chunk: int = 256) -> tuple[list[int], list[float]]:
    """Same contract as generate_no_cache, but each token is read only once. Uses slot 0."""
    row = slice(0, 1)
    ids = torch.tensor([prompt_ids], device=model.device)
    tokens, times = [], []
    start = time.perf_counter()
    for part in ids.split(chunk, dim=1):
        logits = forward(model, cache, row, part)
        cache.commit(0, part.shape[1])
    while True:
        next_id = logits.argmax(-1, keepdim=True)
        tokens.append(next_id.item())
        times.append(time.perf_counter() - start)
        if len(tokens) == max_tokens:
            break
        logits = forward(model, cache, row, next_id)
        cache.commit(0, 1)
    cache.reset(0)
    return tokens, times


def environment() -> dict:
    driver = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return {
        "gpu": torch.cuda.get_device_name(),
        "driver": driver,
        "plugged_in": any(p.read_text().strip() == "1" for p in Path("/sys/class/power_supply").glob("A*/online")),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[50, 200, 500])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--cached", action="store_true", help="use the slot cache")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = load_model(MODEL, getattr(torch, args.dtype))
    if args.cached:
        generate = partial(generate_cached, model=model, cache=make_cache(model, slots=1, max_len=1024))
    else:
        generate = partial(generate_no_cache, model=model)
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    prompt_ids = tokenizer.encode(text, add_special_tokens=False)

    generate(prompt_ids=prompt_ids, max_tokens=20)  # warm up
    torch.cuda.reset_peak_memory_stats()

    runs = []
    for n in args.tokens:
        samples = []
        for _ in range(args.repeats):
            _, times = generate(prompt_ids=prompt_ids, max_tokens=n)
            samples.append({"ttft_s": times[0], "total_s": times[-1], "tokens_per_s": n / times[-1]})
        run = {
            "output_tokens": n,
            "median_ttft_s": statistics.median(s["ttft_s"] for s in samples),
            "median_tokens_per_s": statistics.median(s["tokens_per_s"] for s in samples),
            "samples": samples,
        }
        runs.append(run)
        print(f"{n:>4} tokens  TTFT {run['median_ttft_s'] * 1000:6.1f} ms  {run['median_tokens_per_s']:6.1f} tok/s")

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{'cached' if args.cached else 'baseline'}_{args.dtype}.json"
    path.write_text(json.dumps({
        "system": "own_cache" if args.cached else "no_cache",
        "created": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "dtype": args.dtype,
        "prompt_tokens": len(prompt_ids),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        "environment": environment(),
        "runs": runs,
    }, indent=2) + "\n")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
