# MiniServe

A small LLM inference server that streams Qwen3-0.6B to 16 users at once from one laptop GPU. The KV cache and the continuous batching scheduler are written from scratch in this repo; transformers supplies only the model and tokenizer.

A simple server makes user 10 wait for the nine before them. MiniServe runs every active request in one batch and gives a free slot to the next request as soon as one finishes.

## Run it

You need Linux, Python 3.11 or newer, and an NVIDIA GPU with 6 GB of memory. The first start downloads the model, about 1.5 GB.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m miniserve.server
```

Open <http://127.0.0.1:8000> and press **Send 16 at once**, or use the API:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Write a haiku about rain."}], "stream": true}'
```

The API follows the shape of OpenAI's chat endpoint, so clients that let you change the base URL can use `http://127.0.0.1:8000/v1`.

The server listens only on your own machine. It has no login, and the demo page shows every user's text, so don't expose it to a network as it is.

## Results

<!-- bench:start (written by bench/plot.py) -->
![Throughput and p95 time to first token against users](bench/results/benchmark.png)

| Tokens per second | 1 user | 4 users | 8 users | 16 users |
|---|---|---|---|---|
| MiniServe (continuous) | 78 | 293 | 501 | 732 |
| Hugging Face | 111 | 340 | 568 | 851 |
| Fixed batches | 78 | 213 | 342 | 489 |
| Own cache, one at a time | 78 | 78 | 78 | 78 |
| No cache, one at a time | 45 | 45 | 45 | 45 |

| p95 TTFT (seconds) | 1 user | 4 users | 8 users | 16 users |
|---|---|---|---|---|
| MiniServe (continuous) | 0.04 | 0.05 | 0.11 | 0.41 |
| Hugging Face | 0.06 | 0.09 | 0.18 | 0.39 |
| Fixed batches | 0.04 | 2.04 | 2.42 | 3.21 |
| Own cache, one at a time | 0.04 | 7.54 | 15.50 | 27.69 |
| No cache, one at a time | 0.03 | 14.41 | 29.07 | 50.26 |

Median of 3 runs, 100 prompts (30 for one-at-a-time and one-user runs), bfloat16. NVIDIA GeForce RTX 4050 Laptop GPU, driver 620.85.02, Python 3.14.11, PyTorch 2.11.0+cu130, transformers 5.27.1, plugged in. Peak GPU memory: MiniServe 2.9 GiB, Hugging Face 3.8 GiB.

The cache alone, for one request with a short prompt:

| Output tokens | No cache | Own cache |
|---|---|---|
| 50 | 83 tok/s | 78 tok/s |
| 200 | 67 tok/s | 77 tok/s |
| 500 | 45 tok/s | 78 tok/s |
<!-- bench:end -->

**What this shows, at 16 users**

- Continuous batching beats fixed batches: 732 against 489 tokens per second (1.5×), and a p95 time to first token of 0.41 s against 3.21 s.
- It gives 16× the throughput of the same cache serving one request at a time (732 against 78).

**Where Hugging Face is faster**

- Throughput is higher at every user count: 851 against 732 tokens per second at 16 users (16% more), and 111 against 78 with one user (42% more).
- At 16 users its p95 time to first token is slightly lower (0.39 s against 0.41 s). At 4 users MiniServe's is lower (0.05 s against 0.09 s).
- Its log shows it switches to Flash Attention 3, while MiniServe uses PyTorch's SDPA. How much of the gap that explains has not been measured.
- It used more GPU memory in this run (see above).

**How it was measured.** Each user sends a request, waits for the full reply, then sends the next. Prompts are 16 to 384 random tokens and replies are 32 to 256 tokens, with stop tokens ignored so every system does the same work. Everything runs in process, without HTTP.

- The one-at-a-time systems are slow, so they run fewer prompts. Each request is timed once, and the waiting time for more users is calculated from those timings.
- With one user, fixed batches and MiniServe do the same work as "own cache", so they share that measurement.
- Fixed batches use the same engine, but admit nobody until the whole batch has finished.
- Hugging Face is the engine behind `generate_batch()`, given the same cache size as MiniServe (16 × 1,024 tokens).

Recreate every number and the graph with one command, which rewrites this section:

```bash
.venv/bin/python -m bench.run --prompts 100
```

## How it works

- **`cache.py`**: one block of GPU memory, 16 slots of 1,024 tokens. Each row has its own length, position IDs and mask, so requests of different lengths share a forward pass.
- **`scheduler.py`**: first come, first served, into the lowest free slot.
- **`engine.py`**: the only thread that touches the GPU. Each step reads at most 256 tokens of one new prompt, then adds one token to every running reply, so a long prompt never freezes the others.
- **`server.py`**: FastAPI. It queues requests and streams text back, and cancels a request when its client disconnects.

The full design, limits and trade-offs are in [docs/DESIGN.md](docs/DESIGN.md).

## Tests

```bash
.venv/bin/python -m pytest
```

Batched output is checked token for token against one-at-a-time output in float32. Most tests use a tiny random model on the CPU; two use the real model and are skipped without a GPU.

## Settings

Set these as environment variables: `MINISERVE_MODEL`, `MINISERVE_SLOTS` (16), `MINISERVE_MAX_LEN` (1024), `MINISERVE_PREFILL_CHUNK` (256), `MINISERVE_QUEUE_LIMIT` (64), `MINISERVE_DTYPE` (`bfloat16`). If you run out of GPU memory, lower `MINISERVE_SLOTS` first.
