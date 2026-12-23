<div align="center">

# MiniServe

**A small LLM inference server that streams Qwen3-0.6B to 16 users at once from one laptop GPU**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE%20streaming-009688?logo=fastapi&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-RTX%204050%206GB-76B900?logo=nvidia&logoColor=white)

[Results](#-results) · [Quick start](#-quick-start) · [How it works](#-how-it-works) · [API](#-api) · [Testing](#-testing) · [Roadmap](#-roadmap)

![Demo page with 16 requests streaming at once](docs/demo.png)

</div>

## 📌 Overview

A simple server makes user 10 wait for the nine before them. MiniServe runs every active request in one batch and gives a free slot to the next request as soon as one finishes.

The KV cache and the continuous batching scheduler are written from scratch in this repo. `transformers` supplies only the model and tokenizer; `generate()` is never called inside the server.

| At 16 users | MiniServe | Compared with |
|---|---|---|
| Output tokens per second | **732** | 489 with fixed batches, 78 one at a time |
| p95 time to first token | **0.41 s** | 3.21 s with fixed batches, 27.69 s one at a time |
| Peak GPU memory | **2.9 GiB** | 3.8 GiB for Hugging Face |

Hugging Face's engine is still faster on throughput (851 tokens per second). See [Results](#-results).

## ✨ Features

- **Slot KV cache**: one preallocated block of GPU memory, with per-request lengths, position IDs and masks
- **Continuous batching**: requests join and leave the running batch at every step
- **Chunked prefill**: long prompts are read 256 tokens at a time, so running replies keep flowing
- **Prefix caching**: a prompt that starts like an earlier one, such as with the same system prompt, skips that part of prefill
- **OpenAI-style API** with token streaming over server-sent events
- **Sampling**: greedy, temperature and top-p, with a per-request seed
- **Cancellation**: closing the connection frees the slot
- **Safe streaming**: emoji and Hindi characters are never sent half-finished
- **Live demo page** with 16 lanes, a queue and a one-at-a-time / continuous switch
- **Metrics**: time to first token, inter-token latency, throughput, occupancy and GPU memory
- **Reproducible benchmarks** against four other ways of serving the same workload

## 🚀 Quick start

You need Linux, Python 3.11 or newer, and an NVIDIA GPU with 6 GB of memory. The first start downloads the model, about 1.5 GB.

```bash
git clone https://github.com/Sagarchhikara/Miniserve.git
cd Miniserve
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m miniserve.server
```

Open <http://127.0.0.1:8000> and press **Send 16 at once**.

> [!WARNING]
> The server listens only on your own machine. It has no login, and the demo page shows every user's text, so don't expose it to a network as it is. Prefix caching also makes a reply start sooner when someone recently sent the same opening text, which can reveal that they did.

## 📊 Results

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

Prefix caching at 16 users, when every prompt starts with the same 512 tokens:

| System | Tokens per second | p50 TTFT | p95 TTFT |
|---|---|---|---|
| MiniServe, prefix caching on | 655 | 0.018 s | 0.324 s |
| MiniServe, prefix caching off | 527 | 0.104 s | 1.093 s |
| Hugging Face, block sharing on | 707 | 0.079 s | 0.242 s |
<!-- bench:end -->

**What this shows, at 16 users**

- Continuous batching beats fixed batches: 732 against 489 tokens per second (1.5×), and a p95 time to first token of 0.41 s against 3.21 s.
- It gives 16× the throughput of the same cache serving one request at a time (732 against 78).

**Where Hugging Face is faster**

- Throughput is higher at every user count: 851 against 732 tokens per second at 16 users (16% more), and 111 against 78 with one user (42% more).
- At 16 users its p95 time to first token is slightly lower (0.39 s against 0.41 s). At 4 users MiniServe's is lower (0.05 s against 0.09 s).
- Its log shows it switches to Flash Attention 3, while MiniServe uses PyTorch's SDPA. How much of the gap that explains has not been measured.
- It used more GPU memory in this run (see above).

**Prefix caching.** With a shared 512-token opening at 16 users, turning it on cuts p95 time to first token from 1.09 s to 0.32 s and raises throughput from 527 to 655 tokens per second. Hugging Face with block sharing on is faster still. Prompts that share nothing gain nothing, so the main tables run with it off.

**How it was measured.** Each user sends a request, waits for the full reply, then sends the next. Prompts are 16 to 384 random tokens and replies are 32 to 256 tokens, with stop tokens ignored so every system does the same work. Everything runs in process, without HTTP.

- The one-at-a-time systems are slow, so they run fewer prompts. Each request is timed once, and the waiting time for more users is calculated from those timings.
- With one user, fixed batches and MiniServe do the same work as "own cache", so they share that measurement.
- Fixed batches use the same engine, but admit nobody until the whole batch has finished.
- Hugging Face is the engine behind `generate_batch()`, given the same cache size as MiniServe (16 × 1,024 tokens).

Recreate every number and the graph with one command, which rewrites this section:

```bash
.venv/bin/python -m bench.run --prompts 100
```

## ⚙️ How it works

```mermaid
flowchart LR
    C["Clients<br/>demo page, curl"] <-->|HTTP + SSE| A["FastAPI server"]
    A -->|bounded queue| S
    subgraph E["Engine thread: the only code that touches the GPU"]
        S["Scheduler"] --> M["Model forward pass"]
        M <--> K["Slot cache<br/>16 × 1,024 tokens"]
        M --> P["Sampler"]
        P -->|every step| S
    end
    P -->|tokens| A
```

### One engine step

1. Drop cancelled requests and free their slots.
2. If nothing is in prefill and a slot is free, admit the oldest waiting request into the lowest free slot, and copy any prefix another slot already holds.
3. Read up to 256 tokens of that request's prompt.
4. Run one decode pass that adds a token to every running reply.
5. Sample, stream the text out, and free the slots of finished requests.

### The KV cache

Keys and values have shape `[layers, slots, kv_heads, max_len, head_dim]`, which is `[28, 16, 8, 1024, 128]` for this model.

- Each row continues from its own length, not from the longest row's.
- A mask lets each row see only what it has really written.
- Writes happen in place and reads are views, so a forward pass never copies the cache.
- Freeing a slot only sets its length to 0. Old data stays, hidden by the mask.
- A new prompt that shares at least 32 leading tokens with one still held in a slot copies them from there, and only the rest is prefilled.

### GPU memory

| Item | Size |
|---|---|
| Model weights (bfloat16) | about 1.1 GiB |
| KV cache: 16 slots × 1,024 tokens × 112 KiB | 1.75 GiB |

### Design decisions

| Decision | Chosen | Instead of | Why |
|---|---|---|---|
| Cache layout | Fixed slots | Paged blocks | Much simpler, at the cost of wasted memory on short requests |
| Long prompts | 256-token chunks | All at once | Running users keep getting tokens |
| Full cache | Reserve the slot up front | Evict and recompute | No request is ever paused halfway |
| Concurrency | One engine thread | Async model calls | A forward pass would block the event loop |
| Model code | `transformers` model, own cache | Rewrite the model | The project is about serving |

## 🔌 API

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Generate a reply, streamed or as JSON |
| `GET /health` | 200 if the engine is alive, otherwise 503 |
| `GET /metrics` | Live numbers |
| `GET /events` | Slot states for the demo page |
| `POST /demo` | Queue 1 to 16 copies of a prompt |
| `POST /mode` | Switch between one at a time and continuous |
| `GET /` | Demo page |

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Write a haiku about rain."}], "stream": true}'
```

The request and response follow the shape of OpenAI's chat endpoint. Only the fields below are supported.

| Field | Default | Limits |
|---|---|---|
| `messages` | required | Roles: system, user, assistant |
| `max_tokens` | 256 | 1 to 1,023 |
| `temperature` | 0.7 | 0 to 2; 0 means greedy |
| `top_p` | 0.9 | above 0, up to 1 |
| `seed` | none | Makes sampling repeatable |
| `stream` | false | |

### When things go wrong

| Situation | Response |
|---|---|
| Invalid field, or prompt + `max_tokens` over 1,024 | 400 with the reason |
| 64 requests already waiting | 429 with `Retry-After` |
| Client disconnects | Request cancelled, slot freed |
| Forward pass fails or runs out of memory | Running requests end with `error`; the server keeps going |
| Engine thread dies | `/health` returns 503 |

## 🔧 Settings

| Environment variable | Default |
|---|---|
| `MINISERVE_MODEL` | `Qwen/Qwen3-0.6B` |
| `MINISERVE_SLOTS` | 16 |
| `MINISERVE_MAX_LEN` | 1024 |
| `MINISERVE_PREFILL_CHUNK` | 256 |
| `MINISERVE_QUEUE_LIMIT` | 64 |
| `MINISERVE_DTYPE` | `bfloat16` |
| `MINISERVE_PREFIX_CACHE` | `on` (or `off`) |

If you run out of GPU memory, lower `MINISERVE_SLOTS` first.

## 🧪 Testing

```bash
.venv/bin/python -m pytest
```

63 tests. Most use a tiny random model on the CPU; those needing the GPU are skipped without one.

| Area | What is checked |
|---|---|
| Cache | Positions, masks, junk writes, reset, a slot filled to exactly 1,024 tokens, prefix copies |
| Equivalence | Cached and batched output match one-at-a-time output token for token in float32, also with the real model |
| Scheduler | 40 mixed requests through 4 slots, first come first served, no starvation, cancellation, failures, prefix reuse from finished, running and overwritten slots |
| API | 400 and 429 cases, stream format, disconnects, emoji and Hindi text |

In bfloat16, small rounding differences between batch shapes can flip a near-tied token, so exact matching is tested in float32.

## 🗺️ What was built

| # | Milestone | Outcome |
|---|---|---|
| 1 | Baseline | Generation with no cache, as the starting point |
| 2 | KV cache | Speed no longer drops as replies get longer |
| 3 | Batched decode | Requests of different lengths share one pass |
| 4 | Continuous batching | New requests join while others are generating |
| 5 | API and streaming | FastAPI server, sampling, cancellation |
| 6 | Benchmarks | Five systems compared, graph generated by script |
| 7 | Demo and docs | Live demo page and this README |

## 📁 Project layout

```text
miniserve/
  cache.py       slot KV cache
  scheduler.py   which request runs where
  engine.py      engine thread: prefill, decode, sampling, finishing
  model.py       loads the model and runs one pass through the cache
  server.py      HTTP API
  sampling.py    greedy, temperature, top-p
  detok.py       tokens to text without broken characters
  metrics.py     live numbers
  config.py      settings
  static/        demo page
bench/           baseline, workload, runner, plots, results/
tests/           cache, equivalence, scheduler, API
docs/            design doc and prefix caching notes
```

## 🔭 Roadmap

Not built yet:

- Paged cache, to stop short requests wasting a whole slot
- Quantization and speculative decoding

Also out of scope for this version: several GPUs, login and a database.

Full design: [docs/DESIGN.md](docs/DESIGN.md)
