# MiniServe: master prompt, design doc and design spec

Dec 23, 2026 · @Sagar Chhikara

MiniServe serves Qwen3-0.6B to 16 users at once from one laptop GPU, with a hand-written KV cache and continuous batching scheduler.

## Setup

1. Download this doc as Markdown and save it in the repo as `docs/DESIGN.md`.
2. Pick a mode in the first line of the master prompt. **GUIDED** (the default) leaves the cache and scheduler for you to write, and the agent does the rest. **BUILD** has the agent write everything.
3. Paste the prompt into your coding agent from the repo root. It stops after every milestone for you to check.

Stay on GUIDED if this is going on your resume. The cache and scheduler are the parts an interviewer will ask you to explain.

## Master prompt

```text
MODE: BUILD         (change to GUIDED to write cache.py and scheduler.py yourself)

You are helping me build MiniServe, a small LLM inference server.
Read docs/DESIGN.md fully before doing anything. It is the source of truth.
If the code and the doc disagree, stop and tell me. Do not pick one silently.

GOAL
Serve Qwen/Qwen3-0.6B on one NVIDIA RTX 4050 (Fedora Linux) to 16 concurrent
users, with streaming, using a KV cache and a continuous batching scheduler
written in this repo.

MODE RULES
GUIDED:
- I write miniserve/cache.py and miniserve/scheduler.py. You never write or
  paste the bodies of those two files, even if a test is failing.
- For them, you create the class and method signatures with docstrings, write
  the failing tests, and explain the idea in plain words.
- When I am stuck, give one hint at a time: first a question, then the line of
  reasoning, then pseudocode. Give real code only if I type SHOW ME.
- Review my version for bugs, shape errors and hidden tensor copies.
- You write everything else.
BUILD:
- You write every file, and explain cache.py and scheduler.py after each one.

HARD RULES
1. Work on one milestone at a time, in the order in DESIGN.md. At the end, run
   the tests, show me the real output, and STOP until I say "next".
2. Do not call model.generate(), generate_batch(), vLLM, SGLang or llama.cpp
   inside miniserve/. They are allowed only in bench/ for comparison.
3. Pin transformers to an exact version. Cache argument names change between
   releases, so check the installed source before you write model calls.
4. Never invent a benchmark number. Every number in the README comes from a
   JSON file in bench/results/ that a script in this repo produced.
5. If a test fails, fix the cause. Do not loosen, skip or delete the test.
6. Only the engine thread touches the model, the cache or the GPU.
7. No new dependency, feature or file outside DESIGN.md without asking me.
8. If you cannot run something here (no GPU, no network), say so plainly and
   give me the exact command to run.

STACK
Python 3.11+, PyTorch, transformers (model and tokenizer only), FastAPI,
uvicorn, pytest, httpx, matplotlib (bench/ only). Demo page: one static HTML file, plain CSS and JS.

LAYOUT
miniserve/  config.py model.py cache.py scheduler.py engine.py sampling.py
            detok.py server.py metrics.py static/index.html
bench/      baseline.py workload.py run.py plot.py results/
tests/      test_cache.py test_equivalence.py test_scheduler.py test_api.py
requirements.txt  README.md

EVERY MILESTONE REPORT
- What works now, in two sentences
- Commands to run it myself
- Test output, copied exactly
- One question that checks I understood this milestone
- Anything that differs from DESIGN.md

START
Reply with (a) the mode you are in, (b) a five-line summary of the design,
(c) anything in DESIGN.md that is unclear or looks wrong. Then wait for me
before starting Milestone 1.
```

## Design doc: how the engine works

A naive server makes user 10 wait for the nine before them. MiniServe runs all active requests in one batch and refills a slot the moment a request finishes.

*Diagram: One engine thread owns the GPU and serves every request (MiniServe architecture · shaded boxes are the two parts you write in GUIDED mode)*

+ Engine thread
  + Scheduler · Fills free slots, runs one · prompt chunk per step
  + Model forward pass · One batch for all running · requests
  + Sampler · Picks tokens, ends · requests, frees slots
  + Slot cache · 16 slots × 1,024 tokens
+ Clients · Demo page, curl, benchmark
+ API server (FastAPI, async) · Checks the request, queues it, streams tokens back over SSE
+ Clients → API server (FastAPI, async)
+ API server (FastAPI, async) → Clients
+ API server (FastAPI, async) → Engine thread: bounded queue
+ Engine thread → API server (FastAPI, async): tokens
+ Scheduler → Model forward pass
+ Model forward pass → Sampler
+ Model forward pass ↔ Slot cache
+ Sampler → Scheduler: repeats for every token step

HTTP code never touches the GPU. It puts requests in a queue and reads tokens back from a per-request stream.

### Scope

- **In v1:** one model, one GPU, 16 slots, streaming, greedy and temperature/top-p sampling, cancellation, metrics, benchmarks, a demo page.
- **Added after v1:** prefix caching.
- **Out of v1:** paged cache, quantization, speculative decoding, several GPUs, login, a database.

### Request lifecycle

1. **Queued:** the request is valid and waiting for a slot.
2. **Prefill:** its prompt is written into the cache, up to 256 tokens per step.
3. **Decode:** it gains one token per step, together with every other running request.
4. **Finished:** it ends on `stop`, `length`, `cancelled` or `error`, and its slot is free for the next step.

### KV cache

The cache is allocated once at startup: keys and values each have shape `[layers, slots, kv_heads, max_len, head_dim]`. For Qwen3-0.6B that is `[28, 16, 8, 1024, 128]`. Each request owns one slot, and each slot has its own length.

```python
class SlotCache:
    lengths: list[int]                        # tokens stored per slot
    def begin(self, rows: slice, n: int, idle=()): ... # -> position_ids [B, n], mask [B, 1, n, view]
    def update(self, k, v, layer_idx, *args, **kwargs): ...  # called by each layer
    def commit(self, slot: int, n: int): ...  # advance a slot after the forward pass
    def reset(self, slot: int): ...           # on finish or cancel
    def copy_prefix(self, source: int, target: int, n: int): ...  # start a slot from another's first n tokens
```

These rules must always hold:

- Position IDs are per row. Row *i* continues from `lengths[i]`, not from the longest row.
- The mask is `True` only for positions a row has really written, up to and including the current token.
- `update` writes in place and returns views, cut to the longest length among the rows in the slice being run (half-prefilled rows included), plus `n`. It never copies the whole cache.
- A half-prefilled row may write one junk token past its length during a decode step. The mask hides it and the next real write replaces it.
- An idle row writes its junk token at the last position (`max_len - 1`). A prompt never reaches that far, so the prompt data left in a free slot stays intact for prefix caching.
- `reset` sets the length to 0 at once. A full slot left idle would make that junk write go out of bounds.

Pass the mask to the model as `{"full_attention": mask}`, so transformers does not build its own.

### Scheduler

Each engine step does this, in order:

1. Drop cancelled requests and reset their slots.
2. If nothing is in prefill and a slot is free, admit the oldest queued request into the lowest free slot.
3. Run at most one prefill chunk (256 tokens) for the request in prefill. If its prompt is done, sample its first token, and finish it right away if that token ends it (`max_tokens` reached or a stop token).
4. Run one decode pass for all decoding requests, from slot 0 to the highest active slot.
5. Sample, stream the tokens out, finish requests and reset their slots.

One chunk per step is what stops a long prompt from freezing everyone else. Using the lowest free slot keeps the decode batch small.

A request is accepted only if `prompt_tokens + max_tokens <= 1024`. Its whole slot is reserved up front, so a running request can never run out of cache, and v1 needs no eviction.

### Prefix caching

A new request whose prompt starts like one a slot already holds copies that part instead of computing it.

- A slot's prompt data stays usable after its request finishes, until a new request is admitted into the slot.
- On admission, the slot with the longest common prefix is the source. It may be running, free, or the slot being filled.
- At most `len(prompt) - 1` tokens are reused, because the last one must run to give the first output token. Matches under 32 tokens are ignored.
- `MINISERVE_PREFIX_CACHE=off` turns it off.

### GPU memory

| Item | Size | How it is worked out |
| --- | --- | --- |
| Weights | about 1.1 GiB | about 596M parameters × 2 bytes (bfloat16) |
| KV cache | 1.75 GiB | 16 slots × 1,024 tokens × 112 KiB |
| KV per token | 112 KiB | 28 layers × 2 × 8 heads × 128 dims × 2 bytes |

That is about 2.9 GiB before PyTorch overhead and working memory. It assumes a 6 GB RTX 4050, so check yours with `nvidia-smi`. If it runs out of memory, lower the slot count first.

### Correctness

Batched output must equal one-at-a-time output, and that is tested in **float32**. In bfloat16, tiny rounding differences between batch shapes can flip a near-tied token, after which the text differs. That is not a bug.

float32 checks with the real weights use 4 slots. At 16 slots, float32 needs about 5.7 GiB for weights and cache, too much for a 6 GB card.

A prototype of this design was run on 23 December 2026 with transformers 5.27.1, on a CPU with a tiny random-weight Qwen3 model. Of 40 mixed-length requests through 4 slots, 40 matched exactly in float32 and 29 in bfloat16. It has not been run on a GPU or with the real weights.

### Decisions

| Decision | Chosen | Rejected | Why |
| --- | --- | --- | --- |
| Model | Qwen3-0.6B | Qwen3.5-0.8B | Every layer uses standard attention, so one cache type is enough |
| Cache layout | Fixed slots | Paged blocks | Much simpler. The cost is wasted memory on short requests |
| Long prompts | 256-token chunks | Whole prompt at once | Running users keep getting tokens |
| Full cache | Reserve on admission | Evict and recompute | No request is ever paused halfway |
| Concurrency | One engine thread | Async model calls | A forward pass would block the event loop |
| Model code | transformers model, own cache | Rewrite the model | The project is about serving, not re-implementing Qwen |

Paged blocks are the natural v2. Hugging Face’s own engine [pages its cache](https://huggingface.co/docs/transformers/main/continuous_batching_architecture.md) so that requests of different lengths share one pool.

### Failure handling

| What happens | What MiniServe does |
| --- | --- |
| Queue is full (64 waiting) | Returns 429 with `Retry-After` |
| Prompt + `max_tokens` over 1,024 | Returns 400 and says by how much |
| Client disconnects | Cancels the request and frees its slot by the next step |
| One request fails outside the forward pass | Ends that request with `error`; others continue |
| Forward pass fails or runs out of memory | Ends all running requests with `error`, resets every slot, keeps serving |
| Engine thread dies | `/health` returns 503 |

## Design spec: API and demo page

The API copies the shape of OpenAI's chat endpoint, so existing clients can point at MiniServe by changing the base URL.

### Endpoints

| Endpoint | Purpose | Returns |
| --- | --- | --- |
| `POST /v1/chat/completions` | Generate a reply | SSE stream, or JSON when `stream` is false |
| `GET /health` | Is the engine alive | 200 or 503 |
| `GET /metrics` | Live numbers | JSON |
| `GET /events` | Slot states for the demo page | SSE, about 10 updates a second |
| `POST /demo` | Queue 1 to 16 copies of a prompt for the demo page. Browsers allow about 6 connections per site, so the page cannot hold 16 streams | JSON |
| `POST /mode` | Limit the scheduler to 1 slot or 16; running requests finish first (Milestone 7) | JSON |
| `GET /` | Demo page | HTML |

### Chat request

| Field | Type | Default | Limits |
| --- | --- | --- | --- |
| `messages` | list | required | Roles: system, user, assistant |
| `max_tokens` | int | 256 | 1 to 1,023 |
| `temperature` | float | 0.7 | 0 to 2; 0 means greedy |
| `top_p` | float | 0.9 | above 0, up to 1 |
| `seed` | int | none | Own random generator per request |
| `stream` | bool | false |  |

The chat template runs with `enable_thinking=False`, so short replies are not spent on reasoning text.

Each streamed event looks like this, and the stream ends with `data: [DONE]`:

```text
data: {"id":"req_12","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":" index"},"finish_reason":null}]}
```

One emoji or Hindi letter can span several tokens. Hold back text until it decodes to complete characters, so the user never sees `�`.

### Metrics

- **TTFT:** time from the request arriving to its first token, including queue time (p50 and p95).
- **Inter-token latency:** gap between tokens of one request (p50 and p95).
- **Throughput:** output tokens per second across all requests.
- **Occupancy:** decoding slots divided by total slots, averaged over steps.
- **Also:** queue length, active requests, peak GPU memory, prompt tokens reused by prefix caching.

### Config

All settings live in `config.py` and can be overridden by environment variables.

| Setting | Default |
| --- | --- |
| `MINISERVE_MODEL` | `Qwen/Qwen3-0.6B` |
| `MINISERVE_SLOTS` | 16 |
| `MINISERVE_MAX_LEN` | 1024 |
| `MINISERVE_PREFILL_CHUNK` | 256 |
| `MINISERVE_QUEUE_LIMIT` | 64 |
| `MINISERVE_DTYPE` | `bfloat16` |
| `MINISERVE_PREFIX_CACHE` | `on` |

### Demo page

The page makes continuous batching visible: 16 lanes, one per slot, that fill, stream and refill in front of the viewer.

- **Top bar:** name, live tokens per second in large digits, p95 TTFT, queue length.
- **Controls:** a prompt box, `Send`, `Send 16 at once`, and a `One at a time / Continuous` switch that limits the scheduler to 1 slot or 16.
- **Lanes:** slot number, state, the last line of streaming text, token count. A new request flashes its lane once.
- **Queue strip:** one small block per waiting request, above the lanes.
- **Tap a lane:** opens the full reply and that request's TTFT and tokens per second.

| Token | Value | Used for |
| --- | --- | --- |
| Background | `#0F1512` | Page |
| Surface | `#18211C` | Lanes, controls |
| Text | `#E8EFEA` | Main text |
| Muted | `#93A39A` | Labels, idle lanes |
| Queued | `#7FB4F0` | Waiting requests |
| Prefill | `#F2B84B` | Reading the prompt |
| Decode | `#5FD38D` | Generating |
| Error | `#F2766D` | Failed or cancelled |

Use the system UI font for text and `ui-monospace` for numbers and token output. Spacing goes in steps of 8 px, and corners are 8 px.

The page must also meet these rules:

- Every state is written as a word as well as a colour.
- Under 700 px wide, lanes become one column and stay readable without sideways scrolling.
- Motion is off when the system asks for reduced motion.
- **Empty:** "No requests yet. Send one, or send 16 at once."
- **Server down:** "MiniServe is not responding. Check the terminal where it is running." It retries every 2 seconds.

## Milestones

Each milestone ends with something you can run. Do not start the next until its check passes.

1. **Baseline.** `bench/baseline.py` generates with no cache. *Check:* TTFT and tokens per second at 50, 200 and 500 tokens are saved to `bench/results/`.
2. **KV cache, one request.** You write `cache.py`. *Check:* float32 output equals the baseline token for token, and speed no longer collapses as the text gets longer.
3. **Batched decode.** Several slots with different lengths run in one pass. *Check:* prompts of 1, 17 and 300 tokens together give the same float32 output as each one alone.
4. **Continuous batching.** You write `scheduler.py`. *Check:* 40 mixed requests through 4 slots all match in float32, and at least one joins while others are decoding.
5. **API and streaming.** Server, sampling, detokenizer, cancellation. *Check:* 16 `curl` clients stream at once, and killing one frees its slot.
6. **Benchmarks.** Workload, runner and plots. *Check:* one command recreates every number and graph in the README.
7. **Demo page and README.** *Check:* someone else can clone the repo and run it using only the README.

## Tests

- **Cache:** per-row positions, mask values, junk writes hidden, reset, a slot filled to exactly 1,024 tokens.
- **Equivalence:** batched against one at a time in float32, on a tiny random Qwen3 model so it runs on CPU in CI.
- **Scheduler:** first come first served, no starvation, long prompt does not block decoding for more than one chunk, cancel during prefill and during decode.
- **API:** 400 and 429 cases, stream format, disconnect frees the slot, emoji and Hindi text stay intact.

## Benchmark plan

Run the same seeded workload against five systems, at 1, 4, 8 and 16 concurrent users.

| System | What it shows |
| --- | --- |
| No cache, one at a time | The starting point |
| Own cache, one at a time | Gain from the KV cache |
| Own cache, fixed batches | Gain from batching |
| MiniServe | Gain from continuous batching |
| Hugging Face `generate_batch()` | How close it is to a production implementation |

The workload is 200 prompts with output lengths spread from 32 to 256 tokens. Mixed lengths matter: with equal lengths, fixed batches look as good as continuous ones.

Ignore the stop token during benchmarks so every system generates the same number of tokens. This is an internal engine flag, not an API field. The fixed-batch system lives in `bench/`. Warm up first, run each setting three times and report the median. Record the GPU, driver, PyTorch and transformers versions with each result.

## Done means

- [ ] 16 clients stream at the same time without errors
- [ ] All float32 equivalence tests pass
- [ ] At 16 users, MiniServe beats fixed batches on both throughput and p95 TTFT
- [ ] The README shows the graph, the exact hardware, and where Hugging Face is faster
- [ ] You can explain the mask, the position IDs and the scheduler step without notes

## Sources

- [Qwen3-0.6B model config](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json): layers, heads and dimensions behind the memory figures
- [Hugging Face continuous batching architecture](https://huggingface.co/docs/transformers/main/continuous_batching_architecture.md): chunked prefill, scheduling and paged cache
