# Plan: prefix caching (not built yet)

Status: future work. DESIGN.md lists prefix caching as out of v1, so add it there before writing code.

## Idea

Many requests start with the same text, such as a system prompt. Their keys and values for that part are identical, so copy them from a slot that already has them and prefill only the rest.

## Design (fixed slots, no paging)

1. Each slot remembers which **prompt** tokens its cache data holds. The data stays after the request finishes, until the slot is written again.
2. On admission, find the slot with the longest common prefix with the new prompt.
3. Reuse at most `len(prompt) - 1` tokens: the last one must still run to produce the first output token.
4. Copy that prefix into the new slot (every layer, keys and values), set its length and `prefilled` to the prefix length, then prefill as usual.
5. Skip reuse below a minimum length (start with 32 tokens).

## Trap: junk writes destroy old data

`reset` sets a slot's length to 0, and every decode pass writes a junk token at that length for idle rows below the highest active one. That overwrites token 0 of the data we want to reuse.

Fix: in `begin`, during a decode pass, make idle rows write at the last position (`max_len - 1`). A prompt is at most `max_len - 1` tokens, so retained prompt data never reaches it. The cache needs to be told which rows are idle. Half-prefilled rows are fine as they are.

Also: stop trusting a slot's old data as soon as a new request starts writing into it.

## Steps

| Step | Change | Check |
|---|---|---|
| 1 | Idle rows write at the last position | New cache test: data survives reset plus decode passes |
| 2 | `SlotCache.copy_prefix(source, target, n)` | Copied values equal the source; lengths correct |
| 3 | Scheduler or engine tracks prompt tokens per slot and picks the longest match | Tests: no match, partial, whole prompt, source still running, source being overwritten |
| 4 | Count reused tokens in `/metrics` | API test |
| 5 | Shared-prefix workload in `bench/`, run with the feature on and off | JSON in `bench/results/`, README table |

## Watch out for

- **Equivalence:** float32 output with reuse must match output without it.
- **Benchmarks:** the current workload uses random prompts, so it will show no gain. Hugging Face runs with block sharing off; turn it on for the shared-prefix comparison.
- **Privacy:** reuse across users can leak, through timing, that someone sent the same text. Fine for a local server; note it in the README.
- **Setting:** `MINISERVE_PREFIX_CACHE`, on or off, so the two can be compared.
