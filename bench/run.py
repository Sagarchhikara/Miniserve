"""Recreates every number and graph in the README: python -m bench.run

Closed loop: each user sends a request, waits for the whole reply, then sends the next one.
Runs in process, without HTTP. Each system gets its own process, so none inherits GPU memory.
"""
import argparse
import functools
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

import torch

from bench.baseline import MODEL, RESULTS, environment, generate_no_cache
from bench.workload import make_shared_workload, make_workload
from miniserve.engine import Engine
from miniserve.metrics import percentile
from miniserve.model import load_model
from miniserve.scheduler import Request, Scheduler

SLOTS = 16
USERS = [4, 8, 16]


class FixedBatchScheduler(Scheduler):
    """Takes a batch from the queue and admits nobody else until all of it has finished."""

    left = 0

    def admit(self):
        if not self.running():
            self.left = min(len(self.waiting), len(self.slots))
        request = super().admit() if self.left else None
        self.left -= request is not None
        return request


def summary(ttfts: list[float], tokens: int, seconds: float) -> dict:
    return {
        "tokens_per_s": tokens / seconds,
        "ttft_p50_s": percentile(ttfts, 0.5),
        "ttft_p95_s": percentile(ttfts, 0.95),
        "seconds": seconds,
    }


def drive(engine: Engine, workload, users: int) -> tuple[list[Request], float]:
    """This thread acts as the engine thread. A finished request sends its user's next one."""
    todo, done = iter(workload), []

    def send_next(text="", reason="length"):
        if reason and (item := next(todo, None)):
            request = Request(*item, ignore_eos=True, on_event=send_next)
            done.append(request)
            engine.submit(request)

    start = time.perf_counter()
    for _ in range(users):
        send_next()
    while engine.scheduler.has_work():
        engine.step()
    seconds = time.perf_counter() - start
    assert [len(r.tokens) for r in done] == [n for _, n in workload]
    return done, seconds


def one_at_a_time(served: list[tuple[float, float]], tokens: int, users: int) -> dict:
    """Work out queueing from measured (first token, whole reply) times of each request.

    With one server and no overlap, the number of users changes only the waiting, so the
    slow systems are measured once instead of once per user count.
    """
    ends, ttfts = [], []
    for i, (first, whole) in enumerate(served):
        arrived = ends[i - users] if i >= users else 0.0
        started = ends[-1] if ends else 0.0
        ttfts.append(started - arrived + first)
        ends.append(started + whole)
    return summary(ttfts, tokens, ends[-1])


def run_no_cache(model, workload, short):
    def once():
        times = [generate_no_cache(model, p, n)[1] for p, n in short]
        return {u: one_at_a_time([(t[0], t[-1]) for t in times], sum(n for _, n in short), u) for u in [1, *USERS]}

    generate_no_cache(model, *workload[0])
    return once


def run_own_cache(model, workload, short):
    engine = Engine(model, slots=1, prefix_cache=False)  # repeats reuse the prompts, which would skip prefill

    def once():
        served, _ = drive(engine, short, 1)
        times = [(r.ttft, r.token_times[-1] - r.arrived) for r in served]
        return {u: one_at_a_time(times, sum(n for _, n in short), u) for u in [1, *USERS]}

    drive(engine, workload[:2], 1)
    return once


def run_batched(scheduler, prefix_cache=False, users=USERS):
    def setup(model, workload, short):
        engine = Engine(model, slots=SLOTS, scheduler=scheduler(SLOTS), prefix_cache=prefix_cache)

        def once():
            results = {}
            for u in users:
                done, seconds = drive(engine, workload, u)
                results[u] = summary([r.ttft for r in done], sum(n for _, n in workload), seconds)
            return results

        drive(engine, workload[-SLOTS:], SLOTS)  # the last ones, so the first prompts are not already cached
        return once

    return setup


def run_hugging_face(model, workload, short, sharing=False, users=(*USERS, 1)):
    """The engine behind generate_batch(), fed request by request so it sees the same closed loop."""
    from transformers import ContinuousBatchingConfig, GenerationConfig

    generation = GenerationConfig(do_sample=False, eos_token_id=-1, max_new_tokens=256)
    # Sharing is off in the main benchmark because repeats reuse the prompts, which would skip prefill.
    # Same cache size as MiniServe. The default, 90% of free memory, runs out on a 6 GB card.
    batching = ContinuousBatchingConfig(allow_block_sharing=sharing, page_size=256, num_blocks=SLOTS * 1024 // 256)

    def closed_loop(manager, items, users):
        todo, sent, ttfts, tokens = iter(items), {}, [], 0

        def send_next():
            if item := next(todo, None):
                now = time.perf_counter()
                sent[manager.add_request(item[0], max_new_tokens=item[1], record_timestamps=True)] = now, item[1]

        start = time.perf_counter()
        for _ in range(users):
            send_next()
        while len(ttfts) < len(items):
            result = manager.get_result(timeout=5)
            if result is None:
                assert manager.is_running(), "Hugging Face engine stopped"
                continue
            assert result.error is None, result.error
            if result.is_finished():
                sent_at, expected = sent[result.request_id]
                assert len(result.generated_tokens) == expected
                ttfts.append(result.timestamps[0] - sent_at)
                tokens += expected
                send_next()
        return summary(ttfts, tokens, time.perf_counter() - start)

    def once():
        with model.continuous_batching_context_manager(
            generation_config=generation, continuous_batching_config=batching, timeout=5
        ) as manager:
            closed_loop(manager, workload[:SLOTS], SLOTS)
            return {u: closed_loop(manager, short if u == 1 else workload, u) for u in users}

    return once


SYSTEMS = {
    "no_cache": run_no_cache,
    "own_cache": run_own_cache,
    "fixed_batches": run_batched(FixedBatchScheduler),
    "miniserve": run_batched(Scheduler),
    "hugging_face": run_hugging_face,
}
SHARED_PREFIX_SYSTEMS = {
    "prefix_off": run_batched(Scheduler, users=[SLOTS]),
    "prefix_on": run_batched(Scheduler, prefix_cache=True, users=[SLOTS]),
    "prefix_hugging_face": functools.partial(run_hugging_face, sharing=True, users=[SLOTS]),
}
ALL_SYSTEMS = SYSTEMS | SHARED_PREFIX_SYSTEMS


def run_system(name: str, args) -> None:
    workload = (make_shared_workload if name in SHARED_PREFIX_SYSTEMS else make_workload)(args.prompts)
    short = workload[: args.serial_prompts]
    model = load_model(MODEL, torch.bfloat16)
    once = ALL_SYSTEMS[name](model, workload, short)
    repeats = [once() for _ in range(args.repeats)]
    medians = {
        users: {key: statistics.median(r[users][key] for r in repeats) for key in repeats[0][users]}
        for users in sorted(repeats[0])
    }
    (RESULTS / f"bench_{name}.json").write_text(json.dumps({
        "system": name,
        "created": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "dtype": "bfloat16",
        "prompts": args.prompts,
        "serial_prompts": args.serial_prompts,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        "environment": environment(),
        "median": medians,
        "repeats": repeats,
    }, indent=2) + "\n")
    for users, m in medians.items():
        spread = [round(r[users]["tokens_per_s"]) for r in repeats]
        print(f"{name:19} {users:2} users  {m['tokens_per_s']:6.0f} tok/s {spread}  "
              f"p95 TTFT {m['ttft_p95_s']:7.2f} s  ({m['seconds']:.0f} s)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=int, default=200)
    parser.add_argument("--serial-prompts", type=int, default=30, help="prompts for one-at-a-time runs, which are slow")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--system", choices=ALL_SYSTEMS, help="run only this one, and draw nothing")
    args = parser.parse_args()
    if args.system:
        return run_system(args.system, args)
    options = [f"--prompts={args.prompts}", f"--serial-prompts={args.serial_prompts}", f"--repeats={args.repeats}"]
    commands = [["bench.baseline"], ["bench.baseline", "--cached"],
                *(["bench.run", f"--system={name}", *options] for name in ALL_SYSTEMS), ["bench.plot"]]
    for command in commands:
        subprocess.run([sys.executable, "-m", *command], check=True)


if __name__ == "__main__":
    main()
