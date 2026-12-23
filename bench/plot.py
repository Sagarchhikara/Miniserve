"""Draws the README graph and fills in the README tables, using only bench/results/*.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bench.baseline import RESULTS

README = Path(__file__).parent.parent / "README.md"
START, END = "<!-- bench:start (written by bench/plot.py) -->", "<!-- bench:end -->"
USERS = [1, 4, 8, 16]
SYSTEMS = {
    "miniserve": ("MiniServe (continuous)", "#257de0", "o"),
    "hugging_face": ("Hugging Face", "#f47230", "s"),
    "fixed_batches": ("Fixed batches", "#00b894", "^"),
    "own_cache": ("Own cache, one at a time", "#f2a600", "D"),
    "no_cache": ("No cache, one at a time", "#ee7fac", "v"),
}

SHARED_PREFIX_SYSTEMS = {
    "prefix_on": "MiniServe, prefix caching on",
    "prefix_off": "MiniServe, prefix caching off",
    "prefix_hugging_face": "Hugging Face, block sharing on",
}


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def table(title: str, results: dict, key: str, fmt: str) -> list[str]:
    lines = [f"| {title} | " + " | ".join(f"{u} user{'s' * (u > 1)}" for u in USERS) + " |", "|---" * 5 + "|"]
    for name, (label, _, _) in SYSTEMS.items():
        lines.append(f"| {label} | " + " | ".join(format(results[name][u][key], fmt) for u in USERS) + " |")
    return [*lines, ""]


def draw(results: dict) -> None:
    plt.rcParams.update({"font.size": 11, "text.color": "#191919", "axes.labelcolor": "#666666",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5))
    for axis, key, title in [(left, "tokens_per_s", "Output tokens per second (higher is better)"),
                             (right, "ttft_p95_s", "p95 time to first token, seconds, log scale (lower is better)")]:
        for name, (label, color, marker) in SYSTEMS.items():
            axis.plot(USERS, [results[name][u][key] for u in USERS], color=color, marker=marker,
                      label=label, linewidth=2, markersize=8, markeredgecolor="white")
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_xticks(USERS)
        axis.set_xlabel("Users at the same time")
        axis.grid(axis="y", color="#e6e6e6", linewidth=1)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(length=0)
    left.set_ylim(bottom=0)
    right.set_yscale("log")
    right.yaxis.set_major_formatter("{x:g}")
    fig.legend(*left.get_legend_handles_labels(), loc="upper left", ncols=5, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(RESULTS / "benchmark.png", dpi=150)


def main():
    files = {name: load(f"bench_{name}") for name in SYSTEMS}
    results = {name: {int(u): m for u, m in f["median"].items()} for name, f in files.items()}
    for name in ("miniserve", "fixed_batches"):  # with one user, both are the own-cache run
        results[name][1] = results["own_cache"][1]
    draw(results)

    run = files["miniserve"]
    env = run["environment"]
    plain, cached = load("baseline_bfloat16"), load("cached_bfloat16")
    shared = {name: load(f"bench_{name}") for name in SHARED_PREFIX_SYSTEMS}
    on_battery = not all(f["environment"]["plugged_in"] for f in shared.values())
    lines = [
        "![Throughput and p95 time to first token against users](bench/results/benchmark.png)", "",
        *table("Tokens per second", results, "tokens_per_s", ".0f"),
        *table("p95 TTFT (seconds)", results, "ttft_p95_s", ".2f"),
        f"Median of {len(run['repeats'])} runs, {run['prompts']} prompts ({run['serial_prompts']} for one-at-a-time and one-user runs), "
        f"{run['dtype']}. {env['gpu']}, driver {env['driver']}, Python {env['python']}, PyTorch {env['torch']}, "
        f"transformers {env['transformers']}, {'plugged in' if env['plugged_in'] else 'on battery'}. "
        f"Peak GPU memory: MiniServe {run['peak_gpu_memory_bytes'] / 2**30:.1f} GiB, "
        f"Hugging Face {files['hugging_face']['peak_gpu_memory_bytes'] / 2**30:.1f} GiB.", "",
        "The cache alone, for one request with a short prompt:", "",
        "| Output tokens | No cache | Own cache |", "|---|---|---|",
        *(f"| {a['output_tokens']} | {a['median_tokens_per_s']:.0f} tok/s | {b['median_tokens_per_s']:.0f} tok/s |"
          for a, b in zip(plain["runs"], cached["runs"])), "",
        "Prefix caching at 16 users, when every prompt starts with the same 512 tokens"
        + (" (run on battery, so compare these only with each other):" if on_battery else ":"), "",
        "| System | Tokens per second | p50 TTFT | p95 TTFT |", "|---|---|---|---|",
        *(f"| {label} | {m['tokens_per_s']:.0f} | {m['ttft_p50_s']:.3f} s | {m['ttft_p95_s']:.3f} s |"
          for label, m in ((label, shared[name]["median"]["16"]) for name, label in SHARED_PREFIX_SYSTEMS.items())),
    ]
    before, rest = README.read_text().split(START)
    README.write_text("\n".join([before + START, *lines, END]) + rest.split(END)[1])
    print("Wrote README.md tables and bench/results/benchmark.png")


if __name__ == "__main__":
    main()
