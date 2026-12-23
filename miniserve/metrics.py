"""Live numbers. Written by the engine thread, read by the server."""
import math
import time
from collections import deque


def percentile(values, q: float) -> float | None:
    """Nearest-rank percentile: always a value that was really measured."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)] if ordered else None


class Metrics:
    WINDOW_S = 5  # tokens per second covers this many recent seconds

    def __init__(self):
        self.ttft = deque(maxlen=1000)
        self.gaps = deque(maxlen=10000)
        self.recent = deque(maxlen=20000)
        self.steps = 0
        self.occupancy_sum = 0.0
        self.peak_gpu_memory_bytes = 0
        self.prefix_tokens_reused = 0

    def token(self, request) -> None:
        times = request.token_times
        self.recent.append(times[-1])
        if len(times) == 1:
            self.ttft.append(request.ttft)
        else:
            self.gaps.append(times[-1] - times[-2])

    def step(self, decoding: int, slots: int) -> None:
        self.steps += 1
        self.occupancy_sum += decoding / slots

    def snapshot(self) -> dict:
        now = time.perf_counter()
        ttft, gaps = list(self.ttft), list(self.gaps)
        return {
            "ttft_p50_s": percentile(ttft, 0.5),
            "ttft_p95_s": percentile(ttft, 0.95),
            "inter_token_p50_s": percentile(gaps, 0.5),
            "inter_token_p95_s": percentile(gaps, 0.95),
            "tokens_per_s": sum(t > now - self.WINDOW_S for t in list(self.recent)) / self.WINDOW_S,
            "occupancy": self.occupancy_sum / self.steps if self.steps else 0.0,
            "peak_gpu_memory_bytes": self.peak_gpu_memory_bytes,
            "prefix_tokens_reused": self.prefix_tokens_reused,
        }
