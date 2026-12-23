"""Decides which request runs where. Plain Python: no tensors, no GPU, no threads."""
import itertools
import random
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

_ids = itertools.count(1)


@dataclass(eq=False)
class Request:
    prompt: list[int]
    max_tokens: int
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None
    ignore_eos: bool = False  # benchmarks only, not an API field
    on_event: Callable[[str, str | None], None] = lambda text, finish_reason: None

    id: str = field(default_factory=lambda: f"req_{next(_ids)}")
    state: str = "queued"  # queued -> prefill -> decode -> finished
    slot: int | None = None
    prefilled: int = 0  # prompt tokens already in the cache
    tokens: list[int] = field(default_factory=list)
    text: str = ""
    finish_reason: str | None = None  # stop, length, cancelled or error
    cancelled: bool = False  # set by any thread, acted on by the engine
    arrived: float = field(default_factory=time.perf_counter)
    token_times: list[float] = field(default_factory=list)
    detok: object = None

    def __post_init__(self):
        self.rng = random.Random(self.seed)

    @property
    def ttft(self) -> float | None:
        return self.token_times[0] - self.arrived if self.token_times else None


class Scheduler:
    def __init__(self, slots: int):
        self.waiting: deque[Request] = deque()
        self.slots: list[Request | None] = [None] * slots
        self.limit = slots  # most requests allowed to run at once

    def running(self) -> list[Request]:
        return [r for r in self.slots if r]

    def has_work(self) -> bool:
        return bool(self.waiting) or any(self.slots)

    def cancelled(self) -> list[Request]:
        return [r for r in [*self.waiting, *self.running()] if r.cancelled]

    def prefilling(self) -> Request | None:
        return next((r for r in self.running() if r.state == "prefill"), None)

    def decoding(self) -> list[Request]:
        return [r for r in self.running() if r.state == "decode"]

    def admit(self) -> Request | None:
        """Move the oldest waiting request into the lowest free slot, one prefill at a time."""
        if not self.waiting or self.prefilling() or len(self.running()) >= self.limit:
            return None
        request = self.waiting.popleft()
        request.slot = self.slots.index(None)
        request.state = "prefill"
        self.slots[request.slot] = request
        return request

    def remove(self, request: Request) -> None:
        """Take a finished or cancelled request out of its slot, or out of the queue."""
        if request.slot is None:
            self.waiting.remove(request)
        else:
            self.slots[request.slot] = None
        request.state = "finished"
