"""The engine thread: the only code that touches the model, the cache or the GPU."""
import logging
import threading
import time

import torch

from miniserve.detok import Detokenizer
from miniserve.metrics import Metrics
from miniserve.model import forward, make_cache
from miniserve.sampling import sample
from miniserve.scheduler import Request, Scheduler

log = logging.getLogger("miniserve")

MIN_PREFIX = 32  # shorter matches are not worth a copy


class QueueFull(Exception):
    pass


class Engine:
    def __init__(self, model, tokenizer=None, slots=16, max_len=1024, prefill_chunk=256, queue_limit=64,
                 scheduler: Scheduler | None = None, prefix_cache=True):
        self.model = model
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.prefill_chunk = prefill_chunk
        self.queue_limit = queue_limit
        self.prefix_cache = prefix_cache
        self.cache = make_cache(model, slots, max_len)
        self.scheduler = scheduler or Scheduler(slots)
        self.last: list[Request | None] = [None] * slots  # newest request each slot has held; its prompt data is still there
        self.metrics = Metrics()
        eos = model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self._changed = threading.Condition()  # guards the queue, wakes the thread
        self._stopping = False
        self.thread = threading.Thread(target=self._run, name="engine", daemon=True)

    # Called from other threads

    def submit(self, request: Request) -> None:
        if len(request.prompt) + request.max_tokens > self.max_len:
            raise ValueError("prompt + max_tokens is longer than a slot")
        with self._changed:
            if len(self.scheduler.waiting) >= self.queue_limit:
                raise QueueFull
            self.scheduler.waiting.append(request)
            self._changed.notify()

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        with self._changed:
            self._stopping = True
            self._changed.notify()
        self.thread.join()

    # Engine thread only

    def _run(self) -> None:
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._stopping or self.scheduler.has_work())
            if self._stopping:
                return
            self.step()

    def step(self) -> None:
        with self._changed:
            for request in self.scheduler.cancelled():
                self._finish(request, "cancelled")
            admitted = self.scheduler.admit()
        if admitted:
            source, reused = self._longest_prefix(admitted.prompt)  # before the slot changes hands
            self.last[admitted.slot] = admitted
            if self.tokenizer:
                admitted.detok = Detokenizer(self.tokenizer)
        try:
            if admitted and reused:
                self.cache.copy_prefix(source, admitted.slot, reused)
                admitted.prefilled = reused
                self.metrics.prefix_tokens_reused += reused
            self._prefill()
            self._decode()
        except Exception:
            log.exception("Forward pass failed; ending all running requests")
            for request in self.scheduler.running():
                self._finish(request, "error")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _longest_prefix(self, prompt: list[int]) -> tuple[int, int]:
        """The slot whose cached prompt shares the most leading tokens with this one, and how many."""
        best = 0, 0
        if self.prefix_cache:
            for slot, held in enumerate(self.last):
                if held:
                    # the last prompt token must run, to give the first output token
                    pairs = list(zip(prompt[:-1], held.prompt[: held.prefilled]))
                    n = next((i for i, (a, b) in enumerate(pairs) if a != b), len(pairs))
                    if n >= MIN_PREFIX and n > best[1]:
                        best = slot, n
        return best

    def _prefill(self) -> None:
        request = self.scheduler.prefilling()
        if not request:
            return
        chunk = request.prompt[request.prefilled : request.prefilled + self.prefill_chunk]
        ids = torch.tensor([chunk], device=self.model.device)
        logits = forward(self.model, self.cache, slice(request.slot, request.slot + 1), ids)
        self.cache.commit(request.slot, len(chunk))
        request.prefilled += len(chunk)
        if request.prefilled == len(request.prompt):
            request.state = "decode"
            self._sample(logits, [request])

    def _decode(self) -> None:
        requests = self.scheduler.decoding()
        self.metrics.step(len(requests), len(self.scheduler.slots))
        if not requests:
            return
        # Rows in between that are idle or prefilling get token 0; that write is never committed
        ids = [[0] for _ in range(requests[-1].slot + 1)]
        for request in requests:
            ids[request.slot] = [request.tokens[-1]]
        idle = [slot for slot in range(len(ids)) if self.scheduler.slots[slot] is None]
        logits = forward(self.model, self.cache, slice(0, len(ids)), torch.tensor(ids, device=self.model.device), idle)
        for request in requests:
            self.cache.commit(request.slot, 1)
        self._sample(logits[[r.slot for r in requests]], requests)

    def _sample(self, logits: torch.Tensor, requests: list[Request]) -> None:
        tokens = sample(logits, [r.temperature for r in requests], [r.top_p for r in requests],
                        [r.rng.random() for r in requests])
        now = time.perf_counter()
        for request, token in zip(requests, tokens):
            try:
                self._emit(request, token, now)
            except Exception:
                log.exception("Request %s failed", request.id)
                if request.state != "finished":
                    self._finish(request, "error")

    def _emit(self, request: Request, token: int, now: float) -> None:
        request.tokens.append(token)
        request.token_times.append(now)
        self.metrics.token(request)
        if token in self.eos and not request.ignore_eos:
            return self._finish(request, "stop")
        text = request.detok.push(token) if request.detok else ""
        request.text += text
        if len(request.tokens) == request.max_tokens:
            return self._finish(request, "length", text)
        request.on_event(text, None)

    def _finish(self, request: Request, reason: str, text: str = "") -> None:
        """Free the slot first, so nothing that fails afterwards can leak it."""
        self.scheduler.remove(request)
        request.finish_reason = reason
        if request.slot is not None:
            self.cache.reset(request.slot)
        if self.model.device.type == "cuda":
            self.metrics.peak_gpu_memory_bytes = torch.cuda.max_memory_allocated()
        try:
            if request.detok and reason in ("stop", "length"):
                rest = request.detok.flush()
                request.text += rest
                text += rest
            request.on_event(text, reason)
        except Exception:
            log.exception("Could not deliver the end of %s", request.id)
