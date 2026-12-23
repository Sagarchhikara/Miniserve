"""HTTP API. Never touches the GPU: it queues requests and relays text from the engine thread.

Run from the repo root: python -m miniserve.server
"""
import asyncio
import json
import time
from pathlib import Path
from typing import Literal

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi import Request as HttpRequest
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from miniserve import config
from miniserve.engine import Engine, QueueFull
from miniserve.scheduler import Request

PAGE = Path(__file__).parent / "static" / "index.html"


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    max_tokens: int = Field(256, ge=1, le=1023)
    temperature: float = Field(0.7, ge=0, le=2)
    top_p: float = Field(0.9, gt=0, le=1)
    seed: int | None = None
    stream: bool = False


class Demo(BaseModel):
    prompt: str = Field(min_length=1)
    count: int = Field(1, ge=1, le=16)


class Mode(BaseModel):
    continuous: bool


def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def lane(slot: int, request: Request | None) -> dict:
    if request is None:
        return {"slot": slot, "state": "idle"}
    times = request.token_times
    return {
        "slot": slot,
        "id": request.id,
        "state": request.finish_reason or request.state,
        "text": request.text,
        "tokens": len(request.tokens),
        "ttft_s": request.ttft,
        "tokens_per_s": (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else None,
    }


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="MiniServe")

    @app.exception_handler(HTTPException)
    async def http_error(_, error: HTTPException):
        return JSONResponse({"error": {"message": error.detail}}, error.status_code, error.headers)

    @app.exception_handler(RequestValidationError)
    async def bad_request(_, error: RequestValidationError):
        detail = "; ".join(f"{'.'.join(map(str, e['loc'][1:]))}: {e['msg']}" for e in error.errors())
        return JSONResponse({"error": {"message": detail}}, 400)

    def live_numbers() -> dict:
        return engine.metrics.snapshot() | {
            "queue_length": len(engine.scheduler.waiting),
            "active_requests": len(engine.scheduler.running()),
        }

    def submit(body: ChatRequest, on_event) -> Request:
        if not engine.thread.is_alive():
            raise HTTPException(503, "The engine is not running")
        text = engine.tokenizer.apply_chat_template(
            [m.model_dump() for m in body.messages],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        prompt = engine.tokenizer.encode(text, add_special_tokens=False)
        over = len(prompt) + body.max_tokens - engine.max_len
        if over > 0:
            raise HTTPException(400, f"The prompt is {len(prompt)} tokens and max_tokens is {body.max_tokens}: "
                                     f"{over} over the limit of {engine.max_len}")

        request = Request(prompt, body.max_tokens, body.temperature, body.top_p, body.seed, on_event=on_event)
        try:
            engine.submit(request)
        except QueueFull:
            raise HTTPException(429, "The queue is full, try again shortly", {"Retry-After": "1"})
        return request

    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest, http: HttpRequest):
        loop, queue = asyncio.get_running_loop(), asyncio.Queue()
        request = submit(body, lambda text, reason: loop.call_soon_threadsafe(queue.put_nowait, (text, reason)))

        async def events():
            """Yield (text, finish_reason) until the end; cancel the request if the client leaves."""
            try:
                while not await http.is_disconnected():
                    try:
                        text, reason = await asyncio.wait_for(queue.get(), 0.5)
                    except TimeoutError:
                        continue  # nothing yet: go and check the client is still there
                    yield text, reason
                    if reason:
                        return
            finally:
                request.cancelled = True  # no effect once finished

        base = {"id": request.id, "created": int(time.time()), "model": config.MODEL}

        async def stream():
            async for text, reason in events():
                if text or reason:
                    choice = {"index": 0, "delta": {"content": text} if text else {}, "finish_reason": reason}
                    yield sse(base | {"object": "chat.completion.chunk", "choices": [choice]})
            yield "data: [DONE]\n\n"

        if body.stream:
            return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

        async for _, reason in events():
            pass
        if request.finish_reason == "error":
            raise HTTPException(500, "Generation failed")
        message = {"role": "assistant", "content": request.text}
        return base | {
            "object": "chat.completion",
            "choices": [{"index": 0, "message": message, "finish_reason": request.finish_reason}],
            "usage": {
                "prompt_tokens": len(request.prompt),
                "completion_tokens": len(request.tokens),
                "total_tokens": len(request.prompt) + len(request.tokens),
            },
        }

    @app.get("/health")
    async def health():
        alive = engine.thread.is_alive()
        return JSONResponse({"status": "ok" if alive else "engine stopped"}, 200 if alive else 503)

    @app.get("/metrics")
    async def metrics():
        return live_numbers()

    @app.get("/events")
    async def slot_events():
        async def stream():
            while engine.thread.is_alive():  # a dead engine ends the stream, so the page shows it
                yield sse({
                    "slots": [lane(i, r) for i, r in enumerate(list(engine.last))],
                    "queue": [r.id for r in engine.scheduler.waiting.copy()],
                    "continuous": engine.scheduler.limit > 1,
                    "metrics": live_numbers(),
                })
                await asyncio.sleep(0.1)

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.post("/demo")
    async def demo(body: Demo):
        """Browsers open about 6 connections per site, so the page cannot hold 16 streams itself."""
        chat = ChatRequest(messages=[Message(role="user", content=body.prompt)])
        return {"ids": [submit(chat, lambda text, reason: None).id for _ in range(body.count)]}

    @app.post("/mode")
    async def mode(body: Mode):
        engine.scheduler.limit = len(engine.scheduler.slots) if body.continuous else 1
        return {"continuous": body.continuous, "limit": engine.scheduler.limit}

    @app.get("/")
    async def page():
        return FileResponse(PAGE)

    return app


def main():
    from transformers import AutoTokenizer

    from miniserve.model import load_model

    engine = Engine(
        load_model(config.MODEL, getattr(torch, config.DTYPE)), AutoTokenizer.from_pretrained(config.MODEL),
        config.SLOTS, config.MAX_LEN, config.PREFILL_CHUNK, config.QUEUE_LIMIT,
        prefix_cache=config.PREFIX_CACHE,
    )
    engine.start()
    # Local only: there is no login, and /events shows every user's text
    uvicorn.run(create_app(engine), host="127.0.0.1", port=8000, timeout_graceful_shutdown=1)
    engine.stop()


if __name__ == "__main__":
    main()
