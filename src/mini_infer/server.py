"""OpenAI-compatible HTTP API, so existing clients (the openai Python package,
curl, chat UIs) can talk to mini-infer.

    GET  /v1/models
    POST /v1/completions          {"prompt": "...", "max_tokens": 64, "stream": false, ...}
    POST /v1/chat/completions     {"messages": [{"role": "user", "content": "..."}], ...}

With "stream": true the reply is server-sent events: one `data: {json}` line
per new piece of text, then `data: [DONE]`.
"""

import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from mini_infer.async_engine import AsyncLLMEngine
from mini_infer.sampling import SamplingParams


class CompletionRequest(BaseModel):
    model: str | None = None
    prompt: str
    max_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    stop: str | list[str] | None = None
    stream: bool = False


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    max_tokens: int = 256
    temperature: float = 0.6        # Qwen3's recommended defaults for non-thinking chat
    top_p: float = 0.95
    top_k: int = 20
    stop: str | list[str] | None = None
    stream: bool = False
    enable_thinking: bool = False   # Qwen3: let the model write <think>...</think> first


def create_app(engine: AsyncLLMEngine, model_name: str) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine.start()
        yield
        engine.shutdown()

    app = FastAPI(title="mini-infer", lifespan=lifespan)
    tokenizer = engine.engine.tokenizer

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "mini-infer"}]}

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        return await respond(req, req.prompt, chat=False)

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatRequest):
        prompt = tokenizer.apply_chat_template([m.model_dump() for m in req.messages], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=req.enable_thinking)
        return await respond(req, prompt, chat=True)

    async def respond(req: CompletionRequest | ChatRequest, prompt: str, chat: bool):
        params = SamplingParams(temperature=req.temperature, top_k=req.top_k, top_p=req.top_p,
                                max_tokens=req.max_tokens)
        stops = [req.stop] if isinstance(req.stop, str) else (req.stop or [])
        prompt_tokens = len(tokenizer.encode(prompt))
        pieces = _run(engine, prompt, params, stops)
        rid = f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if req.stream:
            async def events() -> AsyncIterator[str]:
                async for text, finish_reason, _ in pieces:
                    if chat:
                        choice = {"index": 0, "delta": {"content": text} if text else {}, "finish_reason": finish_reason}
                        body = {"id": rid, "object": "chat.completion.chunk", "created": created,
                                "model": model_name, "choices": [choice]}
                    else:
                        choice = {"index": 0, "text": text, "finish_reason": finish_reason}
                        body = {"id": rid, "object": "text_completion", "created": created,
                                "model": model_name, "choices": [choice]}
                    yield f"data: {json.dumps(body)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")

        text, finish_reason, num_tokens = "", None, 0
        try:
            async for piece, finish_reason, num_tokens in pieces:
                text += piece
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": num_tokens,
                 "total_tokens": prompt_tokens + num_tokens}
        if chat:
            choice = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish_reason}
            return {"id": rid, "object": "chat.completion", "created": created, "model": model_name,
                    "choices": [choice], "usage": usage}
        choice = {"index": 0, "text": text, "finish_reason": finish_reason}
        return {"id": rid, "object": "text_completion", "created": created, "model": model_name,
                "choices": [choice], "usage": usage}

    return app


async def _run(engine: AsyncLLMEngine, prompt: str, params: SamplingParams,
               stops: list[str]) -> AsyncIterator[tuple[str, str | None, int]]:
    """Yield (new text, finish_reason or None, tokens so far).

    Stop strings are checked on the text, not on tokens, because one stop
    string can span several tokens. Text that might be the start of a stop
    string is held back until it is clear it is not one.
    """
    sent, text, num_tokens = 0, "", 0
    hold = max((len(s) for s in stops), default=1) - 1
    async with aclosing(engine.generate(prompt, params)) as outputs:  # closing it aborts the request
        async for out in outputs:
            num_tokens += 1
            text += out.text
            hit = min((i for i in (text.find(s) for s in stops) if i >= 0), default=-1)
            if hit >= 0:
                yield text[sent:hit], "stop", num_tokens
                return  # aclosing() aborts the request in the engine, freeing its blocks
            if out.finished:
                yield text[sent:], out.finish_reason, num_tokens
                return
            safe = len(text) - hold if stops else len(text)
            if safe > sent:
                yield text[sent:safe], None, num_tokens
                sent = safe
