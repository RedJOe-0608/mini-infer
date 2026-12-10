"""Serving many clients at once: the engine runs in a background thread.

    HTTP request ──► generate() ──► command queue ──► engine thread
                                                     loop:
                                                       add new requests / aborts
                                                       engine.step()   (all running requests together)
    HTTP response ◄── per-request asyncio.Queue ◄────── StepOutput for each request

The web server is asyncio-based (one thread, many waiting clients). The
engine's step() blocks for milliseconds of GPU work, which would freeze every
client if it ran on that thread. So the engine gets its own thread, and only
that thread ever touches the engine. Others talk to it through a queue of
commands, and it sends results back with call_soon_threadsafe.

Requests that arrive while a step is running join the very next step:
continuous batching across clients.
"""

import asyncio
import itertools
import queue
import threading
from collections.abc import AsyncIterator

from mini_infer.engine import LLMEngine, StepOutput
from mini_infer.sampling import SamplingParams


class AsyncLLMEngine:
    def __init__(self, engine: LLMEngine):
        self.engine = engine
        self._commands: queue.Queue = queue.Queue()  # ("add", ...) / ("abort", id) for the engine thread
        self._streams: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        self._ids = itertools.count()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ---------------------------------------------------------------- lifecycle

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="engine", daemon=True)
            self._thread.start()

    def shutdown(self) -> None:
        self._stop.set()
        self._commands.put(("wake", None))
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    # ---------------------------------------------------------------- client side (event loop thread)

    async def generate(self, prompt: str | list[int], params: SamplingParams) -> AsyncIterator[StepOutput]:
        """Yield this request's StepOutputs as the engine produces them. If the
        caller stops early (client disconnected), the request is aborted and
        its KV blocks are freed."""
        request_id = f"req-{next(self._ids)}"
        stream: asyncio.Queue = asyncio.Queue()
        self._streams[request_id] = (asyncio.get_running_loop(), stream)
        self._commands.put(("add", (request_id, prompt, params)))
        finished = False
        try:
            while True:
                item = await stream.get()
                if isinstance(item, Exception):
                    raise item
                yield item
                if item.finished:
                    finished = True
                    return
        finally:
            self._streams.pop(request_id, None)
            if not finished:
                self._commands.put(("abort", request_id))

    # ---------------------------------------------------------------- engine thread

    def _loop(self) -> None:
        while not self._stop.is_set():
            # sleep until there is a command, unless there is work to do
            block = not self.engine.has_unfinished()
            try:
                self._handle(self._commands.get(block=block))
                while True:  # everything else that arrived meanwhile
                    self._handle(self._commands.get_nowait())
            except queue.Empty:
                pass
            if self._stop.is_set():
                break
            if self.engine.has_unfinished():
                for out in self.engine.step():
                    self._send(out.request_id, out)

    def _handle(self, command: tuple) -> None:
        kind, arg = command
        if kind == "add":
            request_id, prompt, params = arg
            try:
                self.engine.add_request(prompt, params, request_id=request_id)
            except ValueError as e:  # e.g. prompt longer than max_model_len
                self._send(request_id, e)
        elif kind == "abort":
            self.engine.abort(arg)

    def _send(self, request_id: str, item: StepOutput | Exception) -> None:
        entry = self._streams.get(request_id)
        if entry is not None:
            loop, stream = entry
            loop.call_soon_threadsafe(stream.put_nowait, item)
