import json
import time
import threading

from fastapi.testclient import TestClient

from mini_infer.async_engine import AsyncLLMEngine
from mini_infer.config import EngineConfig
from mini_infer.engine import LLMEngine
from mini_infer.server import create_app

from test_engine import tiny_model


class LetterTokenizer:
    """Stand-in tokenizer: token i <-> letter 'a' + i % 26."""

    def encode(self, text):
        return [ord(c) % 50 for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(ord("a") + i % 26) for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"


def make_client():
    config = EngineConfig(device="cpu", dtype="float32", block_size=4, num_gpu_blocks=64, max_num_seqs=4,
                          max_num_batched_tokens=64, max_model_len=64, enforce_eager=True)
    engine = LLMEngine(config, model=tiny_model(), tokenizer=LetterTokenizer())
    return TestClient(create_app(AsyncLLMEngine(engine), "tiny")), engine


def test_completion_streamed_equals_non_streamed():
    body = {"prompt": "hello world", "max_tokens": 10, "temperature": 0}
    client, _ = make_client()
    with client:
        full = client.post("/v1/completions", json=body).json()
        assert full["usage"] == {"prompt_tokens": 11, "completion_tokens": 10, "total_tokens": 21}
        assert full["choices"][0]["finish_reason"] == "length"

        with client.stream("POST", "/v1/completions", json={**body, "stream": True}) as r:
            lines = [ln for ln in r.iter_lines() if ln.startswith("data: ")]
        assert lines[-1] == "data: [DONE]"
        chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
        assert "".join(c["choices"][0]["text"] for c in chunks) == full["choices"][0]["text"]
        assert chunks[-1]["choices"][0]["finish_reason"] == "length"


def test_concurrent_chats_and_stop_string():
    """4 clients at once share engine steps; a stop string cuts the text and frees the request."""
    client, engine = make_client()
    with client:
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 12, "temperature": 0}
        expected = client.post("/v1/chat/completions", json=body).json()["choices"][0]["message"]["content"]

        results = [None] * 4

        def ask(i):
            results[i] = client.post("/v1/chat/completions", json=body).json()

        threads = [threading.Thread(target=ask, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert all(r["choices"][0]["message"]["content"] == expected for r in results)

        stop = expected[4:6]
        cut = client.post("/v1/chat/completions", json={**body, "stop": stop}).json()["choices"][0]
        assert cut["message"]["content"] == expected[: expected.index(stop)]
        assert cut["finish_reason"] == "stop"

        # the cut request was aborted in the engine: no request left, every block free again
        deadline = time.time() + 5
        while engine.has_unfinished() and time.time() < deadline:
            time.sleep(0.01)
        assert not engine.has_unfinished()
        assert len(engine.kv.free_blocks) == 63

