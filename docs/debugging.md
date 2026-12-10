# Debugging log

Problems found while building concepts 9-14: the symptom, how the cause was
found, the fix, and the lesson. Numbers are from the RTX 3050 laptop GPU
(4 GB) with Qwen3-0.6B in bf16.

---

## 1. A broken character in the output

**Symptom.** `mini-infer generate "Write a haiku about GPUs."` printed
`GPU � power, ...`. A `�` usually means bytes were decoded wrongly, so it
looked like a detokenizer bug.

**How it was found.** Ran Hugging Face's own `model.generate` on the same
prompt with greedy decoding. Its output had the same `�`: the model itself
picks token 1959, which on its own is not a complete character.

**Fix.** None needed. The engine was right.

**Lesson.** Before debugging your code, run a trusted reference on the same
input. If the reference shows the same thing, the problem is not yours.

---

## 2. Our text differs from Hugging Face's after a few tokens

**Symptom.** Same prompt, both greedy, both bf16: the first tokens agreed,
then the texts went different ways ("power, in code, it shines" vs "Power
of the cloud").

**How it was found.** Greedy decoding has no randomness, so a difference
means either a bug or rounding. bf16 keeps only about 3 significant digits;
when the top two tokens score almost the same, a tiny rounding difference
can flip which one wins, and from then on the texts diverge. To separate the
two, both were rerun in **float32**: 3 prompts, 40 tokens each, run together
in one batch, identical token for token.

**Fix.** None needed. `tests/test_loader.py` keeps both checks: exact logits
in float32 (within 0.001), same predicted tokens in bf16.

**Lesson.** Compare in float32 to test correctness; in bf16, compare
predictions, not exact numbers.

---

## 3. 6.5 tokens/s for one request

**Symptom.** Decoding one request ran at 6.5 tokens/s, about 150 ms per
step, for a 0.6B model that should be far faster.

**How it was found.** `torch.profiler` over 5 decode steps:

```
Self CPU time total:  971 ms   (~194 ms per step)
Self CUDA time total:  58 ms   (~12 ms per step)
top entry: cudaLaunchKernel   425 ms, ~40 us per call
```

The GPU worked 12 ms per step; the rest of the time it waited while Python
launched ~2,000 small kernels (28 layers x norms, projections, RoPE,
attention, MLP), each launch costing ~40 us on Windows. The step was
**CPU-bound**, not GPU-bound.

**Fix.** CUDA graphs: record the decode forward pass once, replay it with one
launch (`model_runner.py`). Batch 1 went from 6.5 to ~60 tokens/s.

**Lesson.** First question for any slow step: is the GPU busy or waiting?
Compare CPU time with CUDA time in the profiler.

---

## 4. CUDA graphs helped batch 1 a lot, batch 16 barely

**Symptom.** With graphs: batch 1 at 56 tokens/s, but batch 16 only 118
(eager was 96).

**How it was found.** Counting bytes. Each graph was recorded with block
tables `max_model_len / block_size` = 128 blocks wide, so **every** request
read 2,048 tokens of K/V in every layer, even though it held only ~140:

```
16 requests x 2,048 tokens x 8 heads x 128 x 2 bytes = 64 MB of K per layer
x 2 (K and V) x 28 layers                            = ~3.6 GB read per step
```

**Fix.** Record graphs for several table widths (4, 16, 64, 128 blocks) and
replay the narrowest one that fits. Batch 16: 118 -> 135 tokens/s. Better,
but clearly not the main cost, which led to the next problem.

**Lesson.** Estimate how many bytes a step moves; memory traffic is often the
real cost of decode.

---

## 5. Batch 16 still slow: 105 ms per step

**Symptom.** Batch 16 at ~135 tokens/s, i.e. ~105 ms per step, while batch 1
took ~15 ms.

**How it was found.** Profiler again, this time sorted by **CUDA time**:

```
aten::sort        314 ms of 662 ms (47%)   over 5 steps
  radix sort kernels: 147 ms + 96 ms
```

The sampler sorted all 151,936 vocabulary scores for each of the 16
requests every step, ~65 ms per step, more than the whole model forward.
It sorted even for greedy requests, which need only the best token.

**Fix.** In `sampling.py`: an all-greedy batch just takes `argmax`; when
every request has a `top_k`, only the best `max(top_k)` scores are sorted
with `topk`. Batch 16: 135 -> 468 tokens/s.

**Lesson.** Measure, don't guess: the model was assumed to be the cost, and
it was the sampler. Profile by GPU time to find GPU hot spots.

---

## 6. Does the engine test really test the hard cases?

**Symptom.** None: `test_engine_matches_naive_greedy_under_pressure` passed.
But a test built to cause preemption and prefix caching passes just as well
if neither ever happens.

**How it was found.** Wrapped the scheduler and KV manager functions to count
events during the test: 3 preemptions, 7 mid-prompt chunks, 12 prompt tokens
reused from the prefix cache. Same for the CUDA graph test: it replays the
size-8 graph at widths 4 and 16, with padding.

**Fix.** None needed. The test comments state what each test exercises.

**Lesson.** A passing test proves only what it actually runs. Check that it
reaches the case it is named after.

---

## 7. Smaller things

- **Tests silently skipped.** The Hugging Face comparison tests were skipped
  even with the model downloaded: `snapshot_download(local_files_only=True)`
  fails when any file of the repo (README, LICENSE) is missing locally.
  Fixed by looking up only `config.json` with `try_to_load_from_cache`.
  Lesson: read the "skipped" count, not only "passed".
- **Softmax in bf16.** `attend` ran softmax in bf16. Softmax adds many small
  numbers, where bf16 loses precision. It now runs in float32 and converts
  back.
- **Aliased block table.** `build_attention_metadata` stored
  `s.req.block_ids` itself, the same list the scheduler later appends to.
  It now stores a copy, so the metadata of a step cannot change afterwards.
- **Stop strings and freed blocks.** When the server cuts a reply at a stop
  string, the request must also be aborted in the engine, or its KV blocks
  stay taken. The server test waits for the engine to be empty and checks
  every block is free again.
