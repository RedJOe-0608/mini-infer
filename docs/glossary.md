# Glossary

Every variable in mini-infer: what it means and why it exists. New entries are
added as new code appears.

**Running example used throughout:** `block_size = 4`, a cache of 6 blocks, and
one user prompt `"The cat sat on the"` (5 tokens).

---

## 0. Basic words

- **Token**: a piece of text the model works with, roughly a word. The model
  never sees text, only numbers.
- **Token ID**: the number for a token. In the example:
  `"The"=101, "cat"=102, "sat"=103, "on"=104, "the"=105`.
- **Step**: one run of the model. Each step processes some tokens and predicts
  **one new token** per request.
- **Prefill**: processing the prompt (many tokens in one step).
- **Decode**: generating one token per step after the prompt is done.
- **KV cache**: stored K and V vectors of tokens already processed, so they are
  not recomputed. One cache per layer, cut into numbered blocks.
- **Block**: a numbered piece of cache storage that holds the K/V of
  `block_size` tokens. Block `b` means position `b` in every layer's cache.

---

## 1. `request.py`: one user's job

| Variable | Meaning | Example | Why it exists |
|---|---|---|---|
| `prompt_ids` | token IDs of the input, passed in when the request is created | `[101, 102, 103, 104, 105]` | what the user sent, as numbers |
| `request_id` | a name for this job | `"req-1"` | to tell requests apart; many run at once |
| `token_ids` | prompt **plus** every generated token so far | starts `[101..105]`; after 2 steps `[101..105, 201, 202]` | the model's next input always comes from here |
| `prompt_len` | how many of `token_ids` are prompt | `5` (never changes) | to separate input from output |
| `num_tokens` | `len(token_ids)` | `5`, then `6`, `7`, ... | shorthand, used constantly |
| `output_ids` | just the generated part: `token_ids[prompt_len:]` | `[]`, then `[201]`, `[201, 202]` | what is sent back to the user |
| `num_computed_tokens` | how many tokens the model has already processed (their K/V is in the cache). "The bookmark." | `0` → `5` → `6` | tells us what is left to do |
| `block_ids` | which cache blocks hold this request's K/V, in order | `[]` → `[1, 2]` | to find its K/V in the shared cache |

The one formula that matters:

```
to do = num_tokens - num_computed_tokens
```

- Just arrived: `5 - 0 = 5` (the whole prompt)
- After prefill and one sampled token: `6 - 5 = 1` (decode)

Where a token lives: token `i` is in block `block_ids[i // block_size]`,
slot `i % block_size`.

---

## 2. `kv_cache.py`: who owns which block

| Variable | Meaning | Example | Why it exists |
|---|---|---|---|
| `num_blocks` | how many blocks the whole cache has | `6` (blocks 0-5) | size of the pool; later computed from free GPU memory |
| `block_size` | how many tokens fit in one block | `4` | to turn token counts into block counts |
| `free_blocks` | block numbers nobody is using | starts `[1, 2, 3, 4, 5]` | to know what can be handed out; block 0 is reserved as the null block |

### `allocate(req, num_new_tokens)`

"This request is about to process `num_new_tokens` more tokens. Make sure it
has blocks for them."

| Variable | Meaning | Example (prefill) |
|---|---|---|
| `req` | the request asking | req-1 |
| `num_new_tokens` | tokens it will process **this step** (input, not output) | `5` |
| `total` | tokens in the cache after this step: `num_computed_tokens + num_new_tokens` | `0 + 5 = 5` |
| `blocks_needed` | blocks to hold `total` tokens, rounded up | `ceil(5 / 4) = 2` |
| `need` | **new** blocks to take: `blocks_needed - len(block_ids)` | `2 - 0 = 2` |

Result: `block_ids = [1, 2]`, `free_blocks = [3, 4, 5]`, returns `True`.
If there are not enough free blocks it returns `False` and changes nothing.

### `free(req)`

The request is done: put its `block_ids` back into `free_blocks` and empty
its list.

---

## 3. `scheduler.py`: who runs each step

| Variable | Meaning | Example | Why it exists |
|---|---|---|---|
| `kv` | the `KVCacheManager` | | the scheduler asks it for blocks |
| `max_num_seqs` | max requests running at once ("seats") | `8` | caps how many requests share the GPU |
| `max_num_batched_tokens` | max **total** tokens processed in one step | `16` | caps how much work one step does |
| `waiting` | requests that arrived but have not started (own no blocks) | `[req-1]` | the line at the door |
| `running` | requests that have started (own blocks) | `[]` → `[req-1]` | everyone currently being served |

### The two limits

They limit **different things**, and a request gets into the batch only if
**both** have room:

| Limit | Caps | Stops this problem |
|---|---|---|
| `max_num_batched_tokens` | how much **work** one step does | one big prompt freezing everyone's replies |
| `max_num_seqs` | **who** is being served at once | admitting more requests than memory can finish |

**`max_num_batched_tokens`: keeps each step short.** The more tokens in a
step, the longer it takes, and a decoding user gets exactly one new word per
step. If a user pastes an 8,000-token document while 3 others are chatting:

```
no limit:
  step 1: 3 tokens          -> fast  -> users get a word
  step 2: 3 + 8,000 tokens  -> SLOW  -> users wait a long time for one word
  step 3: 3 tokens          -> fast

limit 2,000 (document is split across steps):
  step 2: 3 + 1,997 tokens  -> medium
  step 3: 3 + 1,997 tokens  -> medium
  step 4: 3 + 1,997 tokens  -> medium
  ...
```

With the limit, nobody's reply freezes mid-sentence; it just slows a little
for a while. (Splitting a prompt like this is called chunked prefill.)

**`max_num_seqs`: limits how many are served at once.** Every running request
holds blocks, and the cache is limited (about 1,170 blocks on a 4 GB GPU with
Qwen3-0.6B). With no limit, hundreds of requests could be admitted, the cache
fills up, and they all get stuck waiting for blocks the others hold. Serving
fewer at a time and finishing them works better. (A second reason shows up
later, in the model runner.)

Each one can be the limit that stops admission. With `max_num_seqs = 4` and
`max_num_batched_tokens = 16`:

```
seats run out first:
  running: A, B, C, D (decoding, 1 token each) -> 4 tokens used, 12 left
  waiting: E (3-token prompt) -> fits the budget, but no seat -> waits

budget runs out first:
  running: A, B (decoding)   -> 2 tokens used, 14 left, 2 seats free
  waiting: E (20-token prompt) -> a seat is free, but 20 > 14 -> waits
```

### `ScheduledRequest(req, num_new_tokens)`

One line of a step's plan: "run `req` for `num_new_tokens` tokens." A list of
these is the **batch**.

| Variable | Meaning | Example |
|---|---|---|
| `produces_token` | does this step reach the end of `token_ids`? Only then is the model's prediction a real next token: `num_computed_tokens + num_new_tokens == num_tokens` | prompt chunk 0-14 of 30: `False`; last chunk: `True`; decode: always `True` |

Why a mid-prompt prediction is thrown away: (1) it may not match the user's
real next prompt token, and (2) that token already exists in `token_ids`, so
appending would stick a made-up token on the **end** of the prompt.

**Ordering rule:** read `produces_token` **before** moving the bookmark. Once
`num_computed_tokens` is increased, the formula counts those tokens twice.

### Inside `schedule()`

| Variable | Meaning | Example |
|---|---|---|
| `budget` | tokens still allowed this step; starts at `max_num_batched_tokens`, shrinks as requests are added | `16` → `11` |
| `batch` | the plan being built | `[ScheduledRequest(req-1, 5)]` |
| `n` | tokens this request runs this step: its "to do", capped by the budget: `min(num_tokens - num_computed_tokens, budget)`; passed to `allocate` as `num_new_tokens` | `5` |

### Chunked prefill

If a prompt does not fit in what is left of the budget, run as much as fits
and the rest next step. The bookmark remembers how far we got, and the earlier
tokens' K/V is already in the cache, so nothing is lost between chunks.

```
budget 16, A decoding, B arrives with a 30-token prompt:
step 1:  A: 1   B: 15   (budget used up)   B's bookmark  0 -> 15
step 2:  A: 1   B: 15                      B's bookmark 15 -> 30  (prompt done)
step 3:  A: 1   B: 1    (B now decoding)
```

A gets a token every step and never freezes.

- `if budget == 0: break` in phase 1: nobody else can run this step.
- `budget > 0` in phase 2's `while`: otherwise `n = min(to_do, 0) = 0` and a
  request would be admitted to run zero tokens, taking a seat for nothing.

### Two checks before a request runs

```python
n = min(to_do, budget)          # budget check (built into n since chunked prefill)
if not self.kv.allocate(req, n):  # blocks check
    continue
```

(Before chunked prefill this was `if n > budget or not self.kv.allocate(req, n)`.
Now `n` can never exceed the budget, so the budget check lives in the `min`.)

A request runs only if it passes **both**:

| Check | Question | Protects against | Lasts |
|---|---|---|---|
| `n > budget` | Is there **time** in this step for these tokens? | slow steps freezing everyone | resets every step |
| `allocate(req, n)` | Is there **space** to store these tokens? | running out of memory | blocks held until the request is freed |

**Why `allocate` alone is not enough:** having memory does not make a step
short. On a 4 GB GPU (~1,170 blocks, ~18,700 tokens) with 3 users decoding,
someone pastes an 8,000-token document:

```
only allocate:   allocate(doc, 8000) -> needs 500 blocks, 1,100 free -> True
                 -> all 8,000 tokens in one step -> SLOW -> replies freeze
with budget:     n = 8000 > budget (2,000) -> not this step
                 (with chunked prefill: run 2,000 now, the rest later)
```

The budget check is how `max_num_batched_tokens` is **enforced**: the variable
is just a number, this `if` is what applies it.

- Skipped for **budget** = "not this step"; next step the budget is full again.
- Skipped for **blocks** = memory is genuinely full until some request
  finishes. ("Just skip" can then repeat forever; preemption fixes that.)
- Order matters: `or` stops early, so if the budget check fails, `allocate` is
  never called and no blocks are taken for a request that will not run.
- For decoding requests `n = 1`, so the budget check rarely triggers in
  phase 1. It matters most for new prompts (phase 2) and chunked prefill.
- The third limit, `max_num_seqs`, is not checked for running requests: they
  already have a seat. It is checked when admitting from `waiting`.

### Preemption

**Problem (deadlock):** running requests keep growing. If the cache fills up
and every running request needs a new block, nobody can grow, nobody finishes,
nobody frees blocks: stuck forever.

```
block_size 4, free_blocks = []
A: 9 tokens, 8 computed, blocks [1,2]  -> needs a 3rd block
B: 9 tokens, 8 computed, blocks [3,4]  -> needs a 3rd block
C: 9 tokens, 8 computed, blocks [5,6]  -> needs a 3rd block
```

**Fix:** kick out the newest running request (the **victim**) to make room.
It loses its K/V but keeps its `token_ids`; when it comes back it recomputes
them (a prefill again) and continues exactly where it left off.

```
A: allocate fails -> preempt C (frees [5,6]) -> A gets block 5
B: gets block 6
C: waits at the front of `waiting`, bookmark 0, to do = 9
```

Why the **newest** (`running[-1]`): the oldest have waited longest and are
often closest to finishing; nobody is kicked out for someone who arrived
later; the newest has the least work to redo.

| Name | Meaning |
|---|---|
| `victim` | the request being kicked out; always `running[-1]` |
| `_preempt(victim)` | remove from `running`, `free` its blocks, reset `num_computed_tokens = 0`, put at the **front** of `waiting` (`appendleft`), set `preempted = True` |
| `_allocate_or_preempt(req, n)` | keep preempting the newest until `allocate(req, n)` succeeds (`True`); if the victim is `req` itself, there is nobody left to kick out (`False`) |
| `preempted` | was anyone kicked out this step? Reset to `False` at the start of every `schedule()`. If `True`, phase 2 is skipped |

- In phase 1, `_allocate_or_preempt` returning `False` means `req` kicked
  itself out; it was the newest left, so phase 1 stops (`break`).
- Changing `running` during the `for` loop is safe here: we only remove from
  the end (ahead of the loop), or remove the current request and `break`.

**Why skip phase 2 after a preemption (thrashing):** memory is clearly full.
Otherwise the victim could be let back in the same step with a small chunk,
kicked out again next step, and so on, its work thrown away each time.

```
block_size 4, budget 5, A owns 4 blocks (needs a 5th), C owns 2, free = 0
phase 1: preempt C (frees 2) -> A takes 1 -> 1 free, budget 4 left
phase 2 without the rule: C n = min(to do, 4) = 4 -> 1 block -> back in
next step: no free blocks, C is newest -> kicked out again ...
```

The victim does not wait forever: every request has a length limit, so
running requests always finish eventually and free their blocks.

### `finish(req)`

Cleanup when a request is done. Deciding *that* it is done (end token or
length limit) is the engine's job; the scheduler just cleans up:

- removes it from `running` (frees the seat), or from `waiting` if it never
  started (e.g. the user left while in line)
- calls `kv.free(req)` (gives its blocks back)

### Life of a request

```
add()          -> waiting
schedule()     -> waiting -> running   (gets a seat and blocks)
schedule()...  -> stays in running, one step at a time
finish()       -> gone                 (seat and blocks given back)
```

This is **continuous batching**: as soon as `finish` frees a seat and blocks,
the very next `schedule()` can admit someone from `waiting`. Nobody waits for
a whole batch to end.

---

## 4. The whole example, start to finish

```
add(req-1)              waiting=[req-1]  running=[]

STEP 1 (prefill)
  schedule():  n = 5 - 0 = 5      allocate(req-1, 5) -> block_ids=[1,2]
               budget 16 -> 11    batch = [(req-1, 5)]
  model:       processes 5 tokens, writes their K/V into blocks 1, 2
               predicts token 201 -> token_ids = [101..105, 201]
  engine:      num_computed_tokens = 5

STEP 2 (decode)
  schedule():  n = 6 - 5 = 1      allocate(req-1, 1) -> total 6, needs 2 blocks,
                                  has 2 -> nothing new
               batch = [(req-1, 1)]
  model:       processes token 201, predicts 202
  engine:      num_computed_tokens = 6

...until it stops -> free(req-1) -> free_blocks gets 1, 2 back
```
