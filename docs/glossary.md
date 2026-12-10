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

(Since prefix caching: for each block, `ref_count -= 1`, and only a block
whose count reaches 0 goes back, appended to the **end** of `free_blocks`.
Example: `free_blocks = [3, 4, 5]`, A owns `[1, 2]`, B shares block 1
(`ref_count[1] = 2`). `free(A)` -> `ref_count[1] = 1`, `[0]` for block 2,
`free_blocks = [3, 4, 5, 2]`. `free(B)` -> `free_blocks = [3, 4, 5, 2, 1]`.)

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

## 3b. Prefix caching (concept 6)

**Idea:** if a new request starts with exactly the same tokens as something
already in the cache, reuse those blocks instead of recomputing them. The
request starts with its bookmark already moved forward.

```
block_size 4
turn 1: prompt [11..18] (8 tokens) -> blocks [1, 2], replies, finishes
turn 2: prompt = turn 1 conversation + new message (14 tokens)
        tokens 0-7 match blocks 1, 2 exactly -> reuse them
        block_ids = [1, 2], num_computed_tokens = 8, to do = 14 - 8 = 6
        (instead of 14)
```

Four problems, four pieces (variables are added below as the code appears):

| Piece | Problem it solves |
|---|---|
| **full blocks only** | a half-filled block can still change, so only full blocks are shared |
| **block hash** | finding "is a block with these tokens already cached?" in one dictionary lookup. Key = previous block's hash + this block's tokens, because the same tokens after a different beginning have different K/V |
| **ref count** | how many running requests use a block. A shared block is only free when the count reaches 0, so it is never overwritten while someone still reads it |
| **LRU eviction** | a freed block (ref count 0) still holds valid K/V, so it stays findable. When a fresh block is needed, overwrite the one unused for the longest time ("least recently used") and forget its hash |

| Variable | Meaning | Example | Why it exists |
|---|---|---|---|
| `ref_count` | list, one number per block: how many requests currently have this block in their `block_ids` | `[0, 2, 1, 0, 0, 0]` = block 1 used by 2 requests, block 2 by 1 | a block goes back to `free_blocks` only when its count reaches 0, so a shared block is never overwritten while someone still reads it |

### `compute_block_hash(prev_hash, token_ids)`

The key of one **full** block, used to look it up in a dictionary.
`hash((prev_hash, tuple(token_ids)))`.

| Variable | Meaning | Example |
|---|---|---|
| `prev_hash` | key of the block before this one; `None` for a request's first block | `None`, then `key_1` |
| `token_ids` | the `block_size` tokens in this block | `[11, 12, 13, 14]` |

Why chained: the same tokens after a different beginning have different K/V.

```
P: [11 12 13 14 | 15 16 17 18]   key_P1 = hash((None,   (11,12,13,14)))
                                  key_P2 = hash((key_P1, (15,16,17,18)))
Q: [21 22 23 24 | 11 12 13 14]   key_Q2 = hash((key_Q1, (11,12,13,14))) != key_P1
```

One key therefore stands for the **whole prefix** up to and including that
block. `tuple(...)` because `hash()` refuses lists (they can change).
Collision (two different prefixes, same number) is possible in theory but
very unlikely with 64-bit hashes; accepted for now.

### Where keys are stored

A block gets a key only when it is **full and its K/V is written**:
`num_computed_tokens // block_size` full blocks (bookmark, not `num_tokens`:
the newest sampled token has no K/V yet). So keys are given right after the
engine moves the bookmark.

| Variable | Meaning | Example (5 tokens computed, `block_ids = [2, 4]`) | Why it exists |
|---|---|---|---|
| `req.block_hashes` | keys of the request's full blocks, in order | `[k0]` | which blocks already have keys; the last one is the next block's `prev_hash` |
| `hash_to_block` | dictionary: key -> block number | `{k0: 2}` | the "is this prefix already cached?" lookup |
| `block_hash` | list, one entry per block: its key or `None` | `block_hash[2] = k0`, `block_hash[4] = None` | reverse direction: when a block is overwritten, find and delete its dictionary entry |

### `cache_full_blocks(req)`

Called by the engine **right after moving the bookmark**. Gives a key to every
block that became full since the last call, and records it in
`hash_to_block` / `block_hash` so other requests can find it.

| Variable | Meaning | Example (bookmark 11 -> 12, `block_size` 4) |
|---|---|---|
| `num_full` | full, computed blocks now: `num_computed_tokens // block_size` | `12 // 4 = 3` |
| `len(req.block_hashes)` | blocks that already have a key = number of the first block without one | `2` |
| `i` | which of the request's blocks is being keyed: `range(len(req.block_hashes), num_full)` | `range(2, 3)` -> `2` |
| `start` | first token position of block `i`: `i * block_size` | `8` |
| `tokens` | the tokens of block `i`: `token_ids[start : start + block_size]` | positions 8-11 |
| `block` | the actual block number: `req.block_ids[i]` | `block_ids = [3, 7, 5]`, `i = 1` -> `7` |

Starting at `len(req.block_hashes)` means each call continues where the last
one stopped; no block is keyed twice.

```
bookmark  6: range(0, 1) -> block 0
bookmark 10: range(1, 2) -> block 1
bookmark 11: range(2, 2) -> nothing (block 2 not full)
bookmark 12: range(2, 3) -> block 2
```

**Same key twice.** A and B arrive in the same step with the same prompt
`[11 12 13 14]` (nothing cached yet), get blocks 3 and 9. Both get key 500:

```
hash_to_block = {500: 9}      (B's call replaced 3: one value per key)
block_hash[3] = 500, block_hash[9] = 500
```

Not wrong: blocks 3 and 9 hold identical K/V. But when a block is overwritten
(step 4), only delete `hash_to_block[key]` if it points at **that** block,
otherwise overwriting block 3 would delete block 9's entry (and later
overwriting block 9 would crash with `KeyError`).

### `use_cached_prefix(req)`

Called once when a new request is admitted, **before** its first `allocate`.
Reuses cached blocks for the start of its prompt and moves its bookmark.

```
cache: hash_to_block = {500: 3, 700: 7}
turn 2: [11 12 13 14 | 15 16 17 18 | 31 32 33 41 | 42 43]   14 tokens
block 0 -> key 500 -> block 3   found
block 1 -> key 700 -> block 7   found
block 2 -> key 900 -> missing   stop
result: block_ids = [3, 7], block_hashes = [500, 700], num_computed_tokens = 8
```

| Variable | Meaning | Example |
|---|---|---|
| `max_blocks` | blocks lookup may check: `(num_tokens - 1) // block_size` | 14 tokens -> `13 // 4 = 3` |
| `prev_hash` | key of the previous found block (`None` at first) | `None`, `500`, `700` |
| `block` | `hash_to_block.get(key)`: block number, or `None` if not cached | `3`, `7`, `None` |

Three rules:

1. **Stop at the first miss.** The bookmark is one number ("tokens 0 up to
   here are done"), so it cannot skip a gap. Blocks 0, 1, 3 found, 2 missing,
   17 tokens -> bookmark 8, to do 9.
2. **Leave the last prompt token.** The model only predicts when it runs; if
   to do were 0, there would be no reply. 8-token prompt fully cached ->
   `(8 - 1) // 4 = 1` block, bookmark 4, to do 4. Only matters when the prompt
   length is a multiple of `block_size`.
3. **Count it, and take it out of `free_blocks` if needed.** `ref_count += 1`;
   if it was 0 the block is in `free_blocks` and must be removed, or
   `allocate` could hand it to someone else who overwrites it.

The bookmark is `len(block_ids) * block_size` (tokens, not blocks): every
reused block is full.

### Eviction (in `allocate`)

A freed block keeps its K/V and its key, so it can still be found. But when
`allocate` pops it from `free_blocks` for a **new** request, that request
writes different tokens into it, and the key would now point at wrong data.
So, right after popping, `allocate` **evicts** the block: it forgets the old key.

| Variable | Meaning | Example |
|---|---|---|
| `old_key` | `block_hash[block]`: the key the block held, or `None` | `500` |

```
before: block_hash[3] = 500, hash_to_block = {500: 3}
allocate pops 3 -> old_key = 500 -> delete hash_to_block[500], block_hash[3] = None
```

Only delete `hash_to_block[old_key]` if it still equals this block (the
"same key twice" case above: it may point at a copy that is still valid).

**Which block gets evicted?** Freed blocks go to the **back** of
`free_blocks`, `allocate` takes from the **front**. So the block freed
longest ago is overwritten first: this is already **LRU** (least recently
used). Recently freed prefixes survive longest, which is what we want.

### Where the scheduler uses it

| Where | What | Why |
|---|---|---|
| admission, before `n = ...` | `use_cached_prefix(req)` if `req.block_ids` is empty | `n` = `num_tokens - num_computed_tokens`, so the bookmark must move first. 14 tokens, 8 cached -> `n = 6` |
| admission, `allocate` fails | `kv.free(req)`, bookmark 0, `block_hashes = []` | a waiting request must not hold blocks; the keys stay, so the next `schedule()` finds them again |
| `_preempt` | also `block_hashes = []` | `block_hashes[i]` is the key of `block_ids[i]`; when `block_ids` is emptied, its keys must go too |
| engine, after the bookmark moves | `cache_full_blocks(req)` | not written yet: comes with the engine (concept 12) |

---

## 3c. `attention.py`: packing a batch for the GPU (concept 7)

The scheduler returns a **list of requests**. The model needs **one flat
batch of tokens**, plus enough information to keep the requests apart.
`build_attention_metadata(batch, block_size)` builds that.

Example used below (`block_size = 4`):

```
A: token_ids = [11, 12, 13]                  num_computed_tokens = 0  num_new_tokens = 3  block_ids = [7]
B: token_ids = [21, 22, 23, 24, 25, 26]      num_computed_tokens = 5  num_new_tokens = 1  block_ids = [2, 9]
```

### `AttentionMetadata`

| Variable | Meaning | Example | Why it exists |
|---|---|---|---|
| `input_ids` | the tokens to run this step, all requests one after another | `[11, 12, 13, 26]` | the model takes one tensor, not a list of requests |
| `positions` | each token's position **inside its own request** | `[0, 1, 2, 5]` | RoPE (concept 9) needs the real position, not the index in `input_ids` |
| `cu_seqlens_q` | where each request starts in `input_ids`; request `i` is `input_ids[cu_seqlens_q[i] : cu_seqlens_q[i+1]]`. `cu` = cumulative, `q` = query (the new tokens) | `[0, 3, 4]` | so A's tokens never attend to B's |
| `slot_mapping` | for each token, the row of the cache where its K/V is written: `block * block_size + offset` | `[28, 29, 30, 37]` | the GPU code wants one number per token, not (block, offset) |
| `seq_lens` | **per request**: how many tokens to read from the cache, old + new: `num_computed_tokens + num_new_tokens` (= `end`) | `[3, 6]` | attention must see every earlier token, most of them computed in earlier steps |
| `block_tables` | **per request**: its `block_ids` | `[[7], [2, 9]]` | to find where those tokens' K/V is stored |

`input_ids`, `positions`, `slot_mapping` have one entry **per token**;
`seq_lens`, `block_tables` have one entry **per request** (`cu_seqlens_q` has
one more than the number of requests).

**Write, then read** (concept 8). In every layer: compute K/V for the new
tokens -> write them to `slot_mapping` -> read `seq_lens[i]` tokens of request
`i` through `block_tables[i]`. Because the write comes first, `seq_lens`
includes the new tokens. Each token reads only up to its own position
(**causal**): A's position 1 reads slots 28, 29, not 30.

### Inside `build_attention_metadata`

| Variable | Meaning | Example (B) |
|---|---|---|
| `s` | one `ScheduledRequest` from the batch ("scheduled") | B's entry |
| `start` | first position to run: `s.req.num_computed_tokens` | `5` |
| `end` | one past the last position: `start + s.num_new_tokens` | `6` |
| `pos` | one position in `range(start, end)` | `5` |
| `block` | the block holding `pos`: `block_ids[pos // block_size]` | `block_ids[1]` = `9` |
| `offset` | the row inside that block: `pos % block_size` | `1` |

Slot of B's token: `9 * 4 + 1 = 37`.

- `extend` (not `append`) for `input_ids` and `positions`: we add several
  numbers and want the list to stay flat. `append` would put a list inside
  the list.
- `cu_seqlens_q` starts as `[0]`, and each request adds its count to the
  last number: `[0]` -> `[0, 3]` -> `[0, 3, 4]`.
- `block_ids` is always long enough, because the scheduler already called
  `allocate` for these tokens.

### `write_kv`: putting new K/V into the cache (concept 8)

| Variable | Meaning | Example |
|---|---|---|
| `k_cache`, `v_cache` | one pair per layer, shape `[num_blocks, block_size, num_kv_heads, head_dim]`; holds K (or V) of every token ever computed | `[3, 2, 1, 2]` |
| `num_kv_heads` | how many K/V heads; each token has one K vector per head | Qwen3-0.6B: `8`; tests: `1` |
| `head_dim` | how many numbers in each of those vectors | Qwen3-0.6B: `128`; tests: `2` |
| `k`, `v` | K (or V) of this step's new tokens, packed like `input_ids`: shape `[num_tokens, num_kv_heads, head_dim]` | `[[[1,1]], [[2,2]], [[3,3]]]` |
| `slot_mapping` (tensor) | same numbers as in the metadata, as a `torch.tensor` | `tensor([4, 5, 0])` |

**Slot vs row.** A **slot** is a fixed place in the whole cache:
`block * block_size + offset` (slot 37 is always block 9, offset 1). A
**row** is an index in whatever tensor you are holding. In `write_kv`'s
flat view of the whole cache, row = slot. In `get_kv`, after picking B's
blocks `[2, 9]`, rows restart at 0: row 5 is slot 37, and row = B's position.

**Shapes rule:** each index removes the first remaining dimension.
`k_cache[2]` -> one block `[2, 1, 2]`; `k_cache[2, 1]` -> one slot `[1, 2]`;
`k_cache[5]` -> `IndexError` (there are only 3 blocks).

**Why `view(-1, num_kv_heads, head_dim)`:** it shows the same memory as
`[num_blocks * block_size, num_kv_heads, head_dim]` = `[6, 1, 2]`, one row
per slot. Then one number from `slot_mapping` picks one slot: `flat[5]` is
the same slot as `k_cache[2, 1]`. Nothing is copied.

**`flat[slot_mapping] = k`** is the loop
`for i in range(len(slot_mapping)): flat[slot_mapping[i]] = k[i]`, done in
one GPU operation. With `slot_mapping = [4, 5, 0]`: row 4 = `k[0]`,
row 5 = `k[1]`, row 0 = `k[2]`.

### `get_kv`: reading one request's K/V out of the cache (concept 8)

| Variable | Meaning | Example (B) |
|---|---|---|
| `block_table` | **one request's** entry of `block_tables`: its `block_ids`, in position order | `block_tables[1]` = `[2, 9]` |
| `seq_len` | **one request's** entry of `seq_lens`: how many of its tokens are in the cache (old + new) | `seq_lens[1]` = `6` |

Shapes for B (`k_cache` = `[10, 4, h, d]`):

1. `k_cache[block_table]` -> `[2, 4, h, d]`: block 2, then block 9
2. `.view(-1, h, d)` -> `[8, h, d]`: row = position (0..7)
3. `[:seq_len]` -> `[6, h, d]`: drops rows 6, 7 (slots 38, 39, not filled yet)

### `attend`: attention for one request (concept 8)

Example: request C, positions 2-5 run this step, 0-1 were computed before.
Qwen3-0.6B sizes: 16 Q heads, 8 K/V heads, `head_dim` 128.

| Variable | Meaning | Example (C) |
|---|---|---|
| `q` | queries of this request's **new** tokens only | `[n, 16, 128]` = `[4, 16, 128]`; `q[0]` is position 2 |
| `k`, `v` | keys / values of **all** its tokens (from `get_kv`) | `[L, 8, 128]` = `[6, 8, 128]`; `k[0]` is position 0 |
| `n` | number of new tokens: `q.shape[0]` | `4` |
| `L` | number of all tokens: `k.shape[0]` (= `seq_len`) | `6` |
| `q_pos` | real position of each `q[i]`: `L - n .. L - 1` | `[2, 3, 4, 5]` |
| `k_pos` | real position of each `k[j]`: `0 .. L - 1` | `[0, 1, 2, 3, 4, 5]` |
| `mask` | `mask[i][j]`: may `q[i]` look at `k[j]`? (`q_pos[i] >= k_pos[j]`) | `[4, 6]`, first entry `[T, T, T, F, F, F]` |
| `group` | Q heads per K/V head (grouped-query attention) | `16 // 8 = 2` |
| `scores` | each new token vs each cached token, per head | `[16, 4, 6]` |
| `out` | attention result, same shape as `q` | `[4, 16, 128]` |

**Why the mask is shifted:** in `q`, index != position (`q[0]` is
position 2); in `k`, index = position. Comparing real positions, not
indexes, makes prefill (A), decode (B) and chunks (C) all correct. The
textbook triangle (`is_causal=True`) assumes `q[0]` is position 0, and for
B would let the decode token see only position 0.

**Broadcasting:** `q_pos[:, None]` is `[n, 1]`, `k_pos[None, :]` is
`[1, L]`; comparing them stretches both to `[n, L]` and compares every pair.

### `paged_attention`: one layer, whole batch (concept 8)

Called **inside every layer** of the forward pass (Qwen3-0.6B: 28 layers,
each with its own `k_cache`/`v_cache`). `meta` is built once per step and
is the same for all layers.

| Variable | Meaning | Example (A/B batch) |
|---|---|---|
| `q` | queries of this step's new tokens, all requests packed | `[qA0, qA1, qA2, qB5]` |
| `k_new`, `v_new` | keys / values of the same new tokens; **not in the cache yet** | `[kA0, kA1, kA2, kB5]` |
| `start`, `end` | request `i`'s new tokens in `q`: `cu_seqlens_q[i]`, `cu_seqlens_q[i+1]` | A: `0, 3`; B: `3, 4` |
| `k`, `v` | **all** of request `i`'s keys / values, read from the cache | B: `[kB0 .. kB5]` |
| `outputs` | one `attend` result per request | `[[oA0, oA1, oA2], [oB5]]` |

Steps:
1. **write** `k_new`, `v_new` to `slot_mapping` (once, whole batch)
2. **for each request**: `q[start:end]` -> `get_kv(block_tables[i], seq_lens[i])` -> `attend`
3. **join** with `torch.cat`: `[oA0, oA1, oA2, oB5]`, same order as `q`

`k_new` goes **into** the cache; `k` comes **out of** it. Writing first is
why B's `k` already includes `kB5`.

---

## 3d. `model.py`: the Qwen3 model (concept 9)

One forward pass runs only **this step's new tokens**, all requests packed
together (the same packing as `input_ids`). No batch dimension: every
tensor is `[T, ...]`, `T` = number of new tokens (4 in the A/B batch).

```
input_ids [T] -> embed_tokens -> 28 x DecoderLayer -> norm -> hidden [T, 1024]
hidden -> lm_head -> logits [T, 151936]     (one score per vocabulary token)
```

One `DecoderLayer`:

```
x = x + self_attn(input_layernorm(x))
x = x + mlp(post_attention_layernorm(x))
```

Inside `self_attn`: `q_proj, k_proj, v_proj` -> `q_norm, k_norm` -> RoPE ->
`attn(layer_idx, q, k, v)` (concept 8) -> `o_proj`.

| Name | Meaning | Qwen3-0.6B |
|---|---|---|
| `ModelConfig` | the model's sizes, read from Hugging Face's `config.json` (`config.py`) | |
| `hidden_size` | length of each token's hidden state | `1024` |
| `num_attention_heads` | Q heads | `16` |
| `num_key_value_heads` | K/V heads | `8` |
| `head_dim` | numbers per head. **Not** `hidden_size / heads` in Qwen3: 16 x 128 = 2048 | `128` |
| `intermediate_size` | width inside the MLP | `3072` |
| `num_hidden_layers` | number of `DecoderLayer`s, each with its own KV cache | `28` |
| `vocab_size` | number of tokens the model knows | `151936` |
| `T` | number of new tokens in this step (all requests) | A/B: `4` |
| `attn` | function `(layer_idx, q, k, v) -> out` that does concept 8 for this step; the model never touches the cache itself | `PrefillAttention` or `DecodeAttention` |
| `positions` | each token's real position, used by RoPE | `[0, 1, 2, 5]` |
| `logits` | score per vocabulary token for "what comes next" | `[T, 151936]` |

### The pieces

- **RMSNorm**: `x / sqrt(mean(x^2) + eps) * weight`. Keeps the numbers in a
  steady range. Computed in float32.
- **q_norm / k_norm**: the same RMSNorm on each head of `q` and `k` (a Qwen3
  detail).
- **RoPE** (`RotaryEmbedding`): rotates `q` and `k` by an angle that grows
  with the token's position. Afterwards `q . k` depends only on the
  **distance** between the two positions. That is why `positions` must be
  real positions: B's new token is position `5`, not index `3` in the batch.
  `cos`/`sin` for every position are computed once up front.
- **MLP** (SwiGLU): `down_proj(silu(gate_proj(x)) * up_proj(x))`.
- **tie_word_embeddings**: `lm_head` uses the same matrix as
  `embed_tokens` (ids -> vectors, and vectors -> scores).

### Two attention functions (`attention.py`)

| | used when | how |
|---|---|---|
| `PrefillAttention` | any mix of prefills, chunks, decodes | `paged_attention`: loop over requests |
| `DecodeAttention` | **every** request has exactly 1 new token | `decode_attention`: all requests at once, fixed shapes |

`decode_attention` inputs are tensors, padded to fixed sizes:
- `block_tables`: `[B, max_blocks]`, short tables padded with block `0`
  (the null block). A/B decoding: `[[7, 0], [2, 9]]`.
- `seq_lens`: `[B]`; positions `>= seq_len` are masked out.
- Fixed shapes mean the same CUDA graph can be replayed every step (concept 13).

## 3e. `loader.py`: real weights (concept 10)

```
"Qwen/Qwen3-0.6B" -> download once (Hugging Face cache) -> config.json + model.safetensors
                  -> build Qwen3ForCausalLM on the GPU in bf16
                  -> copy each checkpoint tensor into the parameter with the same name
```

| Name | Meaning | Example |
|---|---|---|
| `resolve_model_path(model)` | a local folder, or a repo id that is downloaded on first use | `"Qwen/Qwen3-0.6B"` |
| `safetensors` | the file format of the weights: a name -> tensor table, read without running any code | `model.safetensors`, 311 tensors |
| parameter name | where a tensor goes; ours match Hugging Face's exactly | `model.layers.0.self_attn.q_proj.weight` |
| `lm_head.weight` | skipped when `tie_word_embeddings`: it is the same matrix as `model.embed_tokens.weight` | |

**Checked against Hugging Face** (`tests/test_loader.py`): same 12-token
prompt, every position's logits equal `transformers`' in float32 (within
0.001). In bf16 on the GPU, the predicted tokens match.

## 3f. `sampling.py`: picking the next token (concept 11)

```
logits / temperature -> keep top_k best -> keep best until probs add up to top_p -> draw one
```

| Name | Meaning | Example |
|---|---|---|
| `SamplingParams` | per-request settings (below) plus `max_tokens`, `stop_token_ids`, `ignore_eos` | |
| `temperature` | divides the logits. `0` = greedy (always the best token); `< 1` sharper; `> 1` flatter | Qwen3 default `0.6` |
| `top_k` | keep only the k most likely tokens (`0` = off) | `20` |
| `top_p` | keep the most likely tokens until their probabilities add up to `top_p` (`1` = off) | `0.95` |
| `max_tokens` | stop after this many generated tokens | `256` |
| `ignore_eos` | do not stop at end-of-sequence (benchmarks use it for fixed lengths) | |

Example with probabilities `[0.64, 0.24, 0.09, 0.03, 0.01]`:
- `top_k = 2` -> only tokens 0, 1 can be drawn
- `top_p = 0.8` -> token 0 (0.64) is not enough, 0.64 + 0.24 = 0.88 is -> tokens 0, 1

One sort per row serves both filters: both keep a **prefix** of the sorted
list. When every request has a `top_k`, only the best `max(top_k)` scores
are sorted (`topk`) instead of all 151,936; an all-greedy batch skips
sorting entirely. (Sorting the full vocabulary took 65 of 105 ms per step at
batch 16.) The draw uses `argmax(probs / random_exponential_noise)`, which picks
each token with probability `probs[i]`, without waiting for the GPU.

All requests are sampled together, each row with its own settings.

## 3g. `model_runner.py` and `engine.py`: the loop (concept 12)

```
engine.add_request(prompt)       -> scheduler.waiting

engine.step():
    batch  = scheduler.schedule()        who runs, how many tokens each
    tokens = runner.execute(batch)       metadata -> model -> logits of last tokens -> sample
    for each request in batch:
        num_computed_tokens += num_new_tokens     (move the bookmark)
        kv.cache_full_blocks(req)                 (prefix caching keys)
        append token; finished? -> scheduler.finish(req)   (frees its blocks)

engine.generate(prompts) = add all, then step() until none are left
```

| Name | Meaning | Example |
|---|---|---|
| `ModelRunner` | owns the model and the KV cache tensors; runs one batch | |
| `num_blocks` | how many KV blocks fit: GPU memory left after weights + the biggest forward pass, divided by `bytes_per_block` | Qwen3-0.6B, 4 GB GPU: ~1,000 |
| `bytes_per_block` | `2 (K,V) x layers x kv_heads x head_dim x 2 bytes x block_size` | `2*28*8*128*2*16` = 1.75 MB |
| `kv_caches` | one `(k_cache, v_cache)` pair per layer, all views of one big tensor | 28 pairs |
| `producing` | the requests whose last new token predicts a real next token (`produces_token`) | A/B: both |
| `last` | index in the packed batch of each producing request's last new token: `cu_seqlens_q[i+1] - 1` | A/B: `[2, 3]` |
| `LLMEngine` | scheduler + KV block manager + runner + tokenizer | |
| `eos_token_ids` | tokens that end a reply (from `generation_config.json`) | `<|im_end|>` 151645, `<|endoftext|>` 151643 |
| `finish_reason` | `"stop"`: an end token; `"length"`: hit `max_tokens` | |
| `StepOutput` | one request's result from one `step()`: new token, new text, finished? | |
| `IncrementalDetokenizer` | sends only the new text each step; waits while a character is split over tokens (`"\ufffd"`) | |
| chat template | wraps the prompt as a chat turn so the model answers instead of continuing it | `mini-infer generate "..."` |

**Decode or prefill path:** if every request in the batch has exactly 1 new
token, the runner uses `DecodeAttention` (vectorized), otherwise
`PrefillAttention` (loop over requests).

**Checked** (`tests/test_engine.py`): with only 14 blocks and an 8-token
budget (3 preemptions, 7 mid-prompt chunks, 12 prompt tokens reused from the
prefix cache), every output equals a naive loop that recomputes the whole
sequence with no cache. On the GPU in float32, outputs match Hugging Face's
greedy `generate` token for token.

## 3h. CUDA graphs (concept 13, `model_runner.py`)

**The problem:** one decode step of Qwen3-0.6B is ~2,000 small GPU kernels.
Launching each from Python costs ~40 us on Windows, so the CPU needs ~80 ms
to launch work the GPU finishes in ~12 ms. The GPU waits.

**The fix:** record the whole decode forward pass once as a **CUDA graph**,
then replay it with one launch each step.

A graph replays the same kernels on the same memory, so:

| Name | Meaning | Example |
|---|---|---|
| `graph_sizes` | batch sizes a graph is recorded for; a batch of 5 runs in the size-8 graph | `[1, 2, 4, 8, 16]` |
| `graph_widths` | block-table widths recorded; short requests use a narrow graph so they don't read `max_model_len` tokens each | `[4, 16, 64, 128]` blocks |
| `graphs[(size, width)]` | one recorded graph per pair | `(8, 4)` |
| static tensors (`s_input_ids`, `s_positions`, `s_slot_mapping`, `s_block_tables`, `s_seq_lens`) | fixed tensors the graphs read; each step copies this step's values into them before `replay()` | |
| `s_hidden` | fixed tensor the graphs write their output into | |
| padding entry | unused places in the batch: token 0, position 0, writes to slot 0 (the **null block 0**), reads 1 token | batch 5 in graph 8: 3 padding entries |
| memory pool | all graphs share one: they never run at the same time | |
| `enforce_eager` | `True` = never use graphs | |

Only **pure-decode** steps use graphs (`DecodeAttention`: shapes depend only
on batch size and width). Prefill steps change shape every time and run
eagerly (`PrefillAttention`).

Measured on the RTX 3050 laptop GPU (decode, 128 tokens per request):

| batch | eager | CUDA graphs |
|---|---|---|
| 1 | 6.5 tok/s | 67 tok/s |
| 8 | 50 tok/s | 338 tok/s |
| 16 | 96 tok/s | 468 tok/s |

**Checked** (`tests/test_engine.py`): with graphs, 5 requests in the size-8
graph (3 padding entries), growing from width 4 to width 16, produce exactly
the cache-free reference tokens.

## 3i. `async_engine.py` and `server.py`: serving clients (concept 14)

```
HTTP request -> generate() -> command queue -> engine thread:
                                                 add new requests / aborts
                                                 engine.step()  (all running requests together)
HTTP response <- per-request asyncio.Queue <---- StepOutput for each request
```

| Name | Meaning |
|---|---|
| `AsyncLLMEngine` | runs `LLMEngine` in a background thread; only that thread touches the engine |
| command queue | `("add", ...)` / `("abort", id)` sent from the web server to the engine thread |
| per-request `asyncio.Queue` | where the engine thread puts that request's `StepOutput`s (`call_soon_threadsafe`) |
| `abort` | the client disconnected or a stop string was found: the request is removed and its blocks freed |
| `/v1/completions` | text in, text out (OpenAI format) |
| `/v1/chat/completions` | `messages` in; wrapped with the chat template; `enable_thinking` off by default |
| `stream: true` | server-sent events: one `data: {json}` line per new piece of text, then `data: [DONE]` |
| `stop` | strings that end the reply. Checked on the **text** (a stop string can span tokens); text that could be the start of one is held back |
| `usage` | `prompt_tokens`, `completion_tokens`, `total_tokens` |

**Why a thread:** the web server waits on many clients in one thread
(asyncio). `step()` blocks for the GPU work; on that thread it would freeze
every client. Requests that arrive during a step join the next step:
continuous batching across clients.

Run it: `mini-infer serve --port 8000`, then point any OpenAI client at
`http://localhost:8000/v1`.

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
