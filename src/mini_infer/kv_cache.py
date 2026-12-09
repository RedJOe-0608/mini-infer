from collections import deque
import math
from mini_infer.request import Request

def compute_block_hash(prev_hash: int | None, token_ids: list[int]) -> int:
    #key for one full block: depends on these tokens AND everything before them.
    return hash((prev_hash, tuple(token_ids)))

class KVCacheManager:
    """
    Bookkeeping for which KV-cache blocks are free and which request owns
    which. It only deals in block *numbers*; it never touches GPU memory.
    The model writes the actual K/V later, using the numbers handed out here.

    Where num_blocks comes from
    ---------------------------
    The KV cache gets whatever GPU memory is left over, not the whole card:

        GPU memory
        ├── model weights
        ├── activations / scratch space for the forward pass
        ├── safety margin (gpu_memory_utilization < 1.0)
        └── the rest  ──►  KV cache blocks

    block_size is in tokens, but each token costs bytes. One token stores a
    K and a V vector in every layer:

        bytes_per_token = 2 (K, V) * layers * kv_heads * head_dim * dtype_bytes
        bytes_per_block = bytes_per_token * block_size
        num_blocks      = leftover_memory // bytes_per_block

    e.g. Qwen3-0.6B (28 layers, 8 KV heads, head_dim 128, bf16):
        2 * 28 * 8 * 128 * 2 = 114,688 bytes ≈ 112 KB per token
        block_size 16 -> 1.75 MB per block; ~2 GB left -> ~1,170 blocks

    That math lives in the model runner. Here num_blocks is just given.

    One block number covers every layer
    -----------------------------------
    Each layer has its own separate cache tensor, and the values differ per
    layer: layer i computes K/V from its own input (layer i-1's output) with
    its own k_proj / v_proj weights, and its attention reads only its own cache.

        layer 0 cache:  [num_blocks, block_size, kv_heads, head_dim]
        layer 1 cache:  [num_blocks, block_size, kv_heads, head_dim]
        ...

    All layer tensors share the same shape, so block 5 means "row 5 in every
    layer's tensor": different data per layer, same addresses. That is why one
    block_ids list per request is enough, and why the bytes formula has the
    `* layers` factor: reserving one block reserves it in all of them.
    """

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size  # tokens per block

        # Every block except block 0, which is reserved as a "null block" that
        # padding can point at; it is never handed to a request.
        # A deque so we can pop free blocks from the front and return them to
        # the back cheaply. (Replaced with an LRU list once we add prefix caching.)
        self.free_blocks: deque[int] = deque(range(1, num_blocks))
        # how many requests have each block in their block_ids (index = block number)
        self.ref_count : list[int] = [0] * num_blocks
        # key -> block number, for every full block whose K/V can be reused.
        self.hash_to_block: dict[int, int] = {}
        # the reverse: each block's key, or None if it has none (index = block number)
        self.block_hash: list[int | None] = [None] * num_blocks

    def allocate(self, req: Request, num_new_tokens: int) -> bool:

        # step1: how many tokens will the request have in the cache after this step?
        total = req.num_computed_tokens + num_new_tokens
        # step2: how many blocks does the above take?
        blocks_needed = math.ceil(total / self.block_size)
        # step3: subtract the number of blocks the request already owns.
        need = blocks_needed - len(req.block_ids)

        if need > len(self.free_blocks):
            return False

        for _ in range(need):
            block = self.free_blocks.popleft()
            old_key = self.block_hash[block]
            if old_key is not None:
                if self.hash_to_block.get(old_key) == block:
                    del self.hash_to_block[old_key]
                self.block_hash[block] = None
            self.ref_count[block] = 1
            req.block_ids.append(block)
        return True

    def free(self, req: Request) -> None:
        for block in req.block_ids:
            self.ref_count[block] -=1
            if self.ref_count[block] == 0:
                self.free_blocks.append(block)
        req.block_ids = []

    def cache_full_blocks(self, req: Request) -> None:
        # call after the bookmark moves: give a key to every block that just became full
        num_full = req.num_computed_tokens // self.block_size

        for i in range(len(req.block_hashes), num_full):
            start = i * self.block_size
            tokens = req.token_ids[start : start + self.block_size]
            prev_hash = req.block_hashes[-1] if req.block_hashes else None
            key = compute_block_hash(prev_hash, tokens)
            req.block_hashes.append(key)

            block = req.block_ids[i]        # the block number holding these tokens
            self.block_hash[block] = key    # block -> key
            self.hash_to_block[key] = block # key -> block

    def use_cached_prefix(self, req: Request) -> None:
        # for a new request (no blocks, bookmark 0): reuse cached blocks for the start of its prompt
        max_blocks = (req.num_tokens - 1) // self.block_size # leave the last token so that we will have something to generate.
        prev_hash = None

        for i in range(max_blocks):
            start = i * self.block_size
            tokens = req.token_ids[start : start + self.block_size]
            key = compute_block_hash(prev_hash, tokens)
            block = self.hash_to_block.get(key)

            if block is None:
                break                   # stop at first miss

            req.block_ids.append(block)
            if self.ref_count[block] == 0:
                self.free_blocks.remove(block)      # it was free-but-cached; now it's in use again.
            self.ref_count[block] += 1              # one more request is now using this block
            req.block_hashes.append(key)
            prev_hash = key

        req.num_computed_tokens = len(req.block_ids) * self.block_size