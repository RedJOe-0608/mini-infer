from collections import deque
from dataclasses import dataclass

from mini_infer.kv_cache import KVCacheManager
from mini_infer.request import Request

@dataclass
class ScheduledRequest:
    req: Request
    num_new_tokens: int

    @property
    def produces_token(self) -> bool:
        return self.req.num_computed_tokens + self.num_new_tokens == self.req.num_tokens

# Each step, the scheduler hands the engine a list saying "run this request, for this many tokens." 
class Scheduler:
    def __init__(self, kv: KVCacheManager, max_num_seqs: int, max_num_batched_tokens: int):
        self.kv = kv
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens

        self.waiting: deque[Request] = deque()
        self.running : list[Request] = []
        self.preempted = False

    # remove the newest's request's kv, and free the kv blocks. then, add it to the start of the waiting queue, so its the first to get popped.
    def _preempt(self, victim: Request) -> None:
        self.running.remove(victim)
        self.kv.free(victim)
        victim.num_computed_tokens = 0
        victim.block_hashes = []
        self.waiting.appendleft(victim)
        self.preempted = True

    def _allocate_or_preempt(self, req: Request, n: int) -> bool:
        while not self.kv.allocate(req, n):
            victim = self.running[-1]
            self._preempt(victim)

            if victim is req:
                return False

        return True

    def add(self, req: Request) -> None:
        self.waiting.append(req)

    def schedule(self) -> list[ScheduledRequest]:
        budget = self.max_num_batched_tokens
        batch: list[ScheduledRequest] = []
        self.preempted = False
    
        for req in self.running:
            if budget == 0:
                break
            n = min(req.num_tokens - req.num_computed_tokens, budget)
            if not self._allocate_or_preempt(req, n):
                break
            batch.append(ScheduledRequest(req, n))
            budget -= n

        while not self.preempted and self.waiting and budget > 0 and len(self.running) < self.max_num_seqs:
            req = self.waiting[0]
            if not req.block_ids:
                self.kv.use_cached_prefix(req)
            n = min(req.num_tokens - req.num_computed_tokens, budget)
            if not self.kv.allocate(req,n):
                self.kv.free(req)
                req.num_computed_tokens = 0
                req.block_hashes = []
                break

            self.waiting.popleft()
            self.running.append(req)
            batch.append(ScheduledRequest(req, n))
            budget -= n

        return batch

    def finish(self, req: Request):
        if req in self.running:
            self.running.remove(req)
        elif req in self.waiting:
            # covers the case where a request finishes before it ever started, for example when the user closes the browser while still in line. Then we just take it out of the line.
            self.waiting.remove(req)
        self.kv.free(req)
