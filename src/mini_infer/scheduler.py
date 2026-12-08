from collections import deque
from dataclasses import dataclass

from mini_infer.kv_cache import KVCacheManager
from mini_infer.request import Request

@dataclass
class ScheduledRequest:
    req: Request
    num_new_tokens: int

# Each step, the scheduler hands the engine a list saying "run this request, for this many tokens." 
class Scheduler:
    def __init__(self, kv: KVCacheManager, max_num_seqs: int, max_num_batched_tokens: int):
        self.kv = kv
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens

        self.waiting: deque[Request] = deque()
        self.running : list[Request] = []

    def add(self, req: Request) -> None:
        self.waiting.append(req)

    def schedule(self) -> list[ScheduledRequest]:
        budget = self.max_num_batched_tokens
        batch: list[ScheduledRequest] = []

    
        for req in self.running:
            n = req.num_tokens - req.num_computed_tokens
            # The allocate check only asks "is there space to store these tokens?" It says nothing about how long the step takes to process them.
            if n > budget or not self.kv.allocate(req, n):
                continue
            batch.append(ScheduledRequest(req, n))
            budget -= n

        while self.waiting and len(self.running) < self.max_num_seqs:
            req = self.waiting[0]
            n = req.num_tokens - req.num_computed_tokens
            if n > budget or not self.kv.allocate(req,n):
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
