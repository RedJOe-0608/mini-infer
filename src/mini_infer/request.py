from typing import TYPE_CHECKING

if TYPE_CHECKING:  # type hints only: importing sampling.py would pull in torch
    from mini_infer.sampling import SamplingParams


class Request:
    def __init__(self, request_id: str, prompt_ids: list[int], sampling_params: "SamplingParams | None" = None):
        self.request_id = request_id        #every new turn gets a new request_id, because every turn gets its own Request object
        self.prompt_len = len(prompt_ids)    # input tokens for this turn (whole conversation so far)
        self.token_ids = list(prompt_ids)   # prompt + every token generated so far

        self.num_computed_tokens = 0        # tokens whose K/V is already in the cache
        self.block_ids: list[int] = []      # the list of block_ids a request owns
        self.block_hashes: list[int] = []   # keys of this request's full blocks, in order

        self.sampling_params = sampling_params  # temperature, top_k, top_p, max_tokens, ... (set by the engine)
        self.finish_reason: str | None = None   # "stop" (end token) or "length" (max_tokens); None while running

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def output_ids(self) -> list[int]:
        return self.token_ids[self.prompt_len:]


# question? how to give memory to requests when we don't know how long they'll get.

