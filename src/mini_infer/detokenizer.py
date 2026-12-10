"""Turning generated token ids into text, a piece at a time, for streaming.

A token is not always a whole character: an emoji or a Chinese character can
be split over several tokens. Decoding those one by one gives a broken
character ("�"). So each step we decode the request's whole output and
send only the part after what was already sent, holding back while the text
ends in a broken character.
"""

from typing import Any


class IncrementalDetokenizer:
    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self.sent: dict[str, int] = {}  # request_id -> characters already sent

    def next_text(self, request_id: str, output_ids: list[int], finished: bool = False) -> str:
        text = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        if text.endswith("�") and not finished:
            return ""  # wait for the rest of the character
        start = self.sent.get(request_id, 0)
        self.sent[request_id] = len(text)
        if finished:
            self.sent.pop(request_id, None)
        return text[start:]
