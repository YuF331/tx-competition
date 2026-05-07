from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable


TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fffA-Za-z_（）()]+|\d+\.\d+|\d+|[^\s]")


@dataclass
class SimpleTokenizer:
    token_to_id: dict[str, int]
    id_to_token: list[str]

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    CLS_TOKEN = "<CLS>"
    SEP_TOKEN = "<SEP>"

    @classmethod
    def build(
        cls,
        texts: Iterable[str],
        min_freq: int = 2,
        max_vocab_size: int = 50000,
    ) -> "SimpleTokenizer":
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(cls._tokenize_static(text))

        specials = [
            cls.PAD_TOKEN,
            cls.UNK_TOKEN,
            cls.CLS_TOKEN,
            cls.SEP_TOKEN,
        ]
        kept = [
            token
            for token, freq in counter.most_common()
            if freq >= min_freq and token not in specials
        ]
        kept = kept[: max_vocab_size - len(specials)]
        id_to_token = specials + kept
        token_to_id = {token: idx for idx, token in enumerate(id_to_token)}
        return cls(token_to_id=token_to_id, id_to_token=id_to_token)

    @staticmethod
    def _tokenize_static(text: str) -> list[str]:
        return TOKEN_PATTERN.findall(text)

    def tokenize(self, text: str) -> list[str]:
        return self._tokenize_static(text)

    def encode(self, text: str, max_length: int) -> list[int]:
        tokens = [self.CLS_TOKEN] + self.tokenize(text)[: max_length - 2] + [self.SEP_TOKEN]
        unk_id = self.token_to_id[self.UNK_TOKEN]
        return [self.token_to_id.get(token, unk_id) for token in tokens]

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.PAD_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def state_dict(self) -> dict:
        return {"id_to_token": self.id_to_token}

    @classmethod
    def from_state_dict(cls, state: dict) -> "SimpleTokenizer":
        id_to_token = list(state["id_to_token"])
        token_to_id = {token: idx for idx, token in enumerate(id_to_token)}
        return cls(token_to_id=token_to_id, id_to_token=id_to_token)
