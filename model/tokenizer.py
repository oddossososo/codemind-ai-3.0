"""A tiny, dependency-free UTF-8 byte tokenizer owned by CodeMind.

IDs 0..255 represent raw UTF-8 bytes. Special IDs are fixed so checkpoints
remain portable and do not depend on an external model tokenizer.
"""
from __future__ import annotations

import json
from pathlib import Path

BYTE_COUNT = 256
PAD_ID = 256
BOS_ID = 257
EOS_ID = 258
VOCAB_SIZE = 259


class CodeMindTokenizer:
    pad_token_id = PAD_ID
    bos_token_id = BOS_ID
    eos_token_id = EOS_ID
    vocab_size = VOCAB_SIZE

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        ids = list(text.encode("utf-8"))
        if add_bos:
            ids.insert(0, BOS_ID)
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        for token in ids:
            token = int(token)
            if 0 <= token < BYTE_COUNT:
                raw.append(token)
            elif not skip_special_tokens:
                raw.extend(f"<|special:{token}|>".encode("ascii"))
        return raw.decode("utf-8", errors="replace")

    def save_pretrained(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        metadata = {
            "name": "CodeMindByteTokenizer",
            "version": 1,
            "vocab_size": VOCAB_SIZE,
            "pad_token_id": PAD_ID,
            "bos_token_id": BOS_ID,
            "eos_token_id": EOS_ID,
            "encoding": "UTF-8 bytes",
        }
        (path / "tokenizer.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def from_pretrained(cls, directory: str | Path) -> "CodeMindTokenizer":
        path = Path(directory) / "tokenizer.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if metadata.get("name") != "CodeMindByteTokenizer" or metadata.get("vocab_size") != VOCAB_SIZE:
            raise ValueError("Unsupported CodeMind tokenizer metadata")
        return cls()
