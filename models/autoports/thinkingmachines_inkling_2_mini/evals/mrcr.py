# SPDX-License-Identifier: Apache-2.0
"""Offline OpenAI MRCR v2 comparison for the eight-needle 256K–512K bin."""

import hashlib
import json
from difflib import SequenceMatcher
from pathlib import Path

SHA256 = "20edc8b6066841779263ffb6b44db5b570481b5d8584a50766a76332448e24d7"


def prepare(root: Path) -> list[dict]:
    """Return pinned rows. Only each row's messages belong in the HTTP request."""
    data = (root / "mrcr.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected MRCR data. Rebuild from the pinned public files.")
    return [json.loads(line) for line in data.splitlines()]


def score(item: dict, content: str) -> float:
    """Match OpenAI's grade function exactly, including argument order and autojunk."""
    prefix = item["random_string_to_prepend"]
    if not content.startswith(prefix):
        return 0.0
    candidate = content.removeprefix(prefix)
    reference = item["answer"].removeprefix(prefix)
    return SequenceMatcher(None, candidate, reference).ratio()
