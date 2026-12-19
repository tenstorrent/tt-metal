# SPDX-License-Identifier: Apache-2.0

"""Offline prompts and scoring for the pinned GraphWalks BFS 256K subset."""

import hashlib
import json
import re
from pathlib import Path

DATASET_REVISION = "f338bb265735a56a79f4b0f5def722c9c3268ead"
DATASET_FILE = "graphwalks_256k_to_1mil.parquet"
DATASET_SHA256 = "537879431c72a42e3b500f80efc3047e7facb90390b6063d33679b4320985911"
BRACKETED_LIST = re.compile(r"\[.*\]")


def prepare(root: Path) -> list[dict]:
    """Load the pinned subset from the data directory or its parent."""
    data = Path(root)
    if (data / "data").is_dir():
        data /= "data"

    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    payload = (data / "bfs_256k_12.jsonl").read_bytes()
    if (
        manifest["dataset_revision"] != DATASET_REVISION
        or manifest["dataset_sha256"] != DATASET_SHA256
        or manifest["subset_sha256"] != "d4cf777b181408f94e01151e13ec26b29a3ff5576723bf22933ab077aac33c0f"
        or hashlib.sha256(payload).hexdigest() != manifest["subset_sha256"]
    ):
        raise ValueError("GraphWalks data failed its manifest checks")

    items = [json.loads(line) for line in payload.splitlines()]
    if len(items) != 12 or [item["id"] for item in items] != manifest["item_ids"]:
        raise ValueError("GraphWalks task IDs do not match the manifest")
    return items


def score(item: dict, content: str) -> float:
    """Return OpenAI's per-example set F1 from the visible final response."""
    final_line = content.rsplit("\n", 1)[-1]
    if "Final Answer:" not in final_line:
        return 0.0
    match = BRACKETED_LIST.search(final_line)
    if match is None:
        return 0.0

    answer_parts = match.group(0).strip("[]").split(",")
    predicted = {part.strip() for part in answer_parts if part.strip()}
    expected = set(item["answer_nodes"])
    if not predicted and not expected:
        return 1.0

    # The set form of the harmonic mean avoids rounding twice through
    # precision and recall, including at the supplementary 0.9 threshold.
    return 2 * len(predicted & expected) / (len(predicted) + len(expected))


def score_above_90(item: dict, content: str) -> float:
    """Return the supplementary strict F1 > 0.9 indicator."""
    return float(score(item, content) > 0.9)
