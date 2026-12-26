# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Match an entire scored CPU turn to the original HTTP input and forced reply."""

import argparse
import json
from pathlib import Path

import torch

from ..serving.replay import validate
from .compare import compare


def score(folder, golden, adapter=None):
    cases = [json.loads(line) for line in (folder / "teacher-plan.jsonl").read_text().splitlines()]
    total = validate(cases)
    width = golden["logits"].shape[1]
    path = folder / "teacher-logits.bf16"
    assert path.stat().st_size == total * width * 2
    scores = torch.from_file(str(path), size=total * width, dtype=torch.bfloat16).view(total, width)
    tokens = golden["tokens"].flatten().tolist()
    offset = 0
    matches = []
    for case in cases:
        n = len(case["reply"])
        if case["prompt"] + case["reply"] == tokens:
            matches.append((case, offset, n))
        offset += n
    if len(matches) != 1:
        raise ValueError(f"Expected one complete recorded turn, found {len(matches)}")
    case, start, n = matches[0]
    # HTTP provides the distribution predicting each reply token. The extra
    # CPU distribution after the final reply has no teacher target.
    assert golden["positions"].tolist() == list(range(len(tokens) - n - 1, len(tokens)))
    assert golden["score_mask"].tolist() == [True] * n + [False]
    logits = scores[start : start + n]
    if adapter is not None:
        for mode in ("cold", "cached"):
            saved = torch.load(adapter / f"swe-full-{mode}.pt", weights_only=True, mmap=True)
            assert saved.shape == golden["logits"].shape
            torch.testing.assert_close(logits.float(), saved[:-1].float(), atol=0, rtol=0)
    rows = {k: golden[k][:-1] for k in ("logits", "positions", "score_mask")}
    return dict(
        task=case["task"],
        turn=case["turn"],
        offset=start,
        exact_adapter_logits=logits.numel() if adapter else None,
        **compare(logits, rows, aggregate=True),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Folder containing swe-full.pt")
    parser.add_argument("http", type=Path)
    parser.add_argument("--adapter", type=Path, help="Require equality to both adapter replays")
    args = parser.parse_args()
    torch.set_num_threads(4)
    golden = torch.load(args.reference / "swe-full.pt", mmap=True, weights_only=True)
    print(json.dumps(score(args.http, golden, args.adapter)))
