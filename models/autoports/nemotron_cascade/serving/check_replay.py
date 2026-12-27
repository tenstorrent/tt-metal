# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU test of exact replay, deliberate corruptions and full-vocabulary KL."""

import json
import tempfile
from pathlib import Path

import torch

from .replay import VOCAB, capture_logits, compare, prepare_recorded, records
from .teacher import Trajectory


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Corrupt teacher sequence accepted")


def check(root):
    replies = root / "source"
    raw = "first\u2028second\u2029third\u0085fourth\n"
    with replies.open("x", encoding="utf-8") as f:
        for task in ("0", "1"):
            for turn in range(2):
                record = dict(
                    task=task,
                    message=dict(content=raw),
                    status=200,
                    id=f"{task}-{turn}",
                    prompt_prefix_length=2 * turn,
                    prompt_suffix_ids=[7, 11],
                    token_ids=[4, 19],
                    usage=dict(prompt_tokens=2 + 2 * turn, completion_tokens=2),
                )
                print(json.dumps(record, ensure_ascii=False), file=f)
    assert b"\xe2\x80\xa8" in replies.read_bytes()
    assert [row["message"]["content"] for row in records(replies)] == [raw] * 4

    control, trial = root / "control", root / "trial"
    for folder in (control, trial):
        folder.mkdir()
        plan = folder / "teacher-plan.jsonl"
        prepare_recorded(replies, plan)
        cases = [json.loads(line) for line in plan.read_text().splitlines()]
        with (folder / "teacher-logits.bf16").open("xb") as output:
            teacher = Trajectory(cases, output)
            for i, case in enumerate(cases):
                tokens = torch.tensor([case["prompt"]])
                if not i:
                    reject(lambda: teacher.prompt(tokens + 1, 0, 2, True))
                teacher.prompt(tokens, tokens.numel() - 2, tokens.numel(), True)
                logits = torch.zeros((1, 1, VOCAB))
                logits[0, 0, 3] = 2
                if folder == trial and i == 1:
                    logits[0, 0, 10] = 4
                assert teacher.force(logits).argmax().item() == 4
                assert logits.max().item() > 0
                position = torch.tensor([tokens.numel()])
                reject(lambda: teacher.check_input(torch.tensor([[4]]), position + 1))
                reject(lambda: teacher.check_input(torch.tensor([[3]]), position))
                teacher.check_input(torch.tensor([[4]]), position)
                assert teacher.force(logits).argmax().item() == 19
    table = root / "scores.jsonl"
    reject(lambda: compare(control, trial, table, equal_columns=2048))
    compare(control, control, root / "exact.jsonl", equal_columns=32768)
    compare(control, trial, table)
    rows = [json.loads(line) for line in table.read_text().splitlines()]
    assert len(rows) == 8
    for i, row in enumerate(rows):
        assert row["control"] == 3
        if i in (2, 3):
            assert row["trial"] == 10 and row["kl"] > 0
            assert row["control_margin"] == 2
        else:
            assert row["trial"] == 3 and row["kl"] == 0
    for center in (20, 24):
        folder = root / str(center)
        folder.mkdir()
        (folder / "teacher-plan.jsonl").write_bytes(plan.read_bytes())
        path = folder / "teacher-logits.fp32"
        # This residual can represent a score difference far smaller than
        # a single BF16 ULP around 20 or 24. Include every finite BF16 key.
        residual = torch.arange(1 << 16, dtype=torch.int32).short().view(torch.bfloat16).float()
        residual = residual[residual.isfinite()]
        raw = torch.zeros(1, 1, VOCAB)
        raw[0, 0, : len(residual)] = residual + center
        assert not torch.equal(raw, raw.bfloat16().float())
        with path.open("xb") as f:
            teacher = Trajectory(cases, f, center=center)
            for case in cases:
                tokens = torch.tensor([case["prompt"]])
                teacher.prompt(tokens, 0, tokens.numel(), True)
                reject(lambda: teacher.force(torch.full_like(raw, float("nan"))))
                reject(lambda: teacher.force(torch.full_like(raw, 1.12513)))
                teacher.force(raw)
                teacher.check_input(torch.tensor([[4]]), torch.tensor([tokens.numel()]))
                teacher.force(raw)
        loaded = capture_logits(folder, 8)
        assert loaded.dtype == torch.float32 and torch.equal(loaded, raw.view(1, -1).expand(8, -1))
        reject(lambda: compare(control, folder, folder / "bad.jsonl", equal_columns=2048))
        (folder / "teacher-logits.bf16").touch()
        reject(lambda: capture_logits(folder, 8))
    print("Teacher forcing, corruption checks, exact logits, top-1 and KL passed")


if __name__ == "__main__":
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
