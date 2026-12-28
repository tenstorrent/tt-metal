# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Replay the first logits of each answer from saved hidden states and the checkpoint LM head."""

import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from prompts import questions, tok
from safetensors import safe_open

j = Path(sys.argv[1])
ck = Path(os.environ["GLM54_HF_MODEL"])
keys = json.loads((ck / "model.safetensors.index.json").read_text())["weight_map"]
source = next(
    v
    for file in j.glob("evidence-*.jsonl")
    for line in file.read_text().splitlines()
    if (v := json.loads(line))["event"] == "output_source"
)


def load(name, sha):
    with safe_open(ck / keys[name], framework="pt", device="cpu") as f:
        t = f.get_tensor(name)
        assert hashlib.sha256(memoryview(t.contiguous().view(torch.uint8).numpy())).hexdigest() == sha
        return t.float()


head = load("lm_head.weight", source["head_sha256"])
gain = load("model.language_model.norm.weight", source["norm_sha256"])
result = []
for q in range(len(questions)):
    sample = torch.load(j / f"last-q{q}.pt", weights_only=True, map_location="cpu")
    raw, norm, logits = [sample[k].as_subclass(torch.Tensor) for k in ("hidden", "normed", "logits")]
    step = next(v for file in sorted(j.glob("step-*.json")) if (v := json.loads(file.read_text()))["question"] == q)
    expected = head @ norm
    cpu = head @ (gain * raw * torch.rsqrt(raw.square().mean() + source["eps"]))
    e = float((logits - expected).abs().max())
    assert e < 0.0001 and int(cpu.argmax()) == step["id"] == int(expected.argmax())
    assert expected.topk(5).indices.tolist() == step["top"]
    row = dict(
        question=q,
        token=step["id"],
        text=tok.decode([step["id"]]),
        top5=step["top"],
        logits=step["logits"],
        cpu_norm_id=int(cpu.argmax()),
        replay_max_abs=e,
    )
    result.append(row)
    print(row)
(j / "lm-head-check.json").write_text(json.dumps(result, indent=2) + "\n")
