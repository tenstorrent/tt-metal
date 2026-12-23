# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Compare the same saved device inputs against released and seeded projections on CPU."""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from prompts import questions

from models.demos.deepseek_v3_d_p.reference.glm_5_4.synthetic_gates import GLM54_SYNTHETIC_SEED, synthetic_gate_weights

j = Path(sys.argv[1])
orig = j / "reference"
res = []
for i in [1, 2]:
    old = synthetic_gate_weights(6144, i, seed=GLM54_SYNTHETIC_SEED)

    def load(k):
        p = orig / f"loop_region_gate_1_{i-1}.{k}"
        return torch.frombuffer(bytearray(p.read_bytes()), dtype=torch.bfloat16).float()

    for f in sorted(j.glob(f"gate{i}-q*.pt")):
        data = torch.load(f, map_location="cpu", weights_only=True)
        x = data["x"].as_subclass(torch.Tensor).float()
        got = data["tt_beta"].as_subclass(torch.Tensor).float()
        norm = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + torch.finfo(torch.float32).eps)
        real = F.linear(norm, load("weight").reshape(1, -1), load("bias")).sigmoid()
        synth = F.linear(norm, old["proj_weight"].float(), old["proj_bias"].float()).sigmoid()
        assert torch.allclose(real, data["cpu_beta"], rtol=1e-5, atol=1e-6)
        e = (real - got).abs()
        d = (synth - got).abs()
        row = dict(
            gate=i,
            file=f.name,
            n=len(x),
            live=float(got[-1, 0]),
            released=float(real[-1, 0]),
            seed1=float(synth[-1, 0]),
            real_max=float(e.max()),
            old_max=float(d.max()),
            real_mae=float(e.mean()),
            old_mae=float(d.mean()),
        )
        print(row)
        res.append(row)
assert len(res) == 2 * len(questions)
(j / "control.json").write_text(json.dumps(res, indent=2) + "\n")
