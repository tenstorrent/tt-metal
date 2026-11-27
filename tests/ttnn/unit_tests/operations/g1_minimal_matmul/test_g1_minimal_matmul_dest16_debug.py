# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Debug artifacts of the 16-bit DEST K-seam investigation (expert debugger; DEST16_NO_RELOAD).

Findings these tests pin down:
  1. A 16-bit DEST add rounds ties away from zero (a magnitude bias, not round-to-nearest-even), so the error of an
     in-DEST running sum grows with its magnitude. bfp8 operands (few significant bits) tie often.
  2. matmul_block<LastBlockTarget::Out> reloads the partials into DEST on the last K-block and keeps accumulating
     there: its output is bit-identical to ONE K-block over all of K, i.e. DEST16_BLOCK_K_MAX does not bound the
     in-DEST chain on that walk. (The pack to / reload from cb_partials and the Bfp8_b <-> Float16_b reconfigs are
     exact: a zeroed K-block reproduces the one-K-block output bit for bit.)
  3. DEST16_NO_RELOAD (every K-block folded into cb_partials by packer L1 accumulation) fixes the bf8b 512^3 cells.
"""

import pytest
import torch
import ttnn

from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD


def _run(device, a, b, dt, fid, out_dtype=ttnn.float32):
    device.disable_and_clear_program_cache()  # the knobs below change the descriptor, not the cache key
    ta = ttnn.from_torch(a, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    tb = ttnn.from_torch(b, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=False)
    out = ttnn.to_torch(g1_minimal_matmul(ta, tb, compute_kernel_config=cfg, dtype=out_dtype)).double()
    refq = ttnn.to_torch(ta).double() @ ttnn.to_torch(tb).double()
    return out, refq


def _rel(o, r):
    return ((o - r).pow(2).mean().sqrt() / r.std()).item()


def test_dest16_add_rounds_ties_away(device, monkeypatch):
    # One 9-tile K-block, A = 1, B = 1.0625 (exact in bfp8_b; LoFi/HiFi2 phase 0 carries it all). Each MVMUL adds
    # 16 * 1.0625 = 17. Hand values: after 8 tiles 272 (exact); in [256, 512) the bf16 ulp is 2, so 272 + 17 = 289
    # and 289 + 17 (or 290 + 17) are ties. Round-half-away: 290 -> 308. RNE would give 288 -> 304. Exact: 306.
    monkeypatch.setattr(PD, "SINGLE_WALK_K_BLOCKS", 1)
    monkeypatch.setattr(PD, "DEST16_BLOCK_K_MAX", 16)
    a = torch.ones(32, 288)
    b = torch.full((288, 32), 1.0625)
    out, _ = _run(device, a, b, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2)
    assert sorted(set(out.flatten().tolist())) == [308.0]


def test_dest16_reload_equals_one_chain(device, monkeypatch):
    # Same 2 x 2 subblock both ways: (a) 2 K-blocks of 8 on matmul_block<Out> (partials reload), (b) ONE 16-tile
    # K-block. Bit-identical => the reload continues the in-DEST chain over all of K.
    torch.manual_seed(0)
    a, b = torch.randn(512, 512), torch.randn(512, 512)
    # The forced 2 x 2 subblock must divide every block both walks pick. Refinement 4's SPLIT_TRAILING_OUTPUT ranking
    # moves the one-chain walk (fp32 output: output-heavy) to an 8 x 8 split with 1-wide blocks, where a forced
    # sb_w = 2 is an illegal blocking (the real choose_subblock never returns one) and the output is garbage: pin the
    # split ranking this bit-identity comparison was written against.
    monkeypatch.setattr(PD, "SPLIT_TRAILING_OUTPUT", False)
    monkeypatch.setattr(PD, "choose_subblock", lambda bm, bn, dl, geom=None, ragged=True: (2, 2))
    monkeypatch.setattr(PD, "NONE_RAW_WALK", False)
    monkeypatch.setattr(PD, "DEST16_NO_RELOAD", False)
    reload_out, refq = _run(device, a, b, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2)
    monkeypatch.setattr(PD, "SINGLE_WALK_K_BLOCKS", 1)
    monkeypatch.setattr(PD, "DEST16_BLOCK_K_MAX", 16)
    one_chain_out, _ = _run(device, a, b, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2)
    assert torch.equal(reload_out, one_chain_out)
    monkeypatch.setattr(PD, "SINGLE_WALK_K_BLOCKS", 2)
    monkeypatch.setattr(PD, "DEST16_BLOCK_K_MAX", 8)
    monkeypatch.setattr(PD, "DEST16_NO_RELOAD", True)
    no_reload_out, _ = _run(device, a, b, ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2)
    # measured: reload 0.0143, no reload 0.0094 (bf8b, fp32 output, vs the quantized-operand matmul)
    assert _rel(no_reload_out, refq) < 0.8 * _rel(reload_out, refq)


@pytest.mark.parametrize("fid", [ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4], ids=["HiFi2", "HiFi4"])
def test_dest16_bf8b_512_cube(device, fid):
    # The translated golden cell test_linear_dtype_compute_config[bf8b-fp16_acc-*-without_bias-512-512-512-...]:
    # rel-RMSE vs torch with a bfloat8_b output, 0.0221 before DEST16_NO_RELOAD, 0.0176 after (threshold 0.02).
    torch.manual_seed(0)
    a, b = torch.randn(512, 512), torch.randn(512, 512)
    out, refq = _run(device, a, b, ttnn.bfloat8_b, fid, out_dtype=ttnn.bfloat8_b)
    ref = (a @ b).double()
    assert torch.nn.functional.mse_loss(ref, out).sqrt().item() / ref.std().item() < 0.02
    assert _rel(out, refq) < 0.016
