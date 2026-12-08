# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU (mock cluster, no chips): the D-408 levers of the V3 device tower on the torch stand-in for ttnn (``vision_fake_ttnn``); D-413 defaults = cell C1 (flash, fp32 residual), ATTENTION=math stays opt-in.

* QWEN4_VISION_ATTENTION=math: fp32 scores + fp32 softmax per block of query rows; equals the flash path's exact attention (pad keys masked, a block size that does not divide the rows,
  falls back to flash for a multi-segment input and for rows above QWEN4_VISION_MATH_MAX_ROWS);
* QWEN4_VISION_RESIDUAL=fp32: the residual stream stays fp32 between the adds (BF16 LayerNorm outputs and matmul operands), the features come out BF16 as always;
* defaults: unset = flash attention + the fp32 residual (no math op is ever called), bad values raise ValueError, the evidence line carries both tags.

Not proven here: the kernels (fp32 softmax rows / fp32 LayerNorm tiles against the L1 wall, DRAM transient, time): the mock run and the silicon cell (D408_DS41_COMPARISON.md).
"""

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b import vision_device as VD
from models.demos.blackhole.qwen4_35b_a3b.tests.test_vision_device_no_device import (  # noqa: F401  (dev is a fixture)
    TINY,
    dev,
    encoder,
    pcc,
    pixels,
    state_of,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import vision as tower_module
from models.demos.blackhole.qwen38_flash_next.vision_reference import VisionTowerReference

MATH_CORE = {"matmul", "softmax", "slice", "transpose", "multiply"}  # + "concat" when the rows need more than one block
MATH_OPS = MATH_CORE | {"concat"}


@pytest.fixture(autouse=True)
def levers_restored(monkeypatch):
    for name in (
        "QWEN4_VISION_ATTENTION",
        "QWEN4_VISION_RESIDUAL",
        "QWEN4_VISION_FIDELITY",
        "QWEN4_VISION_MATH_ROWS",
        "QWEN4_VISION_MATH_MAX_ROWS",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in (("ATTENTION", "flash"), ("RESIDUAL", "bf16"), ("MATH_ROWS", 256), ("MATH_MAX_ROWS", 2048)):
        monkeypatch.setattr(tower_module, name, value)  # restored after the test


def run(dev, monkeypatch, grid, *, ladder=(64, 128), attn=4.0, **env):
    for k, v in env.items():
        monkeypatch.setenv(f"QWEN4_VISION_{k}", str(v))
    enc, state = encoder(dev, TINY, ladder, attn=attn)
    pv = pixels(TINY, grid)
    _, rec = dev
    rec.calls.clear()
    return enc.encode(pv, grid).float(), pv, state, set(rec.calls)


def test_the_defaults_are_cell_c1_flash_attention_and_the_fp32_residual_and_explicit_values_are_the_same(
    dev, monkeypatch
):
    grid = [[1, 4, 6]]
    got, _, _, ops = run(dev, monkeypatch, grid)
    assert (tower_module.ATTENTION, tower_module.RESIDUAL) == ("flash", "fp32")  # D-413: the flag's setting
    assert not ops & MATH_OPS and "sdpa" in ops
    again, _, _, _ = run(dev, monkeypatch, grid, ATTENTION="flash", RESIDUAL="fp32")  # explicit defaults = the same
    assert torch.equal(got, again)
    monkeypatch.delenv("QWEN4_VISION_ATTENTION")
    monkeypatch.delenv("QWEN4_VISION_RESIDUAL")
    old, _, _, ops = run(dev, monkeypatch, grid, RESIDUAL="bf16")  # an explicit bf16 is cell C0 (the pre-D-413 default)
    assert tower_module.RESIDUAL == "bf16" and not ops & MATH_OPS and "sdpa" in ops


@pytest.mark.parametrize("grid,ladder", [([[1, 4, 6]], (64,)), ([[1, 8, 10]], (128,)), ([[1, 4, 4]], (64, 128))])
@pytest.mark.parametrize("math_rows", [32, 64, 96, 256])
def test_math_attention_equals_the_exact_attention_pad_keys_masked_and_any_block_size(
    dev, monkeypatch, grid, ladder, math_rows
):
    """24 / 80 / 16 real patches in a 64 / 128 / 64 bucket: padding keys are masked, blocks of 32 / 64 / 96 (does not divide 128) / 256 rows."""
    flash, pv, state, _ = run(dev, monkeypatch, grid, ladder=ladder)
    math, _, _, ops = run(dev, monkeypatch, grid, ladder=ladder, ATTENTION="math", MATH_ROWS=math_rows)
    rows = 128 if sum(t * h * w for t, h, w in grid) > 64 else 64
    assert MATH_CORE <= ops and "sdpa" not in ops and ("concat" in ops) == (math_rows < rows)
    assert (
        pcc(math, flash) > 0.999
    )  # two exact softmaxes: only fp32 / bf16 rounding-tie noise, amplified by the x4 attention weights over two blocks
    ref = VisionTowerReference(state, TINY).forward(pv, torch.tensor(grid))
    assert pcc(math, ref) > 0.98


@pytest.mark.parametrize("math_rows", [32, 96, 256])
def test_the_attention_op_alone_is_exact_with_padding_rows(dev, monkeypatch, math_rows):
    """block 0's attention (qkv, rotary, attention, proj) on 24 patches padded to 32 rows, flash against math, no tower noise on top."""
    monkeypatch.setenv("QWEN4_VISION_MATH_ROWS", str(math_rows))
    enc, _ = encoder(dev, TINY, (64,), attn=4.0)
    grid = torch.tensor([[1, 4, 6]])
    normed = torch.randn(24, TINY.hidden_size, generator=torch.Generator().manual_seed(3))
    flash = enc.tower.run_attention(0, normed, grid)
    monkeypatch.setattr(tower_module, "ATTENTION", "math")
    _, rec = dev
    rec.calls.clear()
    math = enc.tower.run_attention(0, normed, grid)
    assert MATH_CORE <= set(rec.calls) and "sdpa" not in rec.calls and ("concat" in rec.calls) == (math_rows < 32)
    assert pcc(math, flash) > 0.99995


def test_math_attention_falls_back_to_flash_for_two_segments_and_for_rows_above_the_cap(dev, monkeypatch):
    two = [[1, 4, 4], [1, 4, 6]]  # two attention segments: the mask is one real window only
    flash, _, _, _ = run(dev, monkeypatch, two)
    math, _, _, ops = run(dev, monkeypatch, two, ATTENTION="math")
    assert "sdpa" in ops and not ops & MATH_OPS and torch.equal(flash, math)
    one = [[1, 4, 6]]  # 128-row bucket above MATH_MAX_ROWS 64: flash
    _, _, _, ops = run(dev, monkeypatch, [[1, 8, 10]], ladder=(128,), ATTENTION="math", MATH_MAX_ROWS=64)
    assert "sdpa" in ops and not ops & MATH_OPS
    _, _, _, ops = run(dev, monkeypatch, one, ladder=(64,), ATTENTION="math", MATH_MAX_ROWS=64)  # 64 rows: math
    assert MATH_CORE <= ops


def test_the_fp32_residual_stream_stays_fp32_between_the_adds_and_the_features_are_bf16(dev, monkeypatch):
    grid = [[1, 4, 6]]
    monkeypatch.setenv("QWEN4_VISION_RESIDUAL", "fp32")
    enc, state = encoder(dev, TINY, (64,))
    pv = pixels(TINY, grid)
    out = enc.tower.run_image(pv, torch.tensor(grid), rows=64, trace=True)
    assert out.trace["embed"].dtype == "fp32" and all(b.dtype == "fp32" for b in out.trace["blocks"])
    feats = enc.tower.features_to_torch(out)
    assert out.features.dtype == "bf16" and feats.shape == (
        24 // 4,
        32,
    )  # the merger's LayerNorm normalises into BF16 again
    monkeypatch.setenv("QWEN4_VISION_RESIDUAL", "bf16")
    enc, _ = encoder(dev, TINY, (64,))
    out = enc.tower.run_image(pv, torch.tensor(grid), rows=64, trace=True)
    assert out.trace["embed"].dtype == "bf16" and all(b.dtype == "bf16" for b in out.trace["blocks"])


@pytest.mark.parametrize("attention", ["flash", "math"])
def test_the_fp32_residual_tracks_the_fp32_host_tower_at_least_as_well_as_the_bf16_one(dev, monkeypatch, attention):
    grid = [[1, 4, 6], [1, 6, 4]] if attention == "flash" else [[1, 6, 6]]
    ref = None
    scores = {}
    for res in ("bf16", "fp32"):
        got, pv, state, _ = run(dev, monkeypatch, grid, ladder=(64, 128), attn=1.0, RESIDUAL=res, ATTENTION=attention)
        ref = VisionTowerReference(state, TINY).forward(pv, torch.tensor(grid))
        scores[res] = pcc(got, ref)
    assert scores["fp32"] > 0.9995 and scores["fp32"] >= scores["bf16"] - 1e-6


def test_bad_lever_values_are_refused(dev, monkeypatch, expect_error):
    for name, value, match in (
        ("ATTENTION", "fast", "QWEN4_VISION_ATTENTION"),
        ("RESIDUAL", "fp16", "QWEN4_VISION_RESIDUAL"),
        ("MATH_ROWS", "100", "multiple of 32"),
        ("MATH_ROWS", "0", "multiple of 32"),
    ):
        monkeypatch.setenv(f"QWEN4_VISION_{name}", value)
        with expect_error(ValueError, match=match):
            encoder(dev, TINY, (64,))
        monkeypatch.delenv(f"QWEN4_VISION_{name}")


def test_the_evidence_line_carries_the_attention_and_residual_tags(dev, monkeypatch, caplog):
    state = state_of(TINY)

    class Ck:
        def __init__(self, root):
            pass

        def names_with_prefix(self, p):
            return ["model.visual." + k for k in state]

        def tensor(self, n):
            return state[n[len("model.visual.") :]]

    monkeypatch.setattr(VD, "Qwen4Checkpoint", Ck)
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import persist_guard as pg

    monkeypatch.setattr(pg, "dram_bytes", lambda mesh: 0)
    monkeypatch.setattr(pg, "l1_small_bytes", lambda mesh: 0)
    mesh, _ = dev
    for env, tag in (
        ({}, "linears HiFi4, attention flash, residual fp32"),
        ({"FIDELITY": "HiFi2", "RESIDUAL": "bf16"}, "linears HiFi2, attention flash, residual bf16"),
        ({"ATTENTION": "math"}, "linears HiFi4, attention math, residual fp32"),
    ):
        for k, v in env.items():
            monkeypatch.setenv(f"QWEN4_VISION_{k}", v)
        caplog.clear()
        with caplog.at_level("INFO", logger="vllm.qwen4.vision_device"):
            VD.DeviceVisionEncoder.load(mesh, "snapshot", ladder=(64,), config=TINY)
        (line,) = [r.getMessage() for r in caplog.records if r.name == "vllm.qwen4.vision_device"]
        assert line.endswith(tag), line
        for k in env:
            monkeypatch.delenv(f"QWEN4_VISION_{k}")
