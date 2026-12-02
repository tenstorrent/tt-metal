# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests for the MXFP8 / NVFP4 checkpoint dequantization (models/common/quantized_checkpoint.py).

Synthetic tensors are quantized with a small reference encoder written from the format specs, then
dequantized and compared.
"""

import pytest
import torch

from models.common.quantized_checkpoint import (
    E2M1_VALUES,
    checkpoint_key_for,
    dequant_mxfp8,
    dequant_nvfp4,
    iter_dequantized,
    unpack_e2m1,
)
from models.common.tests.quantized_checkpoint_encoders import pack_low_nibble_first, quantize_mxfp8, quantize_nvfp4


def rel_err(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


# ---- format primitives ----------------------------------------------------------------------------------
def test_unpack_e2m1_table_and_nibble_order():
    packed = torch.tensor([[0x21, 0xF8, 0x7A]], dtype=torch.uint8)
    # 0x21: low 1 (0.5), high 2 (1.0); 0xF8: low 8 (-0), high 15 (-6); 0x7A: low 10 (-1), high 7 (6)
    expected = torch.tensor([[0.5, 1.0, -0.0, -6.0, -1.0, 6.0]])
    assert torch.equal(unpack_e2m1(packed), expected)


def test_e2m1_table_follows_the_format():
    """Every E2M1 code from its bits: sign bit 3, exponent bits 1-2 (bias 1), mantissa bit 0."""
    codes = torch.arange(16)
    sign, e, m = codes >> 3, (codes >> 1) & 3, codes & 1
    magnitude = torch.where(e == 0, m * 0.5, 2.0 ** (e - 1) * (1 + m * 0.5))
    values = unpack_e2m1(pack_low_nibble_first(codes))
    assert torch.equal(values, torch.where(sign == 1, -magnitude, magnitude))
    assert torch.equal(values.signbit(), sign.bool())


def test_mxfp8_exact_on_representable_values():
    torch.manual_seed(0)
    n, k = 4, 64
    fp8 = (torch.randn(n, k) * 100).to(torch.float8_e4m3fn)
    e = torch.randint(127 - 20, 127 + 5, (n, k // 32), dtype=torch.uint8)
    out = dequant_mxfp8(fp8, e)
    expected = fp8.float().view(n, 2, 32) * torch.exp2(e.float() - 127).unsqueeze(-1)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, expected.view(n, k).to(torch.bfloat16))


def test_mxfp8_round_trip():
    torch.manual_seed(1)
    w = (torch.randn(96, 256) * 0.02).to(torch.bfloat16)
    fp8, scale = quantize_mxfp8(w)
    out = dequant_mxfp8(fp8, scale)
    assert out.shape == w.shape and out.dtype == torch.bfloat16
    assert rel_err(out, w) < 0.04  # e4m3 carries 3 mantissa bits
    # a wrong exponent bias would be off by a power of two
    assert abs(out.float().std().item() / w.float().std().item() - 1.0) < 0.02


def test_nvfp4_exact_on_representable_values():
    torch.manual_seed(2)
    n, k = 3, 32
    codes = torch.randint(0, 16, (n, k))
    scale = (torch.rand(n, k // 16) * 400 + 1).to(torch.float8_e4m3fn)
    global_scale = torch.tensor(1234.5)
    out = dequant_nvfp4(pack_low_nibble_first(codes), scale, global_scale)
    values = torch.tensor(E2M1_VALUES)[codes].view(n, 2, 16)
    expected = values * scale.float().unsqueeze(-1) / global_scale
    assert torch.equal(out, expected.view(n, k).to(torch.bfloat16))


def test_nvfp4_round_trip():
    torch.manual_seed(3)
    w = (torch.randn(64, 512) * 0.03).to(torch.bfloat16)
    packed, scale, global_scale = quantize_nvfp4(w)
    out = dequant_nvfp4(packed, scale, global_scale)
    assert out.shape == w.shape and out.dtype == torch.bfloat16
    assert rel_err(out, w) < 0.15  # 4-bit values, 16-element groups
    assert abs(out.float().std().item() / w.float().std().item() - 1.0) < 0.05
    # swapped nibbles must not reproduce the weight
    swapped = ((packed & 0x0F) << 4) | (packed >> 4)
    assert rel_err(dequant_nvfp4(swapped, scale, global_scale), w) > 0.5


@pytest.mark.parametrize(
    "fn, args",
    [
        (dequant_mxfp8, (torch.zeros(2, 64).to(torch.float8_e4m3fn), torch.zeros(2, 3, dtype=torch.uint8))),
        (dequant_mxfp8, (torch.zeros(2, 64), torch.zeros(2, 2, dtype=torch.uint8))),
        (
            dequant_nvfp4,
            (torch.zeros(2, 16, dtype=torch.uint8), torch.zeros(2, 4).to(torch.float8_e4m3fn), torch.tensor(1.0)),
        ),
        (dequant_nvfp4, (torch.zeros(2, 16, dtype=torch.uint8), torch.zeros(2, 2), torch.tensor(1.0))),
    ],
    ids=["mxfp8_scale_shape", "mxfp8_weight_dtype", "nvfp4_scale_shape", "nvfp4_scale_dtype"],
)
def test_dequant_rejects_mismatched_inputs(fn, args, expect_error):
    with expect_error(ValueError, "must be|does not match"):
        fn(*args)


# ---- keys -----------------------------------------------------------------------------------------------
def test_iter_dequantized_passes_plain_tensors_through():
    plain = {"x.weight": torch.randn(2, 2, dtype=torch.bfloat16), "x.bias": torch.randn(2)}
    out = dict(iter_dequantized(plain, plain.__getitem__))
    assert out.keys() == plain.keys() and all(out[k] is plain[k] for k in plain)


def test_iter_dequantized_reads_quantized_weights_under_their_plain_keys():
    """Each quantized weight comes out once, dequantized from its scales, under its plain ``.weight`` key; the scale
    and activation-scale keys are consumed."""
    torch.manual_seed(4)
    q_fp8, q_scale = quantize_mxfp8(torch.randn(64, 64) * 0.02)
    e_packed, e_scale, e_global_scale = quantize_nvfp4(torch.randn(32, 64) * 0.02)
    checkpoint = {
        "q.weight": q_fp8,
        "q.weight_scale_inv": q_scale,
        "e.weight_packed": e_packed,
        "e.weight_scale": e_scale,
        "e.weight_global_scale": e_global_scale,
        "e.input_global_scale": torch.tensor(17.0),
        "norm.weight": torch.ones(64, dtype=torch.bfloat16),
    }
    items = list(iter_dequantized(checkpoint, checkpoint.__getitem__))
    assert sorted(key for key, _ in items) == ["e.weight", "norm.weight", "q.weight"]
    out = dict(items)
    assert torch.equal(out["q.weight"], dequant_mxfp8(q_fp8, q_scale))
    assert torch.equal(out["e.weight"], dequant_nvfp4(e_packed, e_scale, e_global_scale))
    assert out["norm.weight"] is checkpoint["norm.weight"]


def test_checkpoint_key_for_finds_the_stored_key():
    """A plain ``.weight`` name maps to the NVFP4 packed key when only that is stored, else to itself."""
    stored = {"e.weight_packed", "e.weight_scale", "q.weight", "q.weight_scale_inv", "norm.weight"}
    assert checkpoint_key_for("e.weight", stored.__contains__) == "e.weight_packed"
    assert checkpoint_key_for("q.weight", stored.__contains__) == "q.weight"
    assert checkpoint_key_for("norm.weight", stored.__contains__) == "norm.weight"
    assert checkpoint_key_for("missing.weight", stored.__contains__) == "missing.weight"
