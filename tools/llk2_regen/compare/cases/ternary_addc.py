# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Kernel-level cases for k:ternary_ternary_addc_ops_fpu_rowbcast_b6937275: the real ttnn.addcmul (TernaryDeviceOperation,
TTT, ROW_BCAST of the third operand, bf16 everywhere, DRAM interleaved), the DiT's `spatial = ttnn.addcmul(spatial,
spatial_ff, spatial_gate_ff)` (models/tt_dit/blocks/transformer_block_opt.py).

Usage: compare.py kernel --case tools/llk2_regen/compare/cases/ternary_addc.py:<case> --out r.json
       timing.py kernel --case tools/llk2_regen/compare/cases/ternary_addc.py:traced_full --out t.json

Cases (a, b: [1, 1, rows, 2560] activation; c: [1, 1, 1, 2560], the gate row; value 1.0 unless named):
  traced_full     rows 16384 (the traced per-device shape, 40960 output tiles)
  traced_r512     rows 512 (same variant id: the program hash keeps only H == 1 and the volume)
  ragged_r96      rows 96, width 2560: 240 tiles, not a multiple of the core count (uneven split)
  value_half      rows 512, value 0.5 (a run-time scalar_arg other than 1.0)
  value_odd       rows 256, value -1.3 (not representable in bf16: the FP32 bits reach the SFPU)
  specials        rows 512, 0.5% specials in a, b and c (+-0, +-inf, +-max, denormals, nan)
  gate_wide       rows 256, gate std 4 (larger products, more rounding ties)
  neg_value       rows 512; side B (TT_LLK2=1) launches with value 1.0078125 (the next bf16 above 1.0): must fail
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ttnn  # noqa: E402

from cmp_inputs import generate  # noqa: E402

W = 2560
SPECIALS = {"fraction": 0.005, "values": ["nan", "inf", "-inf", "zero", "-zero", "denorm", "max", "-max"]}


def _dev(t, device):
    return ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _addcmul(device, seed, rows, value=1.0, special=None, gate_std=1.0, neg_env=None):
    sa = {"shape": [1, 1, rows, W], "dist": "activation"}
    sb = {"shape": [1, 1, rows, W], "dist": "activation"}
    sc = {"shape": [1, 1, 1, W], "dist": "normal", "params": {"std": gate_std}}
    if special:
        sa["special"] = sb["special"] = sc["special"] = special
    a = _dev(generate(sa, seed, 0), device)
    b = _dev(generate(sb, seed, 1), device)
    c = _dev(generate(sc, seed, 2), device)

    def launch():
        v = value
        if neg_env and os.environ.get(neg_env) == "1":
            v = 1.0078125
        if v == 1.0:
            return ttnn.addcmul(a, b, c)  # the DiT's call: value defaults to 1.0
        return ttnn.addcmul(a, b, c, value=v)

    def run():
        out = launch()
        t = ttnn.to_torch(out)
        ttnn.deallocate(out)
        return t

    return {
        "run": run,
        "launch": launch,
        "meta": {
            "op": "TernaryDeviceOperation",
            "kernel": "k:ternary_ternary_addc_ops_fpu_rowbcast_b6937275",
            "shapes": [[1, 1, rows, W], [1, 1, rows, W], [1, 1, 1, W]],
            "dtypes": ["bfloat16"] * 3,
            "value": value,
            "special": special,
            "gate_std": gate_std,
            "neg_env": neg_env,
        },
    }


def traced_full(device, seed):
    return _addcmul(device, seed, 16384)


def traced_r512(device, seed):
    return _addcmul(device, seed, 512)


def ragged_r96(device, seed):
    return _addcmul(device, seed, 96)


def value_half(device, seed):
    return _addcmul(device, seed, 512, value=0.5)


def value_odd(device, seed):
    return _addcmul(device, seed, 256, value=-1.3)


def specials(device, seed):
    return _addcmul(device, seed, 512, special=SPECIALS)


def gate_wide(device, seed):
    return _addcmul(device, seed, 256, gate_std=4.0)


def neg_value(device, seed):
    return _addcmul(device, seed, 512, neg_env="TA_NEG_VALUE")
