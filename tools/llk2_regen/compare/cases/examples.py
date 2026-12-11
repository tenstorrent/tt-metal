# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Kernel-level case files for compare.py kernel and timing.py kernel: real ttnn ops on seeded inputs.

Usage: compare.py kernel --case tools/llk2_regen/compare/cases/examples.py:matmul_fidelity --out r.json
       timing.py kernel --case tools/llk2_regen/compare/cases/examples.py:matmul --out t.json

A case is FUNC(device, seed) -> {"run": fn() -> torch output(s), "launch": fn() -> device tensor (enqueue only, for
timing), "meta": {...}, "close": fn() (optional)}. The op must read its 2.0 switch from the environment when it
launches (contracts: stored in operation_attributes), so the harness can flip it between A and B in one process.

matmul_fidelity reads REGEN_DEMO_FIDELITY (default HiFi4) at launch: a stand-in switch for demonstrating the kernel
level before the real TT_LLK2 switch exists (compare.py kernel --switch REGEN_DEMO_FIDELITY --b-env
REGEN_DEMO_FIDELITY=HiFi2 ...). The other cases are Wan-sized per-device ops used for the timing noise band.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ttnn  # noqa: E402

from cmp_inputs import generate  # noqa: E402


def _dev(t, device, dtype=ttnn.bfloat16):
    return ttnn.from_torch(
        t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _ckc(fidelity="HiFi2", fp32=True, l1_acc=True, approx=False):
    # WormholeComputeKernelConfig is the compute config type for Blackhole too
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=getattr(ttnn.MathFidelity, fidelity),
        math_approx_mode=approx,
        fp32_dest_acc_en=fp32,
        packer_l1_acc=l1_acc,
    )


def _case(launch, meta):
    def run():
        out = launch()
        t = ttnn.to_torch(out)
        ttnn.deallocate(out)
        return t

    return {"run": run, "launch": launch, "meta": meta}


def matmul_fidelity(device, seed, m=512, k=1024, n=512):
    a = _dev(generate({"shape": [1, 1, m, k], "dist": "activation"}, seed, 0), device)
    b = _dev(generate({"shape": [1, 1, k, n], "dist": "weight", "params": {"std": k**-0.5}}, seed, 1), device)

    def launch():
        fid = os.environ.get("REGEN_DEMO_FIDELITY", "HiFi4")
        return ttnn.matmul(a, b, compute_kernel_config=_ckc(fid, fp32=True, l1_acc=False))

    return _case(
        launch,
        {
            "op": "MatmulDeviceOperation",
            "shapes": [[1, 1, m, k], [1, 1, k, n]],
            "dtypes": ["bfloat16", "bfloat16"],
            "switch": "REGEN_DEMO_FIDELITY (HiFi4 default)",
        },
    )


def matmul(device, seed, m=4096, k=5120, n=2560):
    a = _dev(generate({"shape": [1, 1, m, k], "dist": "activation"}, seed, 0), device)
    b = _dev(generate({"shape": [1, 1, k, n], "dist": "weight", "params": {"std": k**-0.5}}, seed, 1), device)
    ck = _ckc("HiFi2", fp32=True, l1_acc=True)
    return _case(
        lambda: ttnn.matmul(a, b, compute_kernel_config=ck),
        {"op": "MatmulDeviceOperation", "shapes": [[1, 1, m, k], [1, 1, k, n]], "fidelity": "HiFi2"},
    )


def sdpa(device, seed, heads=10, s=8192, d=128):
    q, k, v = (_dev(generate({"shape": [1, heads, s, d], "dist": "activation"}, seed, i), device) for i in range(3))
    g = device.compute_with_storage_grid_size()
    pc = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=g, q_chunk_size=256, k_chunk_size=512, exp_approx_mode=False
    )
    ck = _ckc("HiFi2", fp32=False, l1_acc=False)
    return _case(
        lambda: ttnn.transformer.scaled_dot_product_attention(
            q, k, v, is_causal=False, program_config=pc, compute_kernel_config=ck
        ),
        {"op": "SDPAOperation", "shapes": [[1, heads, s, d]] * 3, "q_chunk": 256, "k_chunk": 512},
    )


def add(device, seed, m=4096, n=5120):
    a = _dev(generate({"shape": [1, 1, m, n], "dist": "activation"}, seed, 0), device)
    b = _dev(generate({"shape": [1, 1, m, n], "dist": "activation"}, seed, 1), device)
    return _case(lambda: ttnn.add(a, b), {"op": "BinaryNgDeviceOperation", "shapes": [[1, 1, m, n]] * 2})


def layernorm(device, seed, m=4096, n=5120):
    x = _dev(generate({"shape": [1, 1, m, n], "dist": "activation"}, seed, 0), device)
    ck = _ckc("HiFi4", fp32=True, l1_acc=False)
    return _case(
        lambda: ttnn.layer_norm(x, epsilon=1e-6, compute_kernel_config=ck),
        {"op": "LayerNormDeviceOperation", "shapes": [[1, 1, m, n]]},
    )
