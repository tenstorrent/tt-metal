# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Probe power-of-two reconstruction with unchanged reduction and FP32 Horner operations."""

import argparse
import shutil
from pathlib import Path

import torch

import ttnn

from . import attention_prefill, layer
from .test_attention_exponential import compare
from .test_attention_poly import raw_exp


def scale_header(path, mode):
    dst = Path.cwd() / f"power-{mode}"
    shutil.copytree(path, dst)
    exp = dst / "attention_exp.hpp"
    code = exp.read_text()
    body = code.index("    constexpr std::uint32_t body =")
    vector = code.index("    auto vector = ", body)
    start = code.index("        TTI_SFPEXEXP(", vector)
    stop = code.index("    };", start)
    bias = """        // Construct the biased exponent of an exact scale.
        TTI_SFPIADD(127, p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_LT0);
        TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
        TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
        TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
"""
    insert = """        TTI_SFPSETEXP(0, p_sfpu::LCONST_1, p_sfpu::LREG3, 0);
"""
    tail = """        TTI_SFPMUL(p_sfpu::LREG3, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
        TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);
"""
    steps = code[vector:start]
    if mode == "late":
        steps += bias + insert
    elif mode == "early":
        # Clamp the reduced argument as well as scale on saturation.
        # It can overflow the polynomial on adversarial inputs.
        x = steps.index("        // INT32_TO_SM32")
        y = steps.index("        // LREG0 = y", x)
        z = steps.index("        // LREG0 = r")
        steps = steps[:z] + steps[x:y] + bias + steps[z:x] + insert + steps[y:]
    else:
        raise ValueError(mode)
    steps += tail
    assert steps.count("TTI_") == 21
    exp.write_text(code[:body] + "    constexpr std::uint32_t body = 21;\n" + steps + code[stop:])
    return dst


def edges(mesh, variants):
    # Test the normal/subnormal transition densely. Bucket boundaries
    # include adjacent representable numbers and the SMAG16 limit.
    centers = (torch.arange(128).double() + 0.5) * -torch.log(torch.tensor(2.0, dtype=torch.double))
    offsets = torch.arange(-64, 64, dtype=torch.int32)
    windows = (centers.float().view(torch.int32)[:, None] + offsets).flatten().view(torch.float32)
    values = torch.cat(
        [
            torch.linspace(-87, -88, 128 * 1024),
            windows,
            -torch.logspace(0, 37, 32 * 1024),
            torch.linspace(0, -87.35, 224 * 1024),
        ]
    )
    assert values.numel() == 400 * 1024
    x = values.view(10, 40, 32, 32).transpose(1, 2).reshape(320, 1280)
    src = layer.upload(mesh, x, dtype=ttnn.float32)
    dummy = [layer.upload(mesh, torch.zeros(32, 32)) for _ in range(4)]
    baseline = None
    failures = []
    for key, path in variants.items():
        attention_prefill.KERNELS = Path.cwd() / f"{path.name}-raw"
        assert attention_prefill.KERNELS.is_dir()
        dest = layer.upload(mesh, torch.full((416, 1024), float("nan")), dtype=ttnn.float32)
        attention_prefill.run(mesh, src, dest, dummy[:2], *dummy[2:], 512)
        for rank, dev in enumerate(ttnn.get_device_tensors(dest)):
            output = ttnn.to_torch(dev).reshape(13, 32, 32, 32).transpose(1, 2).reshape(-1)[: len(values)]
            if baseline is None:
                assert torch.isfinite(output).all()
                baseline = output.clone()
            changed = (output.view(torch.int32) != baseline.view(torch.int32)).nonzero().flatten()
            if len(changed):
                i = int(changed[0])
                failures.append((key, rank, len(changed), float(values[i]), float(output[i]), float(baseline[i])))
            print("Raw edge changes", key, rank, len(changed), flush=True)
    assert not failures, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--modes", choices=["late", "early"], nargs="+", default=["late", "early"])
    options = parser.parse_args()
    torch.manual_seed(1546)
    torch.set_num_threads(4)
    original = attention_prefill.KERNELS
    variants = {"original": original, **{mode: scale_header(original, mode) for mode in options.modes}}
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        raw_exp(mesh, variants)
        edges(mesh, variants)
        compare(mesh, [*variants.items(), ("repeat", original)], options.reps)
    finally:
        attention_prefill.KERNELS = original
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
