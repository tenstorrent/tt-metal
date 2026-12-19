# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare folded masks with each row of the four-sum dense kernels."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.weights import Checkpoint
from ...serving.launch import CHECKPOINT
from ..decoder.planes import half_weights
from ..decoder.weights import put
from ..packing import output
from ..platform_probe import traced_us
from ..roofline import VISITS
from .local_probe import controller_case, controller_inputs, program, split_input
from .packing import controller_weights


def half_pair(value):
    """Apply store_pair<11,18,4> to a rank's FP32 context."""
    scaled = value * 2**11
    # Round directly from FP32 to six fraction bits; an intervening
    # full half conversion would change inputs near ties.
    mag = scaled.abs()
    bits = mag.view(torch.int32)
    rounded = (bits + 65535 + ((bits >> 17) & 1)) & -131072
    high = torch.copysign(rounded.view(torch.float32).masked_fill(mag < 2**-14, 0), value)
    residual = (value - high * 2**-11) * 2**18
    low = torch.copysign(residual.abs().masked_fill(residual.abs() < 2**-14, 0), residual)
    pair = torch.cat((high, low)).half()
    assert torch.isfinite(pair).all()
    return pair.view(torch.bfloat16).chunk(2)


def half_input(value):
    return torch.cat(half_pair(value[:16])).view(32, 24, 32).transpose(0, 1).contiguous()


def compare(mesh, visit, depth, inputs, weights, expected, widths, *, half=False, merged=None, expand=False):
    bank = put(mesh, weights, tile=True)
    count = 24 if depth == 36 else 72
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([count, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )

    def run(x, *, fold=False, mode="merge", trace=True):
        desc = program(
            x,
            bank,
            out,
            1,
            depth,
            False,
            True,
            True,
            decoder=depth == 24,
            fold=fold,
            gather=mode == "gather",
            half=half,
            expansion=mode if mode in ("bits", "rows") else None,
        )

        def launch():
            ttnn.generic_op([x, bank, out], desc)

        def read():
            return torch.cat([ttnn.to_torch(d).clone() for d in ttnn.get_device_tensors(out)])

        launch()
        data = read()
        us = None
        if trace:
            us = traced_us(mesh, launch, repeats=16)
            after = read()
            if fold:
                active = [base + i for base in (0, 16) for i in range(fold)]
                torch.testing.assert_close(after[:, active], data[:, active], atol=0, rtol=0)
            else:
                torch.testing.assert_close(after, data, atol=0, rtol=0)
        return data, us

    name = "down" if depth == 36 else "WO-half" if half else "WO"
    ref, baseline = run(put(mesh, inputs, tile=True))
    rel = float((ref.double() - expected).norm() / expected.norm())
    print("four sums", visit, name, round(baseline, 2), "relative", rel, flush=True)
    assert ref.shape == expected.shape and rel < 4e-6
    if half:
        result = ref[:, :16] * 2**-27 + ref[:, 16:] * 2**-34
        rel = float((result.double() - merged).norm() / merged.norm())
        print("WO half merged", visit, rel, flush=True)
        assert rel < 1e-5
    for n in widths:
        active = [base + i for base in (0, 16) for i in range(n)]
        for mode in ("merge", "gather", "bits", "rows") if expand else ("merge", "gather"):
            elapsed = None
            for row in range(16):
                # Both terms rotate together. Each micro row appears in
                # every live position, including across the wrap point.
                rotated = [v.unflatten(1, (2, 16)).roll(-row, 2).flatten(1, 2) for v in inputs]
                actual, us = run(put(mesh, rotated, tile=True), fold=n, mode=mode, trace=row == 0)
                if us is not None:
                    elapsed = us
                indices = [base + (i + row) % 16 for base in (0, 16) for i in range(n)]
                torch.testing.assert_close(actual[:, active], ref[:, indices], atol=0, rtol=0)
            print(
                "fold_us",
                visit,
                name,
                n,
                mode,
                round(elapsed, 2),
                "exact",
                n * ref.numel(),
                flush=True,
            )


def check(mesh, visits, widths, half, expand):
    ckpt = Checkpoint(CHECKPOINT)
    golden = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32"
    for visit in visits:
        params = ckpt.layer(VISITS[visit], experts=None)
        saved = torch.load(golden / f"layer_{visit:02}.pt", map_location="cpu", weights_only=True)
        values = (saved["context"].flatten(1) * saved["gate"]).chunk(4, dim=1)
        terms = [split_input(v, 1) for v in values]
        weights = [output(params, rank).bfloat16() for rank in range(4)]
        expected = torch.cat(
            [
                torch.einsum("rk,nkc->nrc", x.transpose(0, 1).reshape(32, 768).double(), w.double())
                for x, w in zip(terms, weights, strict=True)
            ]
        )
        compare(mesh, visit, 24, terms, weights, expected, widths, expand=expand)
        if half:
            # Alternate TP column signs exactly as in configure_output.
            dense = [output(params, rank) * (-1 if rank % 2 else 1) for rank in range(4)]
            terms = [half_input(v) for v in values]
            weights = [half_weights(w, shift=16) for w in dense]
            expected = torch.cat(
                [
                    torch.einsum(
                        "rk,nkc->nrc",
                        x.transpose(0, 1).reshape(32, 768).view(torch.float16).double(),
                        w.view(torch.float16).double(),
                    )
                    for x, w in zip(terms, weights, strict=True)
                ]
            )
            merged = torch.cat(
                [torch.einsum("rk,nkc->nrc", x[:16].double(), w.double()) for x, w in zip(values, dense, strict=True)]
            )
            compare(mesh, visit, 24, terms, weights, expected, widths, half=True, merged=merged, expand=expand)
        if 18 <= visit < 42:
            source, _ = controller_inputs(ckpt, params, saved)
            bank = controller_weights(params).view(4, 576, 32, 32)
            inputs, dense, expected, _ = controller_case(source, bank[:, :288].reshape(4, 8, 1, 1152, 32))
            compare(mesh, visit, 36, inputs, dense, expected[:, 0], widths, expand=expand)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--visits", nargs="+", type=int, default=[18, 23, 41, 0, 47])
    parser.add_argument("--widths", nargs="+", type=int, choices=(1, 2, 3, 4), default=[1])
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--expand", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=33554432)
    try:
        check(device, args.visits, args.widths, args.half, args.expand)
    finally:
        ttnn.close_mesh_device(device)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
