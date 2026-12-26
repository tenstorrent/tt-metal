# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Separate full-page correction study with exact exp(0) for every head and row."""

import argparse
import os
import re
import shutil
from pathlib import Path

from .test_attention_exponential import direct_pack


def corrected(original, mode):
    if mode == "control":
        directory = Path.cwd() / "sdpa-unity-control"
        shutil.copytree(original, directory)
    else:
        directory = direct_pack(original, mode)
    found = 0
    for name in ("attention_prefill_overlap.hpp", "attention_prefill_fused.hpp"):
        path = directory / name
        data, count = re.subn(
            r"exp_tile_init<false>\(\);\s*MATH\(\(exp_tile_first_column<false, 0x3F80>\((prev|4)\)\)\);",
            r"""exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative>();
                exp_tile<false, false, InputClamping::ClampToNegative, 8>(\1, VectorMode::C);""",
            path.read_text(),
        )
        if count:
            path.write_text(data)
        found += count
    assert found == 1
    return directory


def main():
    import torch
    import torch.nn.functional as F

    import ttnn

    from . import attention_prefill, layer
    from .test_attention import pack_weights
    from .test_attention_exponential import compare
    from .test_attention_poly import sample
    from .test_attention_prefill import test

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=None,
        choices=["late", "group", "add", "delta", "early", "combined", "fixed", "fixed_early", "indexed_once"],
    )
    parser.add_argument("--legacy", action="store_true", help="Keep exp(0) exactly equal to the prior LLK")
    parser.add_argument("--reps", type=int, default=1)
    args = parser.parse_args()
    # Keep the original control for these historical generated kernels.
    os.environ.update(CASCADE_FIXED_PEAK="0", CASCADE_UNITY="0")
    torch.manual_seed(8336)
    torch.set_num_threads(4)
    original = attention_prefill.KERNELS
    legacy = ["indexed_once", "fixed", "fixed_early"]
    modes = args.modes or (legacy if args.legacy else ["group", "delta", "combined"])
    if any((mode in legacy) != args.legacy for mode in modes):
        parser.error("Do not mix corrected and original exponential controls")
    if args.legacy:
        variants = {"control": original, **{name: direct_pack(original, name) for name in modes}}
    else:
        variants = {name: corrected(original, name) for name in ["control", *modes]}
    control = variants["control"]
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=16000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        hidden = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)["hidden"]
        weights = layer.Weights()
        changed = 0
        for index in (5, 12, 19, 26, 33, 42):
            print("Projected rows", index, flush=True)
            gamma, w = weights.layer(index)
            up, _ = pack_weights(w)
            normalized = F.rms_norm(hidden[index], (2688,), gamma.float(), eps=1e-5)
            projected = (normalized @ up.float()).bfloat16()
            shuffle = torch.cat([torch.randperm(128) for _ in range(64)])
            qkv = projected[:, shuffle, :]
            kv = qkv[:, :, 1024:].reshape(4, -1, 2, 128).permute(2, 0, 1, 3).contiguous()
            counts = sample(mesh, {"original": original, "control": control}, qkv[:, -1024:], kv, 0)
            changed += counts["control"]
            counts = sample(mesh, variants, qkv[:, -1024:], kv, 0)
            assert not any(counts.values()), counts
        print("Control changes", changed, "out of", 6 * 4 * 1024 * 1024, flush=True)
        for name, path in variants.items():
            print("Split and tail exactness", name, flush=True)
            attention_prefill.KERNELS = path
            torch.manual_seed(614)
            for prefix, length in ((127, 128), (127, 1024), (4096, 1024), (32768, 1024)):
                test(mesh, prefix, length, 0)
            for n in (17, 65, 95, 127):
                test(mesh, 4096, n, 0, tail=(n, 1))
        torch.manual_seed(1546)
        compare(mesh, [*variants.items(), ("repeat", control)], args.reps)
    finally:
        attention_prefill.KERNELS = original
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
