# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exact packing-thread exponential and replay experiments on centered QK."""

import argparse
import os
import shutil
from pathlib import Path


def specialized_llk(nonpositive):
    # Derive the test kernel directly from the pinned Blackhole
    # implementation. The model never modifies or replaces a platform file.
    root = Path(os.environ["TT_METAL_HOME"])
    source = (root / "tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_exp.h").read_text()
    a = source.index("    _sfpu_exp_fp32_load_imm32_", source.index("inline void _sfpu_exp_fp32_accurate_tti_("))
    init = source[a : source.index("    // Instructions", a)]
    body = source[source.index("        // LREG1 = a;", a) : source.index("    // The first vector", a)]
    body = body[: body.index("        if constexpr")] + body[body.index("        TTI_SFPMUL(") :]
    body = body.replace("    };\n    auto tail = [] {\n", "")
    if nonpositive:
        # For finite input a<=0, i=round(a/ln2) <=0. When i is
        # strictly negative, e<=255+i<255. At i==0 the polynomial
        # is bounded on [-ln2/2,0] so e<255 too. Retain underflow.
        body = body[: body.index("        TTI_SFPMULI(")] + body[body.index("        TTI_SFPEXEXP(") :]
        body = body[: body.index("        TTI_SFPIADD(\n")] + body[body.index("        TTI_SFPMOV(") :]
    count = 22 if nonpositive else 24
    assert body.count("TTI_") == count and body.count("};") == 1
    return (
        "#ifdef TRISC_PACK\nnamespace ckernel::sfpu {\n"
        + "inline void pack_exp_four() {\n"
        + init
        + "    auto vector = [] {\n"
        + body
        + f"    load_replay_buf<Exec>(0, {count}, vector);\n"
        + "    for (uint32_t i = 1; i < 128; ++i) {\n"
        + f"        TTI_REPLAY(0, {count}, 0, 0);\n"
        + "    }\n}\n}\n#endif\n"
    )


def variant(original, target, kind):
    shutil.copytree(original, target)
    path = target / "attention_prefill_overlap.hpp"
    data = path.read_text()
    if kind.startswith("rowmax"):
        a = data.index("        binary_max_tile_init();")
        b = data.index("        if (!initial) {", data.index("        ckernel::cascade_center_scale", a))
        data = (
            '#include "attention_max.hpp"\n'
            + data[:a]
            + """
        if (!initial) {
            reconfig_data_format_srca(state);
            copy_init(state);
            copy_tile(state, h, prev);
        }
        binary_max_tile_init();
        ckernel::cascade_page_max<scale>(curr, peak, initial);
"""
            + data[b:]
        )
        if kind == "rowmax":
            path.write_text(data)
            return target
        kind = kind.split("_")[1]
    start = data.index("        for (uint32_t", data.index("        exp_packthread_tile_init<"))
    end = data.index("        PACK(TTI_STALLWAIT", start)
    if kind == "fourtile":
        data = (
            data[:start]
            + "        exp_packthread_tile<false, false, InputClamping::ClampToNegative, 128, true>(curr, VectorMode::None);\n"
            + data[end:]
        )
    else:
        assert kind in ("replay", "centered")
        data = (
            specialized_llk(kind == "centered")
            + data[:start]
            + "        PACK((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, DST_ACCUM_MODE, pack_exp_four, curr, VectorMode::None)));\n"
            + data[end:]
        )
    path.write_text(data)
    return target


def main():
    import torch

    import ttnn

    from . import attention_prefill, layer
    from .test_attention_prefill import measure, metadata, sdpa

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument(
        "--cuts",
        nargs="+",
        default=["fourtile", "replay", "centered"],
        choices=("fourtile", "replay", "centered", "rowmax", "rowmax_fourtile", "rowmax_replay", "rowmax_centered"),
    )
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(1546)
    original = attention_prefill.KERNELS
    variants = {k: variant(original, Path.cwd() / f"sdpa-exp-{k}", k) for k in args.cuts}
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=16000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        total = 1048576
        pages = total // 128
        prior = torch.randn(2, total, 128, dtype=torch.bfloat16)
        order = torch.randperm(pages)
        table = torch.zeros(16, pages, dtype=torch.int32)
        table[0] = order
        cache = [layer.upload(mesh, z.view(pages, 128, 128)[order.argsort()]) for z in prior]
        block_table = metadata(mesh, table)
        for prefix, length, gain in (
            (32768, 128, 1.0),
            (32768, 1024, 1.0),
            (131072, 1024, 1.0),
            (total - 1024, 1024, 1.0),
            (4096, 128, 40.0),
            (4096, 1024, 32000.0),
        ):
            pos = torch.full((1, 32), -1, dtype=torch.int32)
            pos[0, :2] = torch.tensor([11, prefix])
            meta = metadata(mesh, pos)
            qkv = torch.randn(length, 1280, dtype=torch.bfloat16)
            qkv[:, :1024] *= gain
            uploaded = layer.upload(mesh, qkv)
            out = layer.upload(mesh, torch.full((length, 1024), float("nan")))
            prior[:, prefix : prefix + length] = qkv[:, 1024:].view(length, 2, 128).transpose(0, 1)
            rows = torch.linspace(0, length - 1, 8).round().long()
            if gain == 1:
                expected = sdpa(qkv, prior[:, : prefix + length], prefix, rows)

            def step():
                attention_prefill.run(mesh, uploaded, out, cache, meta, block_table, length)

            reference = None
            for label, path in (("base", original), *variants.items(), ("repeat", original)):
                print(f"Exp {label} prefix={prefix} length={length} gain={gain}", flush=True)
                attention_prefill.KERNELS = path
                measure(mesh, step, args.reps if gain == 1 else 0)
                for target in ttnn.get_device_tensors(out):
                    result = ttnn.to_torch(target).view(length, 1024)
                    assert torch.isfinite(result).all()
                    if reference is None:
                        reference = result.clone()
                        if gain == 1:
                            layer.check(result[rows], expected)
                    else:
                        assert torch.equal(result.view(torch.int16), reference.view(torch.int16))
                print("All four ranks exact", flush=True)
    finally:
        attention_prefill.KERNELS = original
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
