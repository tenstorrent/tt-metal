# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolate SDPA stage times at the last T1024 chunk.

This is a synthetic timing probe, separate from the model and its accuracy
tests. Every skipped stage deliberately changes the answer. Only the baseline
and the spare-register fill calibration compute meaningful results.
"""

import argparse
import shutil
from pathlib import Path

CUTS = (
    "resident",
    "drain",
    "empty",
    "fill",
    "no_qk",
    "no_pv",
    "no_exp",
    "no_scale",
    "no_max",
    "no_sum_packs",
    "no_numerator",
    "no_factor",
)


def omit(source, first, following, replacement=""):
    a = source.index(first)
    b = source.index(following, a + len(first))
    return source[:a] + replacement + source[b:]


def specialize(original, target, cut):
    """Create a private kernel tree in the device job for each timing experiment."""
    if cut not in CUTS:
        raise ValueError(cut)
    shutil.copytree(original, target)
    path = target / "attention_prefill_fused.hpp"
    source = path.read_text().replace(
        '#include "attention_prefill_overlap.hpp"', (target / "attention_prefill_overlap.hpp").read_text()
    )
    if cut in ("resident", "empty"):
        # Both ping-pong slots have already been filled by the first two
        # pages of each lane. Keep their contents for the remaining full pages.
        reader = target / "attention_prefill_reader.cpp"
        data = reader.read_text()
        issue = data.index("            for (uint32_t j", data.index("const auto vb = get_write_ptr(6);"))
        done = data.index("            // Zero uninitialized V", issue)
        reader.write_text(
            data[:issue]
            + """
            if (page < lane + 2*n || page * 128 + 128 > first + 1) {
"""
            + data[issue:done]
            + """
            }
"""
            + data[done:]
        )
    if cut in ("drain", "empty"):
        # Keep a valid first page and all terminal masked pages. Drain an
        # even number of later full pages so the writer and compute still
        # agree on the state bank for each child's partial result.
        compute = target / "attention_prefill_compute.cpp"
        data = compute.read_text()
        start = data.index("                score_page<")
        compute.write_text(
            data[:start]
            + """
                const uint32_t complete = (first + 1) / 128;
                const uint32_t later = (complete - 1 - lane) / n;
                if (!initial && page <= lane + (later & ~1u) * n) {
                    cb_wait_front(k, 16);
                    cb_wait_front(v, 16);
                    cb_pop_front(k, 16);
                    cb_pop_front(v, 16);
                    continue;
                }
"""
            + data[start:]
        )
    if cut in ("fill", "no_qk", "no_pv", "no_exp", "no_max", "no_factor"):
        source = '#include "api/compute/eltwise_unary/fill.h"\n' + source
    if cut == "no_qk":
        # Zero accumulation is already necessary for the two halves.
        # Omit only the two FPU issue sites and keep both handshakes.
        assert source.count("matmul_block_k<true>(q, k,") == 2
        source = "".join(line for line in source.splitlines(keepends=True) if "matmul_block_k<true>(q, k," not in line)
    if cut == "no_pv":
        # Preserve release and pack counts. Clear each product with a
        # bounded replacement whose cost is measured separately.
        args, following = "scores, v", "        if (!initial) {"
        source = omit(
            source,
            f"        matmul_block_init<true>({args},",
            following,
            """
        tile_regs_acquire();
        fill_tile_init();
        for (uint32_t j = 0; j < 4; ++j) {
            fill_tile(j, 0.0f);
        }
""",
        )
    if cut == "fill":
        start = source.index("        binary_max_tile_init();")
        source = (
            source[:start]
            + """
        fill_tile_init();
        for (uint32_t j = 0; j < 4; ++j) {
            fill_tile(peak, 1.0f);
        }
"""
            + source[start:]
        )
    if cut == "no_exp":
        # The raw centered scores are sufficient for a timing-only
        # exercise. Keep both packs and all handshakes unchanged.
        source = omit(
            source,
            "        exp_packthread_tile_init<",
            "        PACK(TTI_STALLWAIT(p_stall::STALL_PACK",
        )
    if cut in ("no_max", "no_scale"):
        peak = target / "attention_max.hpp"
        body = peak.read_text()
        if cut == "no_max":
            body = omit(
                body,
                "        cascade_page_max_step<true, src>",
                "        if (!initial) {",
                """
        TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
        TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);
""",
            )
        else:
            assert body.count("cascade_page_center<p_sfpu::") == 2
            body = "".join(
                line for line in body.splitlines(keepends=True) if "cascade_page_center<p_sfpu::" not in line
            )
        peak.write_text(body)
    if cut == "no_factor":
        source = omit(
            source,
            "            sub_binary_tile_init();",
            "        }",
            """
            fill_tile_init();
            fill_tile(prev, 1.0f);
""",
        )
    if cut == "no_sum_packs":
        source = omit(
            source,
            "        PACK((llk_pack_reconfig_l1_acc(1)));",
            "        PACK((llk_pack_relu_config(ReluConfig::none())));",
        )
    if cut == "no_numerator":
        source = omit(source, "            for (uint32_t j = 0; j < 4; j += 2)", "            // Slots")
    path.write_text(source)
    return target


def main():
    import torch

    import ttnn

    from . import attention_prefill, layer
    from .test_attention_prefill import measure, metadata, sdpa

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cuts", nargs="+", choices=CUTS, default=CUTS)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--prefix", type=int, default=1047552)
    args = p.parse_args()
    length = 1024
    if not (32768 <= args.prefix <= 1048576 - length and args.prefix % 128 == 0 and args.reps >= 1):
        p.error("Use a page-aligned prefix in [32768,1047552] and a positive number of repetitions")
    torch.set_num_threads(4)
    torch.manual_seed(316)
    original = attention_prefill.KERNELS
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=16000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        total = args.prefix + length
        pages = total // 128
        prior = torch.randn(2, total, 128, dtype=torch.bfloat16)
        table = torch.zeros(16, 8192, dtype=torch.int32)
        order = torch.randperm(pages)
        table[0, :pages] = order
        cache = [layer.upload(mesh, z.view(pages, 128, 128)[order.argsort()]) for z in prior]
        block_table = metadata(mesh, table)
        pos = torch.full((1, 32), -1, dtype=torch.int32)
        pos[0, :2] = torch.tensor([11, args.prefix])
        meta = metadata(mesh, pos)
        qkv = torch.randn(length, 1280, dtype=torch.bfloat16)
        uploaded = layer.upload(mesh, qkv)
        out = layer.upload(mesh, torch.full((length, 1024), float("nan")))
        prior[:, args.prefix :] = qkv[:, 1024:].view(length, 2, 128).transpose(0, 1)
        rows = torch.linspace(0, length - 1, 4).round().long()
        expected = sdpa(qkv, prior, args.prefix, rows)

        def step():
            attention_prefill.run(mesh, uploaded, out, cache, meta, block_table, length)

        reference = None
        for cut in ("baseline", *args.cuts, "repeat"):
            print(f"Timing only {cut}, prior={args.prefix} length={length}", flush=True)
            full = cut in ("baseline", "repeat")
            attention_prefill.KERNELS = (
                original if full else specialize(original, Path.cwd() / f"sdpa-probe-{cut}", cut)
            )
            measure(mesh, step, args.reps)
            if full or cut == "fill":
                for target in ttnn.get_device_tensors(out):
                    result = ttnn.to_torch(target).view(length, 1024)
                    assert torch.isfinite(result).all()
                    layer.check(result[rows], expected)
                    if reference is None:
                        reference = result.clone()
                    else:
                        assert torch.equal(result, reference)
    finally:
        attention_prefill.KERNELS = original
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
