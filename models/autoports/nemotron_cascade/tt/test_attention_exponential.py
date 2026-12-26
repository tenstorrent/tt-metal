# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare every output bit of a fused prefill against a compatible ancestor."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path


def comparison_kernels(original, revision, directory=None):
    """Compare only the attention mixer with an earlier compatible snapshot."""
    root = Path(os.environ["TT_METAL_HOME"])
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"], cwd=root, text=True
    ).strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=root, check=True)
    directory = directory or Path.cwd() / "sdpa-baseline"
    shutil.copytree(original, directory)
    names = ["attention_prefill_compute.cpp", "attention_prefill_fused.hpp", "attention_prefill_overlap.hpp"]
    # The first compatible reference predates the specialized max and
    # exponential headers. Recover them as well from later ancestors.
    tree = f"{commit}:models/autoports/nemotron_cascade/tt/kernels"
    known = subprocess.check_output(["git", "ls-tree", "--name-only", tree], cwd=root, text=True).splitlines()
    names.extend(name for name in ("attention_max.hpp", "attention_exp.hpp") if name in known)
    for name in names:
        source = f"{commit}:models/autoports/nemotron_cascade/tt/kernels/{name}"
        (directory / name).write_bytes(subprocess.check_output(["git", "show", source], cwd=root))
    print("Baseline mixer", commit, flush=True)
    return directory


OPTIONS = (
    "direct",
    "sum",
    "late",
    "group",
    "add",
    "delta",
    "early",
    "immediate",
    "combined",
    "fixed",
    "fixed_early",
    "indexed",
    "indexed_once",
)


def inline_delta(target, data):
    # The completed-page peak lives in LREG0 and LREG4. While the prior
    # maximum is still resident, overwrite the previous state with
    # (old - max) * scale using two separate FP32 operations.
    path = target / "attention_max.hpp"
    header = path.read_text()
    before = header.index("            horizontal_reduce_swap();", header.index("// Earlier complete pages"))
    after = header.index("        }", before)
    path.write_text(
        header[:before]
        + """
            TTI_SFPMOV(0, p_sfpu::LREG1, p_sfpu::LREG2, 0);
            TTI_SFPMOV(0, p_sfpu::LREG5, p_sfpu::LREG3, 0);
            horizontal_reduce_swap();
            TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LCONST_neg1, p_sfpu::LREG2, p_sfpu::LREG2, 0);
            TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LCONST_neg1, p_sfpu::LREG3, p_sfpu::LREG3, 0);
            TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
            TTI_SFPMUL(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
            TTI_SFPSTORE(p_sfpu::LREG2, mode, ADDR_MOD_7, dst + DEST_TILE_SIZE_RAW);
            TTI_SFPSTORE(p_sfpu::LREG3, mode, ADDR_MOD_7, dst + DEST_TILE_SIZE_RAW + 4);
"""
        + header[after:]
    )
    before = data.index("        if (!initial) {", data.index("        ckernel::cascade_page_max"))
    after = data.index("        tile_regs_commit();", before)
    return data[:before] + data[after:]


def early_product(data, clear_last):
    # Launch output head zero while PACK exponentiates the last head.
    data = data.replace(
        "namespace cascade_prefill {",
        """namespace cascade_prefill {
constexpr bool early_pv = heads == 4 || heads == 2;
constexpr uint32_t score_batch = (early_pv ? 2 : 4) * heads;""",
    )
    data = data.replace("cb_reserve_back(scores, heads * 4);", "cb_reserve_back(scores, score_batch);")
    data = data.replace("cb_push_back(scores, heads * 4);", "cb_push_back(scores, score_batch);")
    data = data.replace("if (h + 1 < heads)", "if (early_pv || h + 1 < heads)")
    a = data.index("            reconfig_data_format(k, q);")
    b = data.index("            tile_regs_commit();", a)
    data = (
        data[:a]
        + """
            if (h + 1 < heads) {
                reconfig_data_format(k, q);
                matmul_block_init<true>(q, k, true, 4, 1, 4);
                matmul_block_k<true>(q, k, (h + 1) * 4, 0, peak, true, 4, 1, 4, 4, 4);
            } else {
                constexpr uint32_t values = 6;
                cb_wait_front(values, 16);
                cb_wait_front(scores, score_batch);
                reconfig_data_format(values, scores);
                matmul_block_init<true>(scores, values, false, 4, 1, 4);
                matmul_block_k<true>(scores, values, 0, 0, 0, false, 4, 1, 4, 4, 4);
            }
"""
        + data[b:]
    )
    if clear_last:
        # unchanged_group accumulates its second PV into the upper
        # four tiles. At the final head the most recent probabilities
        # still occupy those tiles, so retire that half after packing.
        fence = "            tile_regs_wait();"
        assert data.count(fence) == 1
        data = data.replace(
            fence,
            """
            if (early_pv && h + 1 == heads) {
                PACK(TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::PACK));
                PACK(TT_ZEROACC(p_zeroacc::CLR_HALF, 1, 0, ADDR_MOD_1, curr / 4));
            }
"""
            + fence,
        )
    a = data.index("        pack_tile<true>(curr, next + 1, h);")
    return (
        data[:a]
        + """
        if (early_pv && h + 1 == heads / 2) {
            cb_push_back(scores, score_batch);
            cb_reserve_back(scores, score_batch);
        }
"""
        + data[a:]
    )


def direct_pack(original, mode):
    """Time exact accumulation into a fixed numerator bank when scale == 1 on every row."""
    directory = Path.cwd() / f"sdpa-direct-{mode}"
    if "CASCADE_FIXED_PEAK" in (original / "attention_max.hpp").read_text():
        # Preserve the isolated probe's source layout after the opt-in
        # fixed-factor implementation was added to the model.
        comparison_kernels(original, "c63c2dd3bdf", directory)
    else:
        shutil.copytree(original, directory)
    if mode == "immediate":
        # The production kernel now uses the same offsets as this probe.
        assert "TTI_INCRWC" in (directory / "attention_max.hpp").read_text()
        return directory
    if mode in ("indexed", "indexed_once"):
        path = directory / "attention_prefill_fused.hpp"
        code = path.read_text()
        code = (
            Path(__file__).with_name("test_attention_indexed.hpp").read_text()
            + code[code.index('#include "attention_prefill_overlap.hpp"') :]
        )
        if mode == "indexed_once":
            assert code.count("sfpu_bcast_col_init();") == 2
            code = code.replace("sfpu_bcast_col_init();", "")
            code = code.replace("copy_tile(factor, h, 4);", "copy_tile(factor, h, 4); sfpu_bcast_col_init();")
        path.write_text(code)
        return directory
    p = directory / "attention_prefill_compute.cpp"
    body = p.read_text()
    assert body.count("output_page<scores, v, f>(state, next, initial);") == 1
    body = body.replace(
        "        cb_wait_front(q, heads * 4);",
        """
        // The writer derives the state bank from total page parity.
        // Accumulate all full pages into the numerator bank needed by
        // the last of those pages. A masked tail alternates as usual.
        const uint32_t full = (first + 1) / 128;
        const uint32_t num = (((full + n - 1 - lane) / n) % 2) ? 15 : 12;
        cb_wait_front(q, heads * 4);
""",
    ).replace(
        "output_page<scores, v, f>(state, next, initial);", "output_page<scores, v, f>(state, next, initial, num);"
    )
    p.write_text(body)
    p = directory / "attention_prefill_fused.hpp"
    body = p.read_text()
    a = body.index("// Keep the P @ V product")
    b = body.index("}  // namespace cascade_prefill", a)
    flags = dict(
        direct_sum=mode != "direct",
        delayed=mode not in ("direct", "sum"),
        add_only=mode in ("add", "fixed", "fixed_early"),
        all_pv=mode in ("group", "delta", "early", "combined"),
    )
    options = "".join(f"constexpr bool {name} = {int(value)};\n" for name, value in flags.items())
    update = Path(__file__).with_name("test_attention_pack.hpp").read_text()
    if mode in ("fixed", "fixed_early"):
        begin = update.index("                add_binary_tile_init();")
        end = update.index("            } else if (direct && direct_sum)", begin)
        update = (
            update[:begin]
            + """
                add_binary_tile_init();
                ckernel::cascade_fixed_add<4, 0, 4>();
                copy_tile(state + 1, h, 5);
                copy_tile(next + 1, h, 6);
                ckernel::cascade_fixed_add<5, 6, 1>();
"""
            + update[end:]
        )
        fixed = Path(__file__).with_name("kernels").joinpath("attention_fixed.hpp").read_text()
        body = fixed + body
        a += len(fixed)
        b += len(fixed)
    overlap = directory / "attention_prefill_overlap.hpp"
    src = overlap.read_text()
    if mode in ("early", "combined", "fixed_early"):
        src = early_product(src, flags["all_pv"])
        update = update.replace("    cb_wait_front(v, 16);", "    if (!early_pv) { cb_wait_front(v, 16); }")
        begin = update.index("        reconfig_data_format(v, scores);")
        end = update.index("        if (!initial &&", begin)
        update = update[:begin] + "        if (!early_pv || h) {\n" + update[begin:end] + "        }\n" + update[end:]
    if mode in ("delta", "combined", "fixed_early"):
        src = inline_delta(directory, src)
    elif flags["delayed"]:
        idx = src.index("            exp_tile_init<false>();")
        end = src.index("        }", idx)
        src = src[:idx] + src[end:]
    overlap.write_text(src)
    p.write_text(body[:a] + options + update + body[b:])
    return directory


def compare(mesh, variants, reps):
    import torch

    import ttnn

    from . import attention_prefill, layer
    from .test_attention_prefill import measure, metadata, sdpa

    failures = []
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
        (4096, 1024, 0.0),  # Every online correction factor is exactly one.
        (8193, 1024, 1.0),
        (32768, 128, 0.0),
        (262144, 1024, 1.0),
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
        for label, path in variants:
            print(f"Exp {label} prefix={prefix} length={length} gain={gain}", flush=True)
            attention_prefill.KERNELS = path
            measure(mesh, step, reps if gain == 1 else 0)
            mismatch = False
            for rank, target in enumerate(ttnn.get_device_tensors(out)):
                result = ttnn.to_torch(target).view(length, 1024)
                assert torch.isfinite(result).all()
                if reference is None:
                    reference = result.clone()
                    if gain == 1:
                        layer.check(result[rows], expected)
                else:
                    a = result.view(torch.int16)
                    b = reference.view(torch.int16)
                    if not torch.equal(a, b):
                        mismatch = True
                        error = (
                            label,
                            prefix,
                            length,
                            gain,
                            rank,
                            int((a != b).sum()),
                            (result.float() - reference.float()).abs().max().item(),
                        )
                        print("BF16 mismatch:", error, flush=True)
                        failures.append(error)
            if not mismatch:
                print("All four ranks exact", flush=True)
    # Complete the independent timing probes and report every failure.
    assert not failures, failures


def main():
    import torch

    import ttnn

    from . import attention_prefill

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument(
        "--against", default="3db8412e5c1", help="A local ancestor with the same CB layout and compatible headers"
    )
    p.add_argument("--options", choices=OPTIONS, nargs="+", default=[])
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(1546)
    original = attention_prefill.KERNELS
    baseline = comparison_kernels(original, args.against)
    variants = [("base", baseline), ("candidate", original)]
    for mode in args.options:
        variants.append((mode, direct_pack(original, mode)))
    variants.append(("repeat", baseline))
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=16000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        compare(mesh, variants, args.reps)
    finally:
        attention_prefill.KERNELS = original
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
