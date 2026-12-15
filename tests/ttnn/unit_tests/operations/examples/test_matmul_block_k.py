# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the `matmul_block_k` compute example.

A single-core, sharded-L1 block matmul whose K loop reaches the LLK four ways: one `matmul_block`
call per K step or one `matmul_block_k` call for all of them, each with the per-tile or the row MOP
(Blackhole only). Every variant must produce the same C, bit for bit. See
ttnn/ttnn/operations/examples/matmul_block_k/README.md.

    scripts/run_safe_pytest.sh --run-all \\
        tests/ttnn/unit_tests/operations/examples/test_matmul_block_k.py::test_matmul_block_k_correctness
    scripts/run_safe_pytest.sh --run-all \\
        tests/ttnn/unit_tests/operations/examples/test_matmul_block_k.py::test_matmul_block_k_device_perf
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")

import statistics
import subprocess
from pathlib import Path

import pytest
import torch
import ttnn
from loguru import logger

from tests.ttnn.utils_for_testing import assert_with_pcc
from ttnn.operations.examples.matmul_block_k import (
    VARIANTS,
    allocate_output,
    check_l1_fit,
    create_program_descriptor,
    create_sharded_memory_config,
    matmul_block_k,
    variant_supported,
)

TILE = 32
PCC = 0.999
_DURATION_KEY = "DEVICE KERNEL DURATION [ns]"
_REPO = Path(__file__).resolve().parents[5]

MT = int(os.environ.get("MBK_MT", "8"))
NT = int(os.environ.get("MBK_NT", "8"))
KT = int(os.environ.get("MBK_KT", "16"))
SUBBLOCKS = tuple(
    tuple(int(d) for d in s.split("x")) for s in os.environ.get("MBK_SUBBLOCKS", "1x1,1x2,1x4,2x2,4x1").split(",")
)
FIDELITY_LIST = tuple(os.environ.get("MBK_FIDELITIES", "LoFi,HiFi2,HiFi3,HiFi4").split(","))
FP32_DEST = os.environ.get("MBK_FP32_DEST", "1") != "0"
KERNEL_ITERS = int(os.environ.get("MBK_KERNEL_ITERS", "10"))
TRIALS = int(os.environ.get("MBK_TRIALS", "3"))
VARIANT_LIST = tuple(os.environ.get("MBK_VARIANTS", ",".join(VARIANTS)).split(","))
REPORT_PATH = os.environ.get("MBK_REPORT", "")

# (Mt, Nt, Kt, subblock, fidelity, fp32_dest_acc_en, transpose): wide / square / tall subblocks, every
# fidelity step, both DEST widths, B tiles transposed in place.
CORRECTNESS_CASES = (
    (8, 8, 16, (1, 4), "HiFi2", True, False),
    (8, 8, 16, (2, 2), "LoFi", True, False),
    (8, 8, 16, (4, 1), "HiFi4", True, False),
    (4, 8, 8, (1, 8), "HiFi3", False, False),
    (8, 4, 8, (2, 4), "LoFi", False, False),
    (8, 8, 16, (1, 4), "HiFi2", True, True),
    (4, 8, 8, (2, 4), "LoFi", False, True),
)


def _make_inputs(device, mt, nt, kt, transpose=False):
    check_l1_fit(device, mt, nt, kt)
    torch.manual_seed(0)
    a = torch.randn(mt * TILE, kt * TILE, dtype=torch.float32)
    b = torch.randn(kt * TILE, nt * TILE, dtype=torch.float32)
    tt_a = ttnn.from_torch(
        a,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=create_sharded_memory_config(mt, kt),
    )
    tt_b = ttnn.from_torch(
        b,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=create_sharded_memory_config(kt, nt),
    )
    b_eff = b.reshape(kt, TILE, nt, TILE).transpose(1, 3).reshape(kt * TILE, nt * TILE) if transpose else b
    ref = a.to(torch.bfloat16).to(torch.float32) @ b_eff.to(torch.bfloat16).to(torch.float32)
    return tt_a, tt_b, ref


@pytest.mark.parametrize(
    "mt, nt, kt, subblock, fidelity, fp32_dest, transpose",
    CORRECTNESS_CASES,
    ids=[
        f"{m}x{n}x{k}-sb{s[0]}x{s[1]}-{f}-{'fp32' if d else 'bf16'}dest{'-transpose' if t else ''}"
        for m, n, k, s, f, d, t in CORRECTNESS_CASES
    ],
)
def test_matmul_block_k_correctness(device, mt, nt, kt, subblock, fidelity, fp32_dest, transpose):
    """Every variant computes C = A @ B, and every variant's C equals the baseline's bit for bit."""
    tt_a, tt_b, ref = _make_inputs(device, mt, nt, kt, transpose)
    baseline = None
    for variant in VARIANTS:
        if not variant_supported(variant, device):
            logger.info(f"[matmul_block_k] {variant}: skipped, the row MOP is Blackhole-only")
            continue
        out = ttnn.to_torch(
            matmul_block_k(
                tt_a,
                tt_b,
                variant=variant,
                subblock=subblock,
                fidelity=fidelity,
                fp32_dest_acc_en=fp32_dest,
                transpose=transpose,
            )
        )
        assert list(out.shape) == list(ref.shape), f"{variant}: {out.shape} != {ref.shape}"
        assert_with_pcc(ref, out.to(torch.float32), PCC)
        if baseline is None:
            baseline = out
        else:
            assert torch.equal(out, baseline), f"{variant} differs from {VARIANTS[0]} (expected bit-identical)"


def test_matmul_block_k_rejects_invalid_inputs(device, expect_error):
    """Inputs the single-core kernel cannot run on fail in validation with a message, not in the allocator or a hang."""
    mt, nt, kt = 4, 4, 4
    tt_a, tt_b, _ = _make_inputs(device, mt, nt, kt)
    a = torch.randn(mt * TILE, kt * TILE)
    two_core_shard = ttnn.create_sharded_memory_config(
        shape=(mt * TILE // 2, kt * TILE),
        core_grid=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))]),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    for memory_config in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, two_core_shard):
        bad_a = ttnn.from_torch(
            a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
        )
        with expect_error(ValueError, "must be one L1 shard on core"):
            matmul_block_k(bad_a, tt_b)
    bad_a = ttnn.from_torch(
        a.reshape(1, 1, mt * TILE, kt * TILE), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    with expect_error(ValueError, "must be 2-D"):
        matmul_block_k(bad_a, tt_b)
    with expect_error(ValueError, "of one core's L1"):
        check_l1_fit(device, 8, 8, 64)
    assert ttnn.to_torch(matmul_block_k(tt_a, tt_b)).shape == (mt * TILE, nt * TILE)


def _read_kernel_ns(device):
    ttnn.ReadDeviceProfiler(device)
    total, found = 0.0, False
    for programs in (ttnn.get_latest_programs_perf_data() or {}).values():
        for program in programs:
            entry = (getattr(program, "program_analyses_results", None) or {}).get(_DURATION_KEY)
            if entry is not None:
                total += float(entry.duration)
                found = True
    return total if found else None


def _measure(device, runners):
    """Per-variant ns per in-kernel iteration over TRIALS passes; variants interleaved within a pass."""
    for run in runners.values():
        run()
    ttnn.synchronize_device(device)
    _read_kernel_ns(device)
    samples = {variant: [] for variant in runners}
    for _ in range(TRIALS):
        for variant, run in runners.items():
            run()
            ns = _read_kernel_ns(device)
            assert ns is not None, f"profiler produced no data for {variant} (profiler-enabled build?)"
            samples[variant].append(ns / KERNEL_ITERS)
    return samples


def _git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=_REPO, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def test_matmul_block_k_device_perf(device):
    """Device kernel duration of the four K-loop variants per subblock x fidelity (evidence, not a pass/fail)."""
    unknown = set(VARIANT_LIST) - set(VARIANTS)
    assert not unknown, f"unknown MBK_VARIANTS: {sorted(unknown)}"
    variants = tuple(v for v in VARIANT_LIST if variant_supported(v, device))
    skipped = tuple(v for v in VARIANT_LIST if v not in variants)

    tt_a, tt_b, ref = _make_inputs(device, MT, NT, KT)
    tt_c = allocate_output(tt_a, tt_b)
    results = []
    for subblock in SUBBLOCKS:
        for fidelity in FIDELITY_LIST:
            runners = {}
            baseline = None
            for variant in variants:
                desc = create_program_descriptor(
                    tt_a,
                    tt_b,
                    tt_c,
                    variant=variant,
                    subblock=subblock,
                    fidelity=fidelity,
                    fp32_dest_acc_en=FP32_DEST,
                    kernel_iters=KERNEL_ITERS,
                )
                runners[variant] = lambda d=desc: ttnn.generic_op([tt_a, tt_b, tt_c], d)
                out = ttnn.to_torch(runners[variant]())
                assert_with_pcc(ref, out.to(torch.float32), PCC)
                if baseline is None:
                    baseline = out
                else:
                    assert torch.equal(out, baseline), f"{variant} differs from {variants[0]} (expected bit-identical)"
            results.append((subblock, fidelity, _measure(device, runners)))

    arch = os.environ.get("ARCH_NAME", str(device.arch()))
    header = (
        f"matmul_block_k  box={ttnn.cluster.get_cluster_type().name}  arch={arch}  sha={_git_sha()}  cores=1  "
        f"placement=single-core sharded-L1  M={MT}t N={NT}t K={KT}t  DEST={'fp32' if FP32_DEST else 'bf16'}  "
        f"kernel-iters={KERNEL_ITERS} (steady-state)  N={TRIALS} (median)"
    )
    lines = [
        "# matmul_block_k — device report",
        "",
        header,
        "",
        f"- per subblock: {KT} K steps accumulated in DEST, then packed; {MT * NT * KT} tile-matmuls per iteration",
        "- metric: DEVICE KERNEL DURATION [ns] / kernel-iters (ns per full C = A @ B), median; ±% = pstdev/median",
        "- every variant's C is bit-identical to block_loop's (checked before measuring)",
    ]
    if skipped:
        lines.append(f"- not run on this arch (row MOP is Blackhole-only): {', '.join(skipped)}")
    lines += [
        "",
        "| subblock | fidelity | variant | ns/iter | ±% | vs block_loop |",
        "|---|---|---|---:|---:|---:|",
    ]
    for (sb_h, sb_w), fidelity, samples in results:
        base = statistics.median(samples.get("block_loop") or next(iter(samples.values())))
        for variant, values in samples.items():
            med = statistics.median(values)
            std = statistics.pstdev(values) / med * 100.0 if len(values) > 1 else 0.0
            lines.append(f"| {sb_h}x{sb_w} | {fidelity} | {variant} | {med:.0f} | {std:.1f} | {base / med:.3f}x |")
    report = "\n".join(lines) + "\n"
    logger.info("\n" + report)
    if REPORT_PATH:
        try:
            Path(REPORT_PATH).write_text(report)
            logger.info(f"[matmul_block_k] wrote {REPORT_PATH}")
        except OSError as e:
            logger.warning(f"[matmul_block_k] could not write report: {e}")
