# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""kwalk_issue_rate: isolated K-walk bench (one core, operands resident in L1, compute only).

Measures cycles per tile-K of one subblock pass of g1_minimal_matmul_split's raw K-walk (kw::math_call) and of
candidate issue schemes. Variants: see kernels/kwalk_variants.hpp. Correctness: every non-ablation variant must be
bit-identical to `base` (and PCC vs torch reported).

    KW_VARIANTS=0,1,2,3,4,5 scripts/run_safe_pytest.sh --run-all \
        ttnn/ttnn/operations/g1_minimal_matmul_split/perf_experiments/kwalk_issue_rate/test_kwalk_issue.py

Env: KW_MT (6) KW_NT (16) KW_INNER (9) KW_REPS (16) KW_SB (1x4) KW_FID (HiFi2) KW_FP32 (1) KW_BDT (bf16|bfp8|bfp4)
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")

from pathlib import Path

import ttnn
from loguru import logger

HERE = Path(__file__).resolve().parent
KERNEL = str(HERE / "kernels" / "bench_compute.cpp")
TILE = 32
CLOCK_GHZ = 1.35
NAMES = {
    0: "base",
    1: "abl_unpack",
    2: "abl_math",
    3: "fold",
    4: "rep32",
    5: "rowmop_k",
    6: "abl_unpack_rep32",
    7: "abl_unpack_mop",
    8: "fold_nodst",
    9: "abl_nodrain",
}
ABLATIONS = {1, 2, 6, 7, 9}

MT = int(os.environ.get("KW_MT", "6"))
NT = int(os.environ.get("KW_NT", "16"))
INNER = int(os.environ.get("KW_INNER", "9"))
REPS = int(os.environ.get("KW_REPS", "16"))
SB_H, SB_W = (int(x) for x in os.environ.get("KW_SB", "1x4").split("x"))
FID = getattr(ttnn.MathFidelity, os.environ.get("KW_FID", "HiFi2"))
FP32 = os.environ.get("KW_FP32", "1") == "1"
BDT = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}[os.environ.get("KW_BDT", "bf16")]
VARIANT_LIST = [int(v) for v in os.environ.get("KW_VARIANTS", "0,1,2,3,4,5").split(",")]
_DURATION_KEY = "DEVICE KERNEL DURATION [ns]"


def _core():
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])


def _shard(h_t, w_t):
    return ttnn.create_sharded_memory_config(
        shape=(h_t * TILE, w_t * TILE),
        core_grid=_core(),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _read_kernel_ns(device):
    ttnn.ReadDeviceProfiler(device)
    per_chip = ttnn.get_latest_programs_perf_data()
    vals = []
    for programs in (per_chip or {}).values():
        for program in programs:
            res = getattr(program, "program_analyses_results", None) or {}
            e = res.get(_DURATION_KEY)
            if e is not None:
                vals.append(float(e.duration))
    return vals


def _descriptor(a, b, c, variant):
    compute = ttnn.KernelDescriptor(
        kernel_source=KERNEL,
        core_ranges=_core(),
        compile_time_args=[MT, NT, INNER, REPS, SB_H, SB_W],
        defines=[("KV", str(variant))],
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=FID, fp32_dest_acc_en=FP32, math_approx_mode=True, dst_full_sync_en=False
        ),
    )
    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(0, a),
        ttnn.cb_descriptor_from_sharded_tensor(1, b),
        ttnn.cb_descriptor_from_sharded_tensor(16, c),
    ]
    return ttnn.ProgramDescriptor(kernels=[compute], semaphores=[], cbs=cbs)


def test_kwalk_bench(device):
    import torch  # lazy: no global torch import under ttnn/

    assert MT % SB_H == 0 and NT % SB_W == 0
    torch.manual_seed(0)
    a = torch.randn(MT * TILE, INNER * TILE)
    b = torch.randn(INNER * TILE, NT * TILE) / 10.0
    ta = ttnn.from_torch(
        a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_shard(MT, INNER)
    )
    tb = ttnn.from_torch(b, dtype=BDT, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_shard(INNER, NT))
    ref = REPS * (ttnn.to_torch(ta).float() @ ttnn.to_torch(tb).float())
    tile_k = REPS * MT * NT * INNER
    out_dt = ttnn.float32 if FP32 else ttnn.bfloat16
    results = {}
    base_out = None
    for v in VARIANT_LIST:
        tc = ttnn.allocate_tensor_on_device(
            ttnn.Shape([MT * TILE, NT * TILE]), out_dt, ttnn.TILE_LAYOUT, device, _shard(MT, NT)
        )
        _read_kernel_ns(device)  # flush
        ttnn.generic_op([ta, tb, tc], _descriptor(ta, tb, tc, v))
        ttnn.synchronize_device(device)
        ns = _read_kernel_ns(device)
        got = ttnn.to_torch(tc).float()
        pcc = torch.corrcoef(torch.stack([got.flatten().double(), ref.flatten().double()]))[0, 1].item()
        bit = None
        if v == 0:
            base_out = got
        elif base_out is not None:
            bit = bool(torch.equal(got, base_out))
        d = ns[-1] if ns else float("nan")
        results[v] = (d, pcc, bit)
        logger.info(
            f"KW {NAMES[v]:<18} ns={d:10.0f} cyc/tileK={d * CLOCK_GHZ / tile_k:7.3f} pcc={pcc:.6f} bit_vs_base={bit}"
        )
    hdr = (
        f"KW_SUMMARY sb={SB_H}x{SB_W} Mt={MT} Nt={NT} inner={INNER} reps={REPS} fid={FID} fp32={FP32} "
        f"B={BDT} tileK={tile_k}"
    )
    lines = [hdr]
    for v, (d, pcc, bit) in results.items():
        lines.append(
            f"KW_SUMMARY {NAMES[v]:<18} {d:10.0f} ns  {d * CLOCK_GHZ / tile_k:7.3f} cyc/tileK  pcc {pcc:.6f}  "
            f"bit_vs_base {bit}"
        )
    print("\n".join(lines))
    for v, (d, pcc, bit) in results.items():
        if v not in ABLATIONS and v != 0:
            assert bit, f"{NAMES[v]} not bit-identical to base"
        if v not in ABLATIONS:
            assert pcc > 0.999, f"{NAMES[v]} pcc {pcc}"
