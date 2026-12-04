# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""dyn_claim_v2 device A/B: DEVICE KERNEL DURATION [ns] (in-process ReadDeviceProfiler), every run checked EXACT
against torch (golden helpers) on an output prefilled with a sentinel (a page left unwritten cannot pass on stale data).
Perf is reported, never asserted.

Variants (DCV2_VARIANTS, comma separated):
  op                         the op's own create_program_descriptor (current kernels, e61f0e968ae)
  opx                        diagnostic: op + dcv2's two control CBs and two semaphores, unused (program-shape cost)
  f1                         dcv2 kernels, empty pool (base_frac=1): the op's work split on the ported kernels
  dyn                        dcv2 kernels, dyn_claim's knobs (f=0.6, chunk 1 block, steal, throttle 3), pool engaged
                             in every regime (grouped and contiguous)
  rec                        the recommendation: dyn's knobs, pool only in the grouped regime (contiguous = empty pool)
  dyn:f=<f>:c=<chunk>:s=<0|1>:t=<max_pending>   explicit knobs
Cells: DCV2_CELLS (keys of CELLS). DCV2_ROUNDS (default 1): rounds per cell, variant order alternating per round
(A B, B A, A B); DCV2_REVERSE=1 starts reversed. DCV2_TAG -> results/perf_<tag>.json.
Run: CHIP=N scripts/run_safe_pytest.sh <this file> --import-mode=prepend
"""

import os
from pathlib import Path

_HERE = Path(__file__).parent
os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")
# private profiler dir: siblings on other chips share generated/profiler/
os.environ.setdefault("TT_METAL_PROFILER_DIR", str(_HERE / "results" / f"profiler_chip{os.environ.get('CHIP', 'x')}"))

import json
import socket
import statistics
import sys

import ttnn
from loguru import logger

sys.path.insert(0, str(_HERE))
import dcv2_bench  # noqa: E402

RESULTS = _HERE / "results"
_KEY = "DEVICE KERNEL DURATION [ns]"

# name -> (shape, src, dst[, input memory "l1"])
CELLS = {
    # focus: multi-block grouped regime
    "f32_bf16_2048": ((1, 1, 2048, 2048), "float32", "bfloat16"),
    "bf16_f32_2048": ((1, 1, 2048, 2048), "bfloat16", "float32"),
    "bf16_f32_1024": ((1, 1, 1024, 1024), "bfloat16", "float32"),
    # contiguous regime
    "f32_bf16_2x3x64x512": ((2, 3, 64, 512), "float32", "bfloat16"),
    "bf16_f32_2x3x64x512": ((2, 3, 64, 512), "bfloat16", "float32"),
    "f32_i32_2x3x64x512": ((2, 3, 64, 512), "float32", "int32"),
    "bf16_f32_128x3072": ((1, 128, 3072), "bfloat16", "float32"),
    "f32_f32_64x4096": ((64, 4096), "float32", "float32"),
    "i32_bf16_3x50x200": ((3, 50, 200), "int32", "bfloat16"),
    "i64_f8_2x3x64x512": ((2, 3, 64, 512), "int64", "float8_e4m3fn"),  # the acceptance miscompare (dyn, v2.1)
    # ragged correctness: partial final block + short last core
    "ragged_f32_bf16": ((1, 1, 32, 643 * 32), "float32", "bfloat16"),
    "ragged_i32_f8": ((1, 1, 32, 643 * 32), "int32", "float8_e4m3fn"),
    "ragged_f32_i8": ((1, 1, 32, 643 * 32), "float32", "int8"),  # trunc + wrap: chain-owned setup per chunk
    "ragged_bf16_f32_l1in": ((1, 1, 32, 643 * 32), "bfloat16", "float32", "l1"),  # contiguous with block_tiles 2
    "ragged_f32_f32_64x4096": ((64, 4096), "float32", "float32"),
}


def _op_with_unused_ctrl(desc):
    """Diagnostic: the op's own program plus dcv2's two control CBs and two semaphores, unused (program-shape cost)."""
    core_set = desc.kernels[0].core_ranges
    cbs = list(desc.cbs)
    for idx in (dcv2_bench.CB_CTRL_C, dcv2_bench.CB_CTRL_W):
        cbs.append(
            ttnn.CBDescriptor(
                total_size=dcv2_bench.CTRL_DEPTH * dcv2_bench.CTRL_PAGE,
                core_ranges=core_set,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.uint32, page_size=dcv2_bench.CTRL_PAGE)
                ],
            )
        )
    desc.cbs = cbs
    desc.semaphores = [
        ttnn.SemaphoreDescriptor(id=dcv2_bench.POOL_SEM_ID, core_ranges=core_set, initial_value=0),
        ttnn.SemaphoreDescriptor(id=dcv2_bench.WRITTEN_SEM_ID, core_ranges=core_set, initial_value=0),
    ]
    return desc


def _parse_variant(spec):
    if spec in ("op", "opx"):
        return None
    if spec == "f1":
        return dict(base_frac=1.0)
    if spec == "dyn":
        return dict(dcv2_bench.DEFAULT_KNOBS)
    if spec == "rec":
        return dict(dcv2_bench.RECOMMENDED_KNOBS)
    parts = spec.split(":")
    assert parts[0] == "dyn", spec
    kw = dict(dcv2_bench.DEFAULT_KNOBS)
    for part in parts[1:]:
        k, v = part.split("=")
        if k == "f":
            kw["base_frac"] = float(v)
        elif k == "c":
            kw["chunk_blocks"] = int(v)
        elif k == "s":
            kw["steal"] = bool(int(v))
        elif k == "t":
            kw["max_pending"] = int(v)
        else:
            raise ValueError(spec)
    return kw


def _read_ns(device):
    ttnn.ReadDeviceProfiler(device)
    total, found = 0.0, False
    for programs in (ttnn.get_latest_programs_perf_data() or {}).values():
        for program in programs:
            entry = (getattr(program, "program_analyses_results", None) or {}).get(_KEY)
            if entry is not None:
                total += float(entry.duration)
                found = True
    return total if found else None


def _prefilled_output(shape, holder, device):
    import torch

    if holder == ttnn.int32:
        fill = torch.full(tuple(shape), -1234567, dtype=torch.int32)
    else:
        fill = torch.full(tuple(shape), -3.0e38, dtype=torch.float32 if holder == ttnn.float32 else torch.bfloat16)
    return ttnn.from_torch(
        fill, dtype=holder, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def test_dcv2_perf(device):
    from eval.golden_tests.aten_typecast.helpers import (
        HOLDER,
        check_exact,
        create_ttnn_input_tensor,
        make_input,
        pytorch_aten_typecast,
        to_holder,
    )
    from ttnn.operations.aten_typecast import aten_typecast_program_descriptor as op_pd

    arch = str(device.arch()).split(".")[-1]
    variants = [v for v in os.environ.get("DCV2_VARIANTS", "op,f1,dyn").split(",") if v]
    if os.environ.get("DCV2_REVERSE") == "1":
        variants = variants[::-1]
    cells = [c for c in os.environ.get("DCV2_CELLS", "f32_bf16_2048,bf16_f32_2048").split(",") if c]
    rounds = int(os.environ.get("DCV2_ROUNDS", "1"))
    tag = os.environ.get("DCV2_TAG", "run")
    rows, failures = [], []
    for cell in cells:
        shape, src, dst, *mem = CELLS[cell]
        in_mem = ttnn.L1_MEMORY_CONFIG if mem == ["l1"] else None
        x = make_input(shape, src, dst, seed=0)
        expected = pytorch_aten_typecast(x, dst)
        tx = create_ttnn_input_tensor(
            to_holder(x), device, dtype=HOLDER[src], layout=ttnn.TILE_LAYOUT, memory_config=in_mem
        )
        recipe = op_pd.select_recipe(src, dst)
        for r in range(rounds):
            order = variants if r % 2 == 0 else variants[::-1]
            for v in order:
                out = _prefilled_output(shape, HOLDER[dst], device)
                kw = _parse_variant(v)
                if v == "opx":
                    desc, regime = _op_with_unused_ctrl(op_pd.create_program_descriptor(tx, out, recipe)), "op+ctrl"
                elif kw is None:
                    desc, regime = op_pd.create_program_descriptor(tx, out, recipe), "op"
                else:
                    lay = dcv2_bench.layout(tx, out, **kw)
                    dcv2_bench.coverage_check(*lay[:3])
                    regime = lay[3]
                    desc = dcv2_bench.create_program_descriptor(tx, out, recipe, **kw)
                ttnn.synchronize_device(device)
                _read_ns(device)  # flush: the next window holds exactly this launch
                res = ttnn.generic_op([tx, out], desc)
                ttnn.synchronize_device(device)
                ns = _read_ns(device)
                ok, err = True, None
                try:
                    check_exact(
                        res, expected, x=x, shape=list(shape), dtype=HOLDER[dst], expected_layout=ttnn.TILE_LAYOUT
                    )
                except Exception as e:  # noqa: BLE001 — record and keep measuring; asserted below
                    ok, err = False, str(e)[:300]
                    failures.append(f"{cell} {v}: {err}")
                rows.append(dict(cell=cell, variant=v, round=r, ns=ns, exact=ok, regime=regime))
                logger.info(f"{cell:24s} r{r} {v:22s} {ns or 0:9.0f} ns  exact={ok} regime={regime}")
                ttnn.deallocate(out)
        ttnn.deallocate(tx)
    RESULTS.mkdir(exist_ok=True)
    meta = dict(box=socket.gethostname(), arch=arch, chip=os.environ.get("CHIP"), rounds=rounds, variants=variants)
    (RESULTS / f"perf_{tag}.json").write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))
    lines = [f"dyn_claim_v2 {tag} box={meta['box']} arch={arch} chip={meta['chip']} rounds={rounds}"]
    for cell in cells:
        by_v = {}
        for row in rows:
            if row["cell"] == cell:
                by_v.setdefault(row["variant"], []).append(row)
        base = statistics.median([r["ns"] for r in by_v["op"]]) if "op" in by_v else None
        for v, rs in by_v.items():
            med = statistics.median([r["ns"] for r in rs])
            d = f"{100 * (med - base) / base:+5.1f}%" if base and v != "op" else ""
            lines.append(
                f"  {cell:24s} {v:22s} med={med:8.0f} runs={[int(r['ns']) for r in rs]} {d} "
                f"regime={rs[0]['regime']} exact={all(r['exact'] for r in rs)}"
            )
    summary = "\n".join(lines)
    (RESULTS / f"summary_{tag}.txt").write_text(summary + "\n")
    logger.info("\n" + summary)
    print(summary)
    assert not failures, "correctness failures:\n" + "\n".join(failures)
