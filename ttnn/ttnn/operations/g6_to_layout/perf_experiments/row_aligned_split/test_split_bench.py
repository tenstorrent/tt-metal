# row_aligned_split bench: device kernel ns of g6_to_layout under candidate interleaved work splits
# (splits.py), and of stock ttnn.to_layout, on feature_spec.INPUTS cells and a few extra geometries.
# In-process device profiler: per launch, ReadDeviceProfiler -> DEVICE KERNEL DURATION of that program.
# Per (cell, variant): plan/program caches and the device program cache are cleared (the generic op's
# program hash ignores runtime-arg values, so two splits with the same core ranges and compile-time
# args would otherwise share one cached program and its runtime args); launch 1 compiles and is
# checked; launches 2..N are timed and the median is reported. Pass p > 0 reverses the variant order.
#
#   ROW_CELLS     comma list: c<case id> (feature_spec.INPUTS) or x<n> (EXTRA below)
#   ROW_VARIANTS  comma list of splits.lookup names (tile, rows, rowsceil, pieces, opt<k>, pick<k>,
#                 auto, auto35), "grad" (the op with graduate/g6_to_layout_program_descriptor.py's
#                 compute_plan, i.e. graduation.patch) and "stock"; default tile,rows,stock
#   ROW_LAUNCHES  launches per (cell, variant, pass), default 12
#   ROW_PASSES    passes, default 1 (pass 1 = reverse order)
#   ROW_OUT       JSON-lines output (appended), default results.jsonl next to this file
#   ROW_TAG       tag stored with every record
#
# Gates (correctness is the only pass/fail): a bf16 output must equal the input bit for bit, the
# input holding every bf16 pattern (NaN payloads, -0.0, subnormals) in a fixed permutation; a bf8b
# input (R3) must equal the host's decode of it bit for bit; a bf8b output (R6) must pass the suite's
# block_step gate against the host rendering and equal the `tile` variant's output bit for bit.
#
# Run (slot root; TT_METAL_HOME / PYTHONPATH exported to it):
#   ROW_CELLS=c277 ROW_VARIANTS=tile,rows,stock scripts/run_safe_pytest.sh \
#     ttnn/ttnn/operations/g6_to_layout/perf_experiments/row_aligned_split/test_split_bench.py::test_split_bench
import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")
# Own device-log dir: siblings in this checkout write generated/profiler/.logs concurrently.
os.environ.setdefault("TT_METAL_PROFILER_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "profiler"))

import importlib
import json
import statistics
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import ttnn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import splits  # noqa: E402

importlib.import_module("ttnn.operations.g6_to_layout")
op_mod = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]
import ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor as pd  # noqa: E402
from ttnn.operations.g6_to_layout import g6_to_layout  # noqa: E402

splits.ORIG_TILE_SPLIT = pd._tile_split

_DURATION_KEY = "DEVICE KERNEL DURATION [ns]"
BF16, BF8B = ttnn.bfloat16, ttnn.bfloat8_b
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM, L1 = ttnn.BufferType.DRAM, ttnn.BufferType.L1

# Extra geometries: (shape, input dtype, input layout, buffer, out dtype)
EXTRA = {
    "x1": ((64, 45, 100), BF16, TILE, DRAM, None),  # R1 ragged H and W, R = 128, C = 4
    "x2": ((150, 20, 300), BF16, TILE, DRAM, None),  # R1 H < 32, R = 150, C = 10
    "x3": ((1, 3600, 233), BF16, RM, DRAM, None),  # R5 ragged H and W, R = 113, C = 8
    "x4": ((130, 1, 1000), BF16, RM, DRAM, None),  # R5 H = 1, R = 130, C = 32
    "x5": ((120, 1, 4100), BF16, TILE, DRAM, None),  # R1 H = 1, ragged W, R = 120, C = 129
    "x6": ((1, 2, 1800, 1000), BF16, RM, L1, None),  # R5 L1, ragged, R = 114, C = 32
    "x7": ((8, 500, 300), BF8B, TILE, DRAM, None),  # R3 ragged H and W, R = 128, C = 10
    "x8": ((5, 900, 330), BF16, RM, DRAM, BF8B),  # R6 ragged H and W, R = 145, C = 11
    "x9": ((1, 4096, 256), BF8B, TILE, DRAM, None),  # R3 DRAM, R = 128, C = 8
    "x10": ((1, 8192, 512), BF16, RM, DRAM, BF8B),  # R6 DRAM, R = 256, C = 16
    "x11": ((1, 3000, 128), BF16, TILE, DRAM, None),  # R1, R = 94 < G, C = 4
    "x12": ((1, 7000, 256), BF16, RM, DRAM, None),  # R5, R = 219, C = 8
    "x13": ((1, 4096, 256), BF8B, TILE, L1, None),  # R3 L1, R = 128, C = 8
    "x14": ((1, 8192, 256), BF8B, TILE, DRAM, None),  # R3 DRAM, R = 256, C = 8
    "x15": ((1, 8192, 256), BF8B, TILE, L1, None),  # R3 L1, R = 256, C = 8
    # correctness cells of the auto rule (ragged H and W, NaN datums in bfp8 inputs)
    "x16": ((2, 3990, 250), BF16, RM, DRAM, None),  # R5, R = 250, last tile-row 22 rows, W ragged
    "x17": ((2, 3990, 250), BF8B, TILE, DRAM, None),  # R3 with NaNs, R = 250
    "x18": ((3, 50, 600), BF16, RM, L1, None),  # R5 L1, R = 6 < G: column pieces, H ragged
    "x19": ((1, 32, 64, 256), BF8B, TILE, L1, None),  # R3 L1 with NaNs (c29 geometry): pieces
}
_NAN_CELLS = {"x17", "x19"}


def _production_cells():
    from eval.golden_tests.g6_to_layout import feature_spec as spec

    return {f"c{entry['case']}": entry for (entry,) in spec.INPUTS}


# Calibration families (imbalance sweep), W = 256 (C = 8), H = 32 * R in one image:
#   y<R>  RM -> TILE, DRAM (R5)     w<R>  TILE -> RM, DRAM (R1)     v<R>  RM -> TILE, L1 (R5)
_FAMILY = {"y": (BF16, RM, DRAM), "w": (BF16, TILE, DRAM), "v": (BF16, RM, L1)}


def _cell(cell_id, cells):
    if cell_id[0] in _FAMILY and cell_id[1:].isdigit():
        dtype, layout, buf = _FAMILY[cell_id[0]]
        EXTRA[cell_id] = ((1, 32 * int(cell_id[1:]), 256), dtype, layout, buf, None)
    if cell_id in EXTRA:
        shape, dtype, layout, buf, out_dtype = EXTRA[cell_id]
        return {
            "shape": shape,
            "dtype": dtype,
            "layout": layout,
            "buffer": buf,
            "shard_spec": None,
            "target_layout": RM if layout == TILE else TILE,
            "out_dtype": out_dtype,
            "memory_config": None,
        }
    return cells[cell_id]


def _read_programs(device):
    ttnn.ReadDeviceProfiler(device)
    per_chip = ttnn.get_latest_programs_perf_data()
    out = []
    for programs in (per_chip or {}).values():
        for program in programs:
            results = getattr(program, "program_analyses_results", None) or {}
            entry = results.get(_DURATION_KEY)
            if entry is not None:
                out.append(float(entry.duration))
    return out


def _all_patterns(numel, seed):
    g = torch.Generator().manual_seed(seed)
    base = torch.arange(-0x8000, 0x8000, dtype=torch.int32)[torch.randperm(1 << 16, generator=g)]
    bits = base.repeat(-(-numel // (1 << 16)))[:numel]
    return bits.to(torch.int16).view(torch.bfloat16)


def _make_input(scn, device, cell_id=None):
    shape = tuple(scn["shape"])
    numel = 1
    for d in shape:
        numel *= d
    mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, scn["buffer"])
    if scn["dtype"] == BF8B:
        torch.manual_seed(0)
        x = torch.randn(shape, dtype=torch.bfloat16)
        if cell_id in _NAN_CELLS:
            # about 1% NaN datums: the R3 reader marks them and the writer stores the host's NaN
            x.view(-1)[torch.randint(0, numel, (max(1, numel // 100),))] = float("nan")
        tt_x = ttnn.from_torch(x, dtype=BF8B, layout=scn["layout"], device=device, memory_config=mem)
        ref = ttnn.to_torch(tt_x).reshape(shape).to(torch.bfloat16)
        return tt_x, x, ref
    if scn.get("out_dtype") == BF8B:
        torch.manual_seed(0)
        x = torch.randn(shape, dtype=torch.bfloat16)
    else:
        x = _all_patterns(numel, seed=numel % 1000003).reshape(shape)
    tt_x = ttnn.from_torch(
        x, dtype=BF16, layout=scn["layout"], device=device, memory_config=mem, preserve_nan_values=True
    )
    return tt_x, x, x


def _kwargs(scn):
    kw = {}
    if scn.get("out_dtype") is not None:
        kw["dtype"] = scn["out_dtype"]
    if scn.get("memory_config") is not None:
        kw["memory_config"] = scn["memory_config"]
    return kw


def _bits(t):
    return t.contiguous().to(torch.bfloat16).view(torch.int16)


_TILE_OUT = {}  # cell -> bits of the `tile` variant's output (R6 cross-check)


def _check(cell_id, variant, scn, out, x, ref):
    got = ttnn.to_torch(out).reshape(tuple(scn["shape"]))
    if scn.get("out_dtype") == BF8B:
        from eval.golden_tests.g6_to_layout import helpers

        try:
            helpers.check_block_step(got, helpers.host_bf8_rendering(x))
            ok = True
        except AssertionError as err:  # noqa: PERF203
            return False, str(err)[:300]
        if variant == "tile":
            _TILE_OUT[cell_id] = _bits(got)
        elif cell_id in _TILE_OUT:
            ok = bool(torch.equal(_bits(got), _TILE_OUT[cell_id]))
            if not ok:
                return False, "bf8b output differs from the tile split's"
        return ok, None
    mism = int((_bits(got) != _bits(ref)).sum())
    return mism == 0, None if mism == 0 else f"{mism} of {ref.numel()} values differ"


def _graduated_descriptor():
    """graduate/g6_to_layout_program_descriptor.py (the content of graduation.patch) as a module."""
    import importlib.util

    if "row_aligned_split_grad_pd" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "row_aligned_split_grad_pd", HERE / "graduate" / "g6_to_layout_program_descriptor.py"
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules["row_aligned_split_grad_pd"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["row_aligned_split_grad_pd"]


class _Patch:
    """variant "grad": the op's _plan calls the graduated compute_plan (source_in_dram from the cell);
    the program is built by the op's own G6ToLayoutProgram. Other variants swap pd._tile_split."""

    def __init__(self, variant, source_dram=True):
        self.variant = variant
        self.source_dram = source_dram
        self.saved = None

    def __enter__(self):
        self.saved = (pd._tile_split, op_mod.compute_plan)
        if self.variant == "grad":
            import functools

            op_mod.compute_plan = functools.partial(
                _graduated_descriptor().compute_plan, source_in_dram=self.source_dram
            )
        elif self.variant not in ("stock", "tile"):
            pd._tile_split = splits.lookup(self.variant)
        return self

    def __exit__(self, *exc):
        pd._tile_split, op_mod.compute_plan = self.saved
        op_mod._PLAN_CACHE.clear()
        op_mod._PROGRAM_CACHE.clear()


def _run_variant(device, cell_id, scn, variant, tt_x, x, ref, launches):
    target = scn["target_layout"]
    kw = _kwargs(scn)
    rec = {"cell": cell_id, "variant": variant, "shape": list(scn["shape"])}
    op_mod._PLAN_CACHE.clear()
    op_mod._PROGRAM_CACHE.clear()
    device.clear_program_cache()
    if variant == "stock":
        run = lambda: ttnn.to_layout(tt_x, target, **kw)  # noqa: E731
    else:
        run = lambda: g6_to_layout(tt_x, target, **kw)  # noqa: E731
    splits.CONTEXT.update(
        regime=splits.regime_of(target == TILE, scn["dtype"] == BF8B, scn.get("out_dtype") == BF8B),
        source_dram=scn["buffer"] == DRAM,
    )
    with _Patch(variant, scn["buffer"] == DRAM):
        if variant != "stock":
            out_dtype = op_mod._output_dtype(tt_x, target, kw.get("dtype"))
            out_mc = op_mod._output_memory_config(tt_x, kw.get("memory_config"))
            _, plan = op_mod._plan(tt_x, target, out_dtype, out_mc)
            counts = [c for _, (_, c) in plan.core_args]
            cols = plan.geometry.tensor_cols_tiles
            rec["regime"] = plan.regime
            rec["num_cores"] = plan.num_cores
            rec["block"] = [plan.block_rows_tiles, plan.block_cols_tiles]
            rec["max_tiles"] = max(counts)
            rec["max_rows_touched"] = max(splits.touched_rows(b, c, cols) for _, (b, c) in plan.core_args)
            rec["segments"] = sum(splits.touched_rows(b, c, cols) for _, (b, c) in plan.core_args)
            rec["checkerboard"] = bool(pd.NOC_CHECKERBOARD and pd._checkerboard_nocs(plan))
        ttnn.synchronize_device(device)
        _read_programs(device)  # flush
        out = run()
        ttnn.synchronize_device(device)
        _read_programs(device)
        if variant == "stock":
            try:
                rec["exact"], rec["why"] = _check(cell_id, variant, scn, out, x, ref)
            except Exception as err:  # noqa: BLE001
                rec["exact"], rec["why"] = None, str(err)[:200]
        else:
            rec["exact"], rec["why"] = _check(cell_id, variant, scn, out, x, ref)
        ttnn.deallocate(out)
        times = []
        for _ in range(launches - 1):
            out = run()
            ttnn.synchronize_device(device)
            progs = _read_programs(device)
            ttnn.deallocate(out)
            if progs:
                times.append(sum(progs))
        rec["ns"] = statistics.median(times) if times else None
        rec["ns_min"] = min(times) if times else None
        rec["ns_all"] = times
    return rec


def test_split_bench(device):
    cells = _production_cells()
    cell_ids = [c.strip() for c in os.environ.get("ROW_CELLS", "c277").split(",") if c.strip()]
    variants = [v.strip() for v in os.environ.get("ROW_VARIANTS", "tile,rows,stock").split(",") if v.strip()]
    launches = int(os.environ.get("ROW_LAUNCHES", "12"))
    passes = int(os.environ.get("ROW_PASSES", "1"))
    out_path = Path(os.environ.get("ROW_OUT", str(HERE / "results.jsonl")))
    tag = os.environ.get("ROW_TAG", time.strftime("%Y%m%d-%H%M%S"))
    grid = device.compute_with_storage_grid_size()
    print(f"\nROW_DEVICE arch={device.arch()} grid={grid.x}x{grid.y}")
    failures = []
    for cell_id in cell_ids:
        scn = _cell(cell_id, cells)
        tt_x, x, ref = _make_input(scn, device, cell_id)
        for p in range(passes):
            order = variants if p % 2 == 0 else list(reversed(variants))
            for variant in order:
                try:
                    rec = _run_variant(device, cell_id, scn, variant, tt_x, x, ref, launches)
                except Exception as err:  # noqa: BLE001
                    rec = {"cell": cell_id, "variant": variant, "error": f"{type(err).__name__}: {err}"[:500]}
                rec["pass"] = p
                rec["tag"] = tag
                with out_path.open("a") as fh:
                    fh.write(json.dumps(rec, default=str) + "\n")
                ns = rec.get("ns")
                print(
                    f"ROW {cell_id:6s} {variant:9s} pass={p} ns={ns if ns is None else round(ns)} "
                    f"exact={rec.get('exact')} cores={rec.get('num_cores')} max_tiles={rec.get('max_tiles')} "
                    f"rows={rec.get('max_rows_touched')} segs={rec.get('segments')} block={rec.get('block')} "
                    f"cb={rec.get('checkerboard')} regime={rec.get('regime')} why={rec.get('why')} "
                    f"err={rec.get('error')}",
                    flush=True,
                )
                if "error" in rec or (variant != "stock" and rec.get("exact") is False):
                    failures.append((cell_id, variant, rec.get("error"), rec.get("why")))
        ttnn.deallocate(tt_x)
    assert not failures, failures
