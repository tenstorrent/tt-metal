# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Layout::ROW_MAJOR data as flat tiles (`flat_tiles`) vs tilize -> compute -> untilize (`tilize_untilize`).

See ttnn/ttnn/operations/examples/row_major_flat_tiles/README.md.

    # both variants of both cases match torch; flat_tiles refuses a reduce whose W is not a multiple of 1024
    scripts/run_safe_pytest.sh --run-all \\
        tests/ttnn/unit_tests/operations/examples/test_row_major_flat_tiles.py -k "correctness or refuses"

    # the reduce datapath / read-order knobs, every combination, against torch
    scripts/run_safe_pytest.sh --run-all \\
        tests/ttnn/unit_tests/operations/examples/test_row_major_flat_tiles.py::test_row_major_flat_tiles_reduce_knobs

    # predefined sweep (device kernel duration per case x op x shape x variant + a reduce ablation): a measurement sweep,
    # skipped unless RMFT_SWEEPS=1 (or EXAMPLES_SWEEPS=1); printed, written to a file only when RMFT_REPORT names one
    RMFT_SWEEPS=1 RMFT_REPORT=ttnn/ttnn/operations/examples/row_major_flat_tiles/report_wh_n150.md \\
        scripts/run_safe_pytest.sh --run-all \\
        tests/ttnn/unit_tests/operations/examples/test_row_major_flat_tiles.py::test_row_major_flat_tiles_device_perf

    # helps / does-not-help regimes (asserted on the architectures they were measured on, logged elsewhere)
    scripts/run_safe_pytest.sh --run-all \\
        tests/ttnn/unit_tests/operations/examples/test_row_major_flat_tiles.py::test_row_major_flat_tiles_regimes
"""

import os

# In-process device profiler (all three, before the device opens) + quiet C++ logger.
os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")

import socket
import statistics
from pathlib import Path

import pytest
import torch
import ttnn
from loguru import logger

from tests.ttnn.unit_tests.operations.examples.perf_test_utils import (
    arch_label,
    check_regime,
    chip_freq_mhz,
    grid_cores,
    grid_xy,
    interleaved_ns,
    require_cores,
    sweep_gate,
)
from ttnn.operations.examples.row_major_flat_tiles import (
    PIECE_ORDERS,
    VARIANTS,
    cb_bytes,
    flat_mode,
    flat_tiles_applicable,
    l1_sharded_memory_config,
    resolve_reduce_algo,
    row_major_flat_tiles,
    work_split,
)

BASELINE, LEVER = VARIANTS


def _make_input(device, h, w, seed=0, sticks_per_core=None):
    """DRAM interleaved input, or HEIGHT_SHARDED L1 with S = sticks_per_core sticks per Tensix core."""
    torch.manual_seed(seed)
    torch_input = torch.randn((h, w), dtype=torch.float32).to(torch.bfloat16)
    memory_config = (
        ttnn.DRAM_MEMORY_CONFIG if sticks_per_core is None else l1_sharded_memory_config(device, h, w, sticks_per_core)
    )
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=memory_config,
    )
    return tt_input, torch_input


def _reference(case, torch_input, op="relu", reps=1, **_):
    x = torch_input.float()
    if case == "reduce":
        return x - x.mean(dim=1, keepdim=True)
    for _ in range(reps):
        x = torch.relu(x) if op == "relu" else torch.nn.functional.gelu(x)
    return x


def _tolerance(case, op="relu", reps=1, **_):
    """(rtol, atol) vs the fp32 torch reference, identical for both variants. relu: bit-exact (relu applied
    any number of times is relu); gelu: the SFPU approximation with a bf16 round per pass, so the error
    grows with reps; reduce: bf16 out (8-bit mantissa) minus a bf16 mean."""
    if case == "reduce":
        return 0.01, 0.02
    return (0.0, 0.0) if op == "relu" else (0.02, 0.03 * reps)


def _run(tt_input, case, variant, **kw):
    return ttnn.to_torch(row_major_flat_tiles(tt_input, case=case, variant=variant, **kw))


def _check(tt_input, torch_input, case, variant, **kw):
    out = _run(tt_input, case, variant, **kw)
    ref = _reference(case, torch_input, **kw)
    rtol, atol = _tolerance(case, **kw)
    if rtol == 0.0 and atol == 0.0:
        ok = torch.equal(out.float(), ref.to(torch.bfloat16).float())
    else:
        ok = torch.allclose(out.float(), ref, rtol=rtol, atol=atol)
    diff = (out.float() - ref).abs()
    assert ok, (
        f"{case}/{variant} {kw} {list(torch_input.shape)}: max |diff| {diff.max().item():.4f} "
        f"at {divmod(int(diff.argmax()), torch_input.shape[1])} (rtol {rtol}, atol {atol})"
    )
    return out


def _label(case, kw):
    if case == "reduce":
        return "x - mean"
    reps = kw.get("reps", 1)
    return kw.get("op", "relu") + (f" x{reps}" if reps > 1 else "")


# ---------------------------------------------------------------------------------------
# Correctness (the only pass/fail)
# ---------------------------------------------------------------------------------------

# (case, H, W, kwargs)
_CORRECTNESS = [
    ("eltwise", 32, 64, {"op": "relu"}),
    ("eltwise", 32, 1024, {"op": "relu"}),
    ("eltwise", 96, 1056, {"op": "relu"}),
    ("eltwise", 2048, 4096, {"op": "relu"}),
    ("eltwise", 64, 1024, {"op": "relu", "reps": 4}),
    ("eltwise", 64, 1024, {"op": "gelu"}),
    ("eltwise", 32, 96, {"op": "gelu"}),
    ("reduce", 32, 1024, {}),
    ("reduce", 64, 2048, {}),
    ("reduce", 96, 4096, {}),
    ("reduce", 32, 8192, {}),
    ("reduce", 2048, 1024, {}),
    ("reduce", 64, 1536, {}),  # baseline only: flat_tiles refuses W % 1024 != 0
]


def _cid(c):
    case, h, w, kw = c
    return f"{case}{'_' + _label(case, kw).replace(' ', '') if case == 'eltwise' else ''}_{h}x{w}"


@pytest.mark.parametrize("cfg", _CORRECTNESS, ids=[_cid(c) for c in _CORRECTNESS])
def test_row_major_flat_tiles_correctness(device, cfg):
    """Every applicable variant matches torch; eltwise flat_tiles is bit-identical to the baseline; a
    second in-kernel repeat gives the same answer."""
    case, h, w, kw = cfg
    tt_input, torch_input = _make_input(device, h, w)
    outs = {}
    for variant in VARIANTS:
        if variant == LEVER and not flat_tiles_applicable(case, w)[0]:
            continue
        outs[variant] = _check(tt_input, torch_input, case, variant, **kw)
    if case == "eltwise":
        assert torch.equal(outs[BASELINE], outs[LEVER]), "eltwise: flat_tiles differs from tilize_untilize"
    if h <= 96:
        for variant in outs:
            _check(tt_input, torch_input, case, variant, kernel_iters=2, **kw)


@pytest.mark.parametrize("w", [1024, 4096])
def test_row_major_flat_tiles_reduce_knobs(device, w):
    """Both reduce datapaths on both variants, both read orders and a non-default block on flat_tiles."""
    tt_input, torch_input = _make_input(device, 64, w)
    for algo in ("accumulate", "reduce_tile"):
        _check(tt_input, torch_input, "reduce", BASELINE, reduce_algo=algo)
        for order in PIECE_ORDERS:
            _check(tt_input, torch_input, "reduce", LEVER, reduce_algo=algo, piece_order=order)
    _check(tt_input, torch_input, "reduce", LEVER, rows_per_block_override=2)


# (H, W, S sticks per Tensix core): l1_sharded reduce, every flat mode, partial tile-rows (S % 32) and units
_L1_CORRECTNESS = [
    (32, 4096, 1),  # whole, 1 stick per Tensix core (31 zero rows in the baseline's tile-row)
    (64, 1024, 32),  # whole, one full tile-row per Tensix core
    (96, 8192, 3),  # whole, S % 32 != 0
    (256, 8, 128),  # narrow, 1 flat tile per Tensix core (a partial unit)
    (2048, 8, 1024),  # narrow, 8 flat tiles = 1 whole unit
    (4096, 16, 2048),  # narrow, 32 flat tiles = 2 units
    (384, 16, 192),  # narrow, 3 flat tiles (partial unit)
    (64, 544, 8),  # padded, 1 flat tile per stick
    (32, 96, 1),  # padded, 1 stick per Tensix core
    (64, 1056, 2),  # padded, 2 flat tiles per stick
]


@pytest.mark.parametrize("cfg", _L1_CORRECTNESS, ids=[f"{h}x{w}_s{s}" for h, w, s in _L1_CORRECTNESS])
def test_row_major_flat_tiles_l1_correctness(device, cfg):
    """l1_sharded reduce: both variants match torch, and a second in-kernel repeat gives the same answer."""
    h, w, s = cfg
    tt_input, torch_input = _make_input(device, h, w, sticks_per_core=s)
    for variant in VARIANTS:
        _check(tt_input, torch_input, "reduce", variant)
        _check(tt_input, torch_input, "reduce", variant, kernel_iters=2)


@pytest.mark.parametrize("w", [1056, 1536, 3072 + 32])
def test_row_major_flat_tiles_refuses_partial_flat_rows(device, w, expect_error):
    """flat_tiles refuses a per-row reduction whose W is not a multiple of 1024, and says why."""
    tt_input, _ = _make_input(device, 32, w)
    with expect_error(ValueError, "not a multiple of 1024"):
        row_major_flat_tiles(tt_input, case="reduce", variant=LEVER)


# ---------------------------------------------------------------------------------------
# Measurement sweep (opt-in) -> printed report, written to RMFT_REPORT when set
# ---------------------------------------------------------------------------------------

_SWEEP_ROWS = (32, 512, 2048, 8192)  # 1 tile-row (1 Tensix core) .. 256 tile-rows (4 per Tensix core on 8x8)
# (case, kwargs, widths): relu x16 = sixteen relu passes in DEST per tile (compute per element knob);
# W = 1536 is the reduce width flat_tiles refuses
_SWEEP = [
    ("eltwise", {"op": "relu"}, (64, 1024, 4096)),
    ("eltwise", {"op": "gelu"}, (64, 1024, 4096)),
    ("eltwise", {"op": "relu", "reps": 16}, (1024, 4096)),
    ("reduce", {}, (1024, 2048, 4096, 8192, 1536)),
]
# Reduce ablation: (H, W) cells x (label, variant, kwargs)
_ABLATION_CELLS = ((32, 1024), (32, 2048), (32, 4096), (32, 8192), (2048, 4096), (8192, 8192))
_ABLATION = [
    ("tilize_untilize accumulate", BASELINE, {"reduce_algo": "accumulate"}),
    ("tilize_untilize reduce_tile", BASELINE, {"reduce_algo": "reduce_tile"}),
    ("flat_tiles accumulate row", LEVER, {"reduce_algo": "accumulate", "piece_order": "row"}),
    ("flat_tiles accumulate interleaved", LEVER, {"reduce_algo": "accumulate", "piece_order": "interleaved"}),
    ("flat_tiles reduce_tile interleaved", LEVER, {"reduce_algo": "reduce_tile", "piece_order": "interleaved"}),
]


def _env_ints(name, default):
    value = os.environ.get(name)
    return tuple(int(v) for v in value.split(",")) if value else default


def _sweep_plan():
    """(plan, custom): the predefined sweep, or one case from the CLI overrides (RMFT_CASE + RMFT_OP / RMFT_REPS /
    RMFT_REDUCE_ALGO / RMFT_PIECE_ORDER), over RMFT_ROWS x RMFT_WIDTHS when given."""
    rows = _env_ints("RMFT_ROWS", _SWEEP_ROWS)
    case = os.environ.get("RMFT_CASE", "")
    if not case:
        return [(c, kw, rows, _env_ints("RMFT_WIDTHS", widths)) for c, kw, widths in _SWEEP], False
    kw = {}
    if case == "eltwise":
        kw = {"op": os.environ.get("RMFT_OP", "relu"), "reps": int(os.environ.get("RMFT_REPS", "1"))}
    else:
        kw = {
            "reduce_algo": os.environ.get("RMFT_REDUCE_ALGO", "auto"),
            "piece_order": os.environ.get("RMFT_PIECE_ORDER", PIECE_ORDERS[0]),
        }
    widths = _env_ints("RMFT_WIDTHS", (1024, 4096))
    return [(case, kw, rows, widths)], True


def _measure_cell(device, case, h, w, entries, trials, kernel_iters, sticks_per_core=None):
    """entries: [(label, variant, kwargs)]; correctness-gate each, then interleaved device kernel ns (median)."""
    tt_input, torch_input = _make_input(device, h, w, sticks_per_core=sticks_per_core)
    for _, variant, kw in entries:
        _check(tt_input, torch_input, case, variant, kernel_iters=kernel_iters, **kw)
    runners = {
        label: (
            lambda v=variant, kw=kw: row_major_flat_tiles(
                tt_input, case=case, variant=v, kernel_iters=kernel_iters, **kw
            )
        )
        for label, variant, kw in entries
    }
    samples = interleaved_ns(device, runners, trials=trials, warmup=1, per_launch_divisor=kernel_iters)
    return {label: statistics.median(v) for label, v in samples.items()}


@sweep_gate("RMFT_SWEEPS")
def test_row_major_flat_tiles_device_perf(device):
    """Correctness-gate every variant of every cell, then measure device kernel duration; perf never fails a test.

    A measurement sweep: skipped unless RMFT_SWEEPS=1 (the CLI sets it) or EXAMPLES_SWEEPS=1. Logged; written to
    a file only when RMFT_REPORT is a non-empty path."""
    selected = tuple(os.environ.get("RMFT_VARIANTS", ",".join(VARIANTS)).split(","))
    trials = int(os.environ.get("RMFT_TRIALS", "1"))
    kernel_iters = int(os.environ.get("RMFT_KERNEL_ITERS", "1"))
    plan, custom = _sweep_plan()

    rows_out = []
    for case, kw, rows, widths in plan:
        for w in widths:
            for h in rows:
                entries = [(v, v, kw) for v in selected if v == BASELINE or flat_tiles_applicable(case, w)[0]]
                med = _measure_cell(device, case, h, w, entries, trials, kernel_iters)
                rows_out.append((case, kw, h, w, len(work_split(device, h // 32)), med))

    x, y = grid_xy(device)
    freq = chip_freq_mhz()
    header = (
        f"box={socket.gethostname()}  arch={arch_label(device)}  grid={x}x{y}  "
        f"clock={f'{freq:.0f}' if freq else 'unknown'} MHz  N={trials} ({'median' if trials > 1 else 'single pass'})  "
        f"kernel-iters={kernel_iters} ({'per-launch latency' if kernel_iters == 1 else 'steady-state'})"
    )
    lines = [
        "# row_major_flat_tiles — tilize_untilize vs flat_tiles",
        "",
        header,
        "",
        "Interleaved DRAM ROW_MAJOR bf16 [H, W] in and out. Tile-rows (32 sticks) split in contiguous ranges over "
        "min(H / 32, grid) Tensix cores, identical for both variants. GB/s = (bytes read + bytes written) / time "
        "(baseline / lever). CB KB = circular buffers per Tensix core. Reduce datapath = the one each variant "
        "runs (`resolve_reduce_algo`).",
        "",
        "| Case | Op | H | W | Tensix cores | tilize_untilize ns | flat_tiles ns | speedup | GB/s | CB KB base / lever | reduce datapath base / lever |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for case, kw, h, w, cores, med in rows_out:
        base, lever = med.get(BASELINE), med.get(LEVER)
        applicable = flat_tiles_applicable(case, w)[0]
        nbytes = 2 * h * w * 2
        gbs = " / ".join(f"{nbytes / v:.1f}" for v in (base, lever) if v)
        if not applicable:
            lever_cell, speed = "n/a (W % 1024 != 0: refused)", ""
        else:
            lever_cell = f"{lever:.0f}" if lever else ""
            speed = f"{base / lever:.2f}x" if base and lever else ""
        lever_kb = f"{cb_bytes(case, LEVER, w) // 1024}" if applicable else "-"
        algo = (
            f"{resolve_reduce_algo(BASELINE, w, kw.get('reduce_algo', 'auto'))} / "
            f"{resolve_reduce_algo(LEVER, w, kw.get('reduce_algo', 'auto')) if applicable else '-'}"
            if case == "reduce"
            else ""
        )
        lines.append(
            f"| {case} | {_label(case, kw)} | {h} | {w} | {cores} | {f'{base:.0f}' if base else ''} | {lever_cell} | "
            f"{speed} | {gbs} | {cb_bytes(case, BASELINE, w) // 1024} / {lever_kb} | {algo} |"
        )
    if not custom and selected == VARIANTS and kernel_iters == 1:
        lines += _ablation_table(device, trials)
    report = "\n".join(lines) + "\n"
    logger.info("\n" + report)
    path = os.environ.get("RMFT_REPORT", "")
    if path:
        Path(path).write_text(report)
        logger.info(f"report written to {path}")


# l1_sharded reduce sweep: (H, W, S sticks per Tensix core) -> H / S Tensix cores (<= 64: fits WH B0 and BH)
_L1_SWEEP = [
    # whole (W % 1024 == 0): few sticks per Tensix core -> the baseline's tile-row is mostly zero rows
    (32, 4096, 1),
    (64, 8192, 1),
    (256, 4096, 4),
    (512, 2048, 8),
    (2048, 2048, 32),
    (8192, 1024, 128),
    # narrow (W divides 16): the baseline's tiles are mostly zero columns; S_j / E_j built per launch
    (8192, 8, 128),
    (32768, 8, 512),
    (65536, 8, 1024),
    (4096, 16, 64),
    (8192, 16, 128),
    (32768, 16, 512),
    (131072, 16, 2048),
    # padded (any other W): ceil(W / 1024) flat tiles per stick, zero tail
    (64, 544, 1),
    (256, 544, 4),
    (512, 544, 8),
    (1024, 544, 16),
    (2048, 544, 32),
    (64, 1056, 1),
    (512, 1056, 8),
    (2048, 1056, 32),
    (64, 96, 1),
    (512, 96, 8),
    (2048, 96, 32),
]


def _l1_cells():
    value = os.environ.get("RMFT_L1_CELLS")
    if not value:
        return _L1_SWEEP
    return [tuple(int(x) for x in cell.split(":")) for cell in value.split(",")]


@sweep_gate("RMFT_SWEEPS")
def test_row_major_flat_tiles_l1_device_perf(device):
    """l1_sharded reduce: correctness-gate both variants per cell, then device kernel ns (median); never fails on perf.

    Skipped unless RMFT_SWEEPS=1 or EXAMPLES_SWEEPS=1; RMFT_L1_CELLS="H:W:S,..." replaces the cells. Logged; written
    to RMFT_L1_REPORT when it names a file."""
    trials = int(os.environ.get("RMFT_TRIALS", "3"))
    x, y = grid_xy(device)
    lines = [
        "# row_major_flat_tiles — l1_sharded reduce (x - mean_row), tilize_untilize vs flat_tiles",
        "",
        "HEIGHT_SHARDED L1 ROW_MAJOR bf16 [H, W] in and out, S sticks per Tensix core, H / S Tensix cores. "
        "Baseline: stage each shard into 32-stick tile-rows (zero rows past S, zero columns past W), tilize, "
        "REDUCE_ROW mean, subtract, untilize, copy back. Lever: flat tiles in the mode W picks.",
        "",
        "| H | W | S | Tensix cores | flat mode | tilize_untilize ns | flat_tiles ns | speedup |",
        "|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for h, w, s in _l1_cells():
        entries = [(v, v, {}) for v in VARIANTS]
        med = _measure_cell(device, "reduce", h, w, entries, trials, 1, sticks_per_core=s)
        base, lever = med[BASELINE], med[LEVER]
        lines.append(
            f"| {h} | {w} | {s} | {h // s} | {flat_mode(w)} | {base:.0f} | {lever:.0f} | {base / lever:.2f}x |"
        )
    # chip_freq_mhz reads the profiler log's header, which exists only after the first profiler read
    freq = chip_freq_mhz()
    lines[2:2] = [
        f"box={socket.gethostname()}  arch={arch_label(device)}  grid={x}x{y}  "
        f"clock={f'{freq:.0f}' if freq else 'unknown'} MHz  N={trials} (median)  kernel-iters=1 (per-launch latency)",
        "",
    ]
    report = "\n".join(lines) + "\n"
    logger.info("\n" + report)
    path = os.environ.get("RMFT_L1_REPORT", "")
    if path:
        Path(path).write_text(report)
        logger.info(f"report written to {path}")


def _ablation_table(device, trials):
    """Reduce case: each variant on each datapath, flat_tiles with both read orders."""
    lines = [
        "",
        "## Reduce ablation: datapath and read order",
        "",
        "`accumulate` = pairwise add_tiles in DEST + SFPU within-tile collapse + x 1/W (one collapse per output); "
        "`reduce_tile` = FPU reduce_tile per tile with a scaler tile. flat_tiles produces one mean per row (32 per "
        "tile-row), the baseline one per tile-row. Read order (flat_tiles): `row` = a stick's Wf flat tiles back to "
        "back (Wf consecutive 2 KB transfers to one DRAM bank), `interleaved` = flat-tile column by column across "
        "the block's sticks. ns, median.",
        "",
        "| H | W | Wf | Tensix cores | " + " | ".join(label for label, _, _ in _ABLATION) + " |",
        "|---:|---:|---:|---:|" + "---:|" * len(_ABLATION),
    ]
    for h, w in _ABLATION_CELLS:
        med = _measure_cell(device, "reduce", h, w, _ABLATION, max(trials, 3), 1)
        lines.append(
            f"| {h} | {w} | {w // 1024} | {len(work_split(device, h // 32))} | "
            + " | ".join(f"{med[label]:.0f}" for label, _, _ in _ABLATION)
            + " |"
        )
    return lines


# ---------------------------------------------------------------------------------------
# Regimes (asserted): speedup = tilize_untilize ns / flat_tiles ns, interleaved A,B,A,B... trials,
# verdict from `perf_test_utils.check_regime`. The bound is derived from the speedup measured on the
# architecture the test runs on ("helps": half the measured gain but never closer than 10% to it;
# "does_not_help": <= max(1.0, 1.10 x the highest measured value); "measure": logged only). An
# architecture with no measured value is logged, not asserted. "bh": BH p150b 11x10 = 110 Tensix cores,
# 1350 MHz, bh-50 (reservation 188663); "wh": Wormhole B0 n150, 8x8 grid, 1000 MHz (bgd-lab-22); both the
# min-max of the regime test's median over 3 runs. Same verdicts on both boards; the 1-flat-tile reduce
# (measure) gains 1.08x on WH but loses on BH (0.83x).
# ---------------------------------------------------------------------------------------

_REGIME_TRIALS = 7

# (id, case, H, W, kwargs, kind, measured speedup)
_REGIMES = [
    # one tile-row on one Tensix core: tilize + untilize (~170 ns per tile WH B0, ~65-76 ns BH p150b) are a large
    # share of the core's time
    ("helps_eltwise_relu_32x4096", "eltwise", 32, 4096, {"op": "relu"}, "helps", {"bh": 1.44, "wh": (1.595, 1.597)}),
    (
        "helps_eltwise_relu_512x4096",
        "eltwise",
        512,
        4096,
        {"op": "relu"},
        "helps",
        {"bh": (1.36, 1.37), "wh": (1.40, 1.41)},
    ),
    # sixteen relu passes per tile: the saved tilize / untilize is a small share of the compute
    (
        "does_not_help_eltwise_relu_x16_32x4096",
        "eltwise",
        32,
        4096,
        {"op": "relu", "reps": 16},
        "does_not_help",
        {"bh": 1.03, "wh": 1.05},
    ),
    # 64 Tensix cores, DRAM-bound (~190 GB/s read + write WH, ~410 GB/s BH): compute was never the limit
    (
        "does_not_help_eltwise_relu_2048x4096",
        "eltwise",
        2048,
        4096,
        {"op": "relu"},
        "does_not_help",
        {"bh": 1.01, "wh": (1.01, 1.02)},
    ),
    ("helps_reduce_32x8192", "reduce", 32, 8192, {}, "helps", {"bh": 1.42, "wh": (1.85, 1.85)}),
    ("helps_reduce_512x4096", "reduce", 512, 4096, {}, "helps", {"bh": (1.24, 1.25), "wh": (1.26, 1.29)}),
    # one flat tile per row: 32 outputs per tile-row instead of 1 eat most of the saving (WH), all of it (BH)
    ("measure_reduce_32x1024", "reduce", 32, 1024, {}, "measure", {"bh": 0.83, "wh": (1.08, 1.08)}),
    (
        "does_not_help_reduce_8192x8192",
        "reduce",
        8192,
        8192,
        {},
        "does_not_help",
        {"bh": (0.98, 0.99), "wh": (1.00, 1.01)},
    ),
]


def _assert_regime(device, rid, kind, measured, tt_input, torch_input, case, kw, detail):
    """Correctness-check both variants, then interleaved A/B of tilize_untilize vs flat_tiles; verdict from check_regime."""
    for variant in VARIANTS:
        _check(tt_input, torch_input, case, variant, **kw)
    runners = {v: (lambda v=v: row_major_flat_tiles(tt_input, case=case, variant=v, **kw)) for v in VARIANTS}

    def measure():
        samples = interleaved_ns(device, runners, trials=_REGIME_TRIALS)
        return samples[BASELINE], samples[LEVER]

    check_regime(device, rid, kind, measured, measure, detail=detail)


@pytest.mark.parametrize("regime", _REGIMES, ids=[r[0] for r in _REGIMES])
def test_row_major_flat_tiles_regimes(device, regime):
    """Interleaved A/B of tilize_untilize vs flat_tiles, both correctness-checked first; verdict from check_regime."""
    rid, case, h, w, kw, kind, measured = regime
    tt_input, torch_input = _make_input(device, h, w)
    detail = f"{case} {_label(case, kw)} [{h}, {w}] on {len(work_split(device, h // 32))} Tensix cores"
    _assert_regime(device, rid, kind, measured, tt_input, torch_input, case, kw, detail)


# ---------------------------------------------------------------------------------------
# l1_sharded regimes (asserted): HEIGHT_SHARDED L1 reduce, S sticks per Tensix core, H / S Tensix cores
# (<= 64, so every regime runs on WH B0 8x8 and BH alike). speedup = tilize_untilize ns / flat_tiles ns,
# interleaved trials, verdict from `check_regime`. "bh": BH p150b 11x10 = 110 Tensix cores, 1350 MHz, bh-50
# (reservation 188663), min-max of three runs of this test (`report_l1_bh_p150b.md`); "wh": WH B0 n150 8x8,
# bgd-lab-22, min-max of three runs of this test (`report_l1_wh_n150.md`). Same verdicts on both boards
# except the padded S = 16 cell (BH's crossover, logged there; WH asserts its gain). WH's gains are larger
# where the baseline pads most (its tilize / reduce / untilize per padded tile cost more ns at 1000 MHz),
# and the narrow mode's per-launch constant build costs more on WH, which moves the narrow crossover to more
# sticks per Tensix core.
# ---------------------------------------------------------------------------------------

# (id, H, W, S, kind, measured)
_L1_REGIMES = [
    # 1 stick per Tensix core: the baseline's tile-row is 31 zero rows
    ("helps_l1_whole_s1_32x4096", 32, 4096, 1, "helps", {"bh": (15.57, 15.69), "wh": (23.53, 23.73)}),
    ("helps_l1_whole_s4_256x4096", 256, 4096, 4, "helps", {"bh": (7.47, 7.49), "wh": (10.39, 10.44)}),
    # a full tile-row (S = 32): only the tilize / untilize is saved
    ("helps_l1_whole_s32_2048x2048", 2048, 2048, 32, "helps", {"bh": 1.46, "wh": (1.83, 1.84)}),
    # narrow sticks (W = 8), many per Tensix core: the baseline's tiles are 3/4 zero columns
    ("helps_l1_narrow_s1024_65536x8", 65536, 8, 1024, "helps", {"bh": (4.60, 4.61), "wh": 3.78}),
    # narrow sticks, few per Tensix core: the per-launch S_j / E_j build outweighs this example's cheap baseline
    ("does_not_help_l1_narrow_s128_8192x16", 8192, 16, 128, "does_not_help", {"bh": (0.51, 0.52), "wh": 0.36}),
    # padded (W = 544), 1 stick per Tensix core
    ("helps_l1_padded_s1_64x544", 64, 544, 1, "helps", {"bh": (3.95, 4.00), "wh": (6.20, 6.24)}),
    # padded at BH's crossover: BH 0.99x (logged), WH still 1.46-1.47x (the crossover moves to more sticks on WH)
    ("l1_padded_s16_1024x544", 1024, 544, 16, {"bh": "measure", "wh": "helps"}, {"bh": 0.99, "wh": (1.46, 1.47)}),
    # padded, a full tile-row of narrow sticks: the zero tail of each flat tile costs more than the 32-row padding
    ("does_not_help_l1_padded_s32_2048x96", 2048, 96, 32, "does_not_help", {"bh": (0.29, 0.30), "wh": 0.29}),
]


@pytest.mark.parametrize("regime", _L1_REGIMES, ids=[r[0] for r in _L1_REGIMES])
def test_row_major_flat_tiles_l1_regimes(device, regime):
    """l1_sharded A/B of tilize_untilize vs flat_tiles, both correctness-checked first; verdict from check_regime."""
    rid, h, w, s, kind, measured = regime
    require_cores(device, h // s, rid)
    tt_input, torch_input = _make_input(device, h, w, sticks_per_core=s)
    detail = f"l1_sharded reduce [{h}, {w}], S = {s} sticks per Tensix core, {flat_mode(w)}, on {h // s} Tensix cores"
    _assert_regime(device, rid, kind, measured, tt_input, torch_input, "reduce", {}, detail)
