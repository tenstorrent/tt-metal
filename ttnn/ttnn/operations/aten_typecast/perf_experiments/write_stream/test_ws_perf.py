# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""write_stream device timing. One launch per (case, variant), no warm-up (device kernel time has no warm-up
transient); every launch is checked EXACT against torch on an output prefilled with a sentinel. Perf is reported,
never asserted.

Per launch:
  dkd       DEVICE KERNEL DURATION [ns] (ReadDeviceProfiler; every core on its own wall clock)
  real_go   offset-corrected makespan from the go signal: max over cores of (real start + own-clock duration), the
            real start from the skew_placement probe map (chip 5, skew_map.json "real")
  real_run  max(end - theta) - min(start - theta) over the op's cores (offset-corrected, theta = per-core clock offset)
  per core  start / BRISC end / NCRISC end (offset-corrected, ns after the op's earliest corrected start)

Env:
  WS_VARIANTS=a,b,...   variants (ws_bench.VARIANTS), in this order; WS_REVERSE=1 reverses them
  WS_CASES=name,...     cases (CASES below)
  WS_TAG=<tag>          results/perf_<tag>.json
  WS_ABLATE=compute+reads   op_pd.ABLATE for the launch (stubbed payloads; exact check skipped)
  WS_ROUNDS=n           rounds; odd rounds run the variants in reverse order (A B, then B A)
  WS_WARMUP=0           skip the one discarded launch per case
Run: CHIP=5 scripts/run_safe_pytest.sh <this file> --import-mode=prepend
"""

import os

HERE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")
os.environ.setdefault("TT_METAL_PROFILER_DIR", os.path.join(HERE_DIR, "results", "prof"))

import csv
import io
import json
import socket
import sys
from collections import defaultdict
from pathlib import Path

import pytest
import ttnn
from loguru import logger

sys.path.insert(0, HERE_DIR)
import ws_bench  # noqa: E402

from ttnn.operations.aten_typecast import aten_typecast_program_descriptor as op_pd  # noqa: E402

RESULTS = Path(HERE_DIR) / "results"
_KEY = "DEVICE KERNEL DURATION [ns]"

# (name, shape, src, dst[, "l1" output])
CASES = [
    ("64x4096_f32_f32", (64, 4096), "float32", "float32"),  # focus (golden), 256 tiles, 86 cores, 3 / core
    ("3072_bf16_f32", (1, 128, 3072), "bfloat16", "float32"),  # focus (golden), write-heavy, 384 tiles
    ("grid_i64_i32", (2, 3, 64, 512), "int64", "int32"),  # focus, 192 tiles, 4 KB writes
    ("grid_f32_bf16", (2, 3, 64, 512), "float32", "bfloat16"),
    ("grid_bf16_f32", (2, 3, 64, 512), "bfloat16", "float32"),
    ("grid_i32_i16", (2, 3, 64, 512), "int32", "int16"),
    ("1024_f32_bf16", (1, 128, 1024), "float32", "bfloat16"),
    ("3072_f32_bf16_l1", (1, 128, 3072), "float32", "bfloat16", "l1"),
    ("3x50x200_i32_bf16", (3, 50, 200), "int32", "bfloat16"),
    ("2048sq_bf16_f32", (1, 1, 2048, 2048), "bfloat16", "float32"),  # multi-block
    # tile counts with 3 tiles per core (the only count in 2..4 whose contiguous ranges straddle the DRAM columns)
    ("64x4096_bf16_f32", (64, 4096), "bfloat16", "float32"),
    ("64x4096_f32_bf16", (64, 4096), "float32", "bfloat16"),
    ("64x4096_f32_f32_l1", (64, 4096), "float32", "float32", "l1"),
    ("300t_f32_bf16", (1, 1, 96, 3200), "float32", "bfloat16"),  # 300 tiles, 100 cores, groups of 38 / 37 pages
    # ragged correctness: 643 tiles -> 5 / core in blocks 2, 2, 1, last core 3 (partial final block)
    ("ragged_f32_bf16", (1, 1, 32, 643 * 32), "float32", "bfloat16"),
]
_sel = os.environ.get("WS_CASES")
if _sel:
    CASES = [c for c in CASES if c[0] in _sel.split(",")]


def _variants():
    sel = os.environ.get("WS_VARIANTS")
    vs = sel.split(",") if sel else ["base", "ws_off"]
    return vs[::-1] if os.environ.get("WS_REVERSE") == "1" else vs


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


class _Log:
    """Incremental reader of the device log: the rows appended since the last call, newest run host ID only."""

    def __init__(self):
        self.path = Path(os.environ["TT_METAL_PROFILER_DIR"]) / ".logs" / "profile_log_device.csv"
        self.off = self.path.stat().st_size if self.path.exists() else 0
        self.freq = None

    def mark(self):
        self.off = self.path.stat().st_size if self.path.exists() else 0

    def newest(self):
        with open(self.path) as f:
            hdr = f.readline()
            if self.freq is None:
                self.freq = float(hdr.split("CHIP_FREQ[MHz]:")[1].split(",")[0])
            size = self.path.stat().st_size
            if size < self.off:
                self.off = 0
            if self.off > 0:
                f.seek(self.off)
            text = f.read()
        st, en = defaultdict(dict), defaultdict(dict)
        for r in csv.reader(io.StringIO(text)):
            if len(r) < 12 or not r[10].strip().endswith("-KERNEL"):
                continue
            try:
                op = int(r[7])
                c = (int(r[1]), int(r[2]))
                t = int(r[5])
            except ValueError:
                continue
            risc = r[3].strip()
            if r[11].strip() == "ZONE_START":
                st[op][c] = min(st[op].get(c, t), t)
            else:
                en[op][(c, risc)] = max(en[op].get((c, risc), 0), t)
        op = max(st)
        return st[op], en[op]


def _analyze(log, info):
    px, py = ws_bench.physmap()
    p2l = {(x, y): (lx, ly) for lx, x in enumerate(px) for ly, y in enumerate(py)}
    sk = json.loads(ws_bench.SKEW_MAP.read_text())
    theta = {tuple(map(int, k.split(","))): v for k, v in sk["theta"].items()}
    real = {tuple(map(int, k.split(","))): v for k, v in sk["real"].items()}
    st, en = log.newest()
    k = 1000.0 / log.freq
    cores = {p2l[c]: s for c, s in st.items() if c in p2l}
    assert set(cores) == {tuple(r["core"]) for r in info["ranges"]}, "device log cores != the variant's core set"
    end = {}
    for (c, risc), t in en.items():
        if c in p2l:
            end.setdefault(p2l[c], {})[risc] = t
    cs = {c: s - theta[c] for c, s in cores.items()}
    t0 = min(cs.values())
    rows = []
    for r in info["ranges"]:
        c = tuple(r["core"])
        e = end[c]
        rows.append(
            {
                "core": c,
                "px": px[c[0]],
                "py": py[c[1]],
                "banks": [p % info["nb"] for p in r["pages"]],
                "start": (cs[c] - t0) * k,
                "brisc": (e.get("BRISC", 0) - theta[c] - t0) * k,
                "ncrisc": (e.get("NCRISC", 0) - theta[c] - t0) * k,
                "end": (max(e.values()) - theta[c] - t0) * k,
                "dur": (max(e.values()) - cores[c]) * k,
            }
        )
    real_go = max(real[r["core"]] * k + r["dur"] for r in rows)
    real_run = max(r["end"] for r in rows)
    return real_go, real_run, rows


def test_ws_perf(device):
    from eval.golden_tests.aten_typecast.helpers import (
        HOLDER,
        check_exact,
        create_ttnn_input_tensor,
        make_input,
        pytorch_aten_typecast,
        to_holder,
    )

    ablate = os.environ.get("WS_ABLATE", "")
    op_pd.ABLATE = ablate
    arch = str(device.arch()).split(".")[-1]
    log = None
    rows = []
    failures = []
    for name, shape, src, dst, *out_mem in CASES:
        mem = ttnn.L1_MEMORY_CONFIG if out_mem == ["l1"] else None
        x = make_input(shape, src, dst, seed=0)
        expected = pytorch_aten_typecast(x, dst)
        tx = create_ttnn_input_tensor(to_holder(x), device, dtype=HOLDER[src], layout=ttnn.TILE_LAYOUT)
        if os.environ.get("WS_WARMUP", "1") == "1":
            # one discarded launch per case: the first launch on a freshly written input runs slow on some cells
            # (measured: grid_i64_i32 4278 / 4544 ns as the first variant vs ~3.9 us for every later one)
            wout = ws_bench.prefilled_output(shape, dst, device, memory_config=mem)
            ttnn.deallocate(ws_bench.run(tx, wout, src, dst, _variants()[0]))
            ttnn.synchronize_device(device)
        rounds = int(os.environ.get("WS_ROUNDS", "1"))
        for rnd in range(rounds):
            for variant in _variants() if rnd % 2 == 0 else _variants()[::-1]:
                out = ws_bench.prefilled_output(shape, dst, device, memory_config=mem)
                info = ws_bench.core_info(tx, out, variant)
                ttnn.synchronize_device(device)
                _read_ns(device)  # flush: the window then holds exactly this launch
                if log is None:
                    log = _Log()
                log.mark()
                out = ws_bench.run(tx, out, src, dst, variant)
                ttnn.synchronize_device(device)
                ns = _read_ns(device)
                real_go, real_run, cores = _analyze(log, info)
                ok = True
                if not ablate:
                    try:
                        check_exact(
                            out, expected, x=x, shape=list(shape), dtype=HOLDER[dst], expected_layout=ttnn.TILE_LAYOUT
                        )
                    except Exception as e:  # noqa: BLE001 — record and keep measuring; asserted below
                        ok = False
                        failures.append(f"{name} {variant}: {str(e)[:300]}")
                rows.append(
                    {
                        "case": name,
                        "variant": variant,
                        "round": rnd,
                        "ns": ns,
                        "real_go": real_go,
                        "real_run": real_run,
                        "exact": ok,
                        "ablate": ablate,
                        "cores": cores,
                    }
                )
                logger.info(
                    f"{name:20s} {variant:12s} dkd={ns:7.0f} real_go={real_go:7.0f} real_run={real_run:7.0f} "
                    f"exact={ok}"
                )
                ttnn.deallocate(out)
        ttnn.deallocate(tx)
    RESULTS.mkdir(exist_ok=True)
    tag = os.environ.get("WS_TAG", "run")
    (RESULTS / f"perf_{tag}.json").write_text(
        json.dumps(
            {"box": socket.gethostname(), "arch": arch, "chip": os.environ.get("CHIP"), "ablate": ablate, "rows": rows}
        )
    )
    import statistics

    lines = [f"write_stream tag={tag} box={socket.gethostname()} arch={arch} ablate={ablate or '-'} (median of rounds)"]
    by_case = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_case[r["case"]][r["variant"]].append(r)
    for case, d in by_case.items():
        med = {
            v: (statistics.median(r["ns"] for r in rs), statistics.median(r["real_go"] for r in rs))
            for v, rs in d.items()
        }
        base = med.get("base")
        cells = []
        for v, (ns, go) in med.items():
            delta = f"({100 * (ns - base[0]) / base[0]:+.1f}%)" if base and v != "base" else ""
            cells.append(f"{v}={ns:.0f}{delta}/go{go:.0f}")
        lines.append(f"  {case:20s} " + "  ".join(cells))
    print("\n".join(lines))
    logger.info("\n" + "\n".join(lines))
    assert not failures, "correctness failures:\n" + "\n".join(failures)
