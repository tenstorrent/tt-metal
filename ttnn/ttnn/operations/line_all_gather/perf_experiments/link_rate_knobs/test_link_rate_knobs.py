# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""link_rate_knobs: (1) knob sweep on a copy of line_all_gather (focus case, ccl_perf protocol, golden check per
variant); (2) bare one-hop fabric stream GB/s per link. Run:

  LRK_OUT=<dir> scripts/run_safe_pytest.sh --no-precompile <this file> -s -k knobs
  LRK_OUT=<dir> scripts/run_safe_pytest.sh --no-precompile <this file> -s -k stream
"""

from eval.golden_tests._ccl import perf_measure  # noqa: I001 — sets the profiler env before any mesh opens
import json
import os
import sys
from pathlib import Path

import pytest
import ttnn

from eval import ccl_perf
from eval.golden_tests.line_all_gather.helpers import prepare_line_all_gather
from eval.golden_tests.line_all_gather.test_golden import _loose_cases

sys.path.insert(0, str(Path(__file__).parent))
import lag_knobs  # noqa: E402
import importlib  # noqa: E402

lag_mod = importlib.import_module("lag_knobs.line_all_gather")
from lag_knobs import line_all_gather_program_descriptor as lag_pd  # noqa: E402
from stream_bench import StreamBench  # noqa: E402

OUT = Path(os.environ.get("LRK_OUT", "/tmp/lrk"))
EXP = int(os.environ.get("LRK_EXPERIMENTS", "5"))

# name: (run_pages, group, inc_every); CB sized to 2 x group chunks
KNOB_VARIANTS = {
    "base_rp13_g4_i8": (13, 4, 8),
    "rp10_g4_i8": (10, 4, 8),
    "rp8_g4_i8": (8, 4, 8),
    "rp13_g4_i16": (13, 4, 16),
    "rp13_g4_i32": (13, 4, 32),
    "rp13_g6_i8": (13, 6, 8),
    "rp13_g8_i8": (13, 8, 8),
    "base2_rp13_g4_i8": (13, 4, 8),
}


def _mesh(cache):
    return cache.get(ttnn.FabricConfig.FABRIC_2D, (1, 4), trace_region_size=ccl_perf.TRACE_REGION_SIZE)


def _focus():
    return perf_measure.focus(_loose_cases())[0]


def test_knobs(_fabric_mesh_cache):
    mesh = _mesh(_fabric_mesh_cache)
    case = _focus()
    inputs, axes, extras = case.values
    print("focus case", case.id, inputs, axes)
    call, check = prepare_line_all_gather(inputs, mesh_device=mesh, extras=extras, op=lag_mod.line_all_gather, **axes)
    sel = os.environ.get("LRK_VARIANTS")
    names = sel.split(",") if sel else list(KNOB_VARIANTS)
    rows = {}
    for name in names:
        rp, g, inc = KNOB_VARIANTS[name]
        lag_pd.RUN_PAGES, lag_pd.MAX_GROUP, lag_pd.INC_EVERY = rp, g, inc
        lag_pd.CB_BYTES = 2 * g * 14400  # group = g at every dtype (chunk <= max payload)
        lag_mod._DESC_CACHE.clear()
        check(call())  # bit-exact vs torch.cat of the device shards, every chip
        doc = ccl_perf.run(mesh, call, experiments=EXP, out_path=OUT / f"knobs_{name}.json", label=name, dispatch=False)
        s = doc["summary"]
        rows[name] = (s["fastest"]["mean"], s["slowest"]["mean"])
        print(f"LRK knobs {name}: fastest {rows[name][0]:.2f} us slowest {rows[name][1]:.2f} us (golden exact OK)")
    print("LRK knobs summary", json.dumps(rows))


SIZES = [14144, 10880, 8704, 6528]
TARGET_BYTES = 3_450_000


def _stream_cases():
    out = []
    for land in ("l1",):
        for links in (1, 2):
            for dirs in ("one", "both"):
                for pkt in SIZES:
                    out.append((pkt, links, dirs, land))
    out += [(14144, 2, "both", "dram"), (8704, 2, "both", "dram")]
    return out


def test_stream(_fabric_mesh_cache):
    mesh = _mesh(_fabric_mesh_cache)
    plan = lag_pd.Plan(mesh, 1, 2)
    bench = StreamBench(plan)
    rows = []
    for pkt, links, dirs, land in _stream_cases():
        n = TARGET_BYTES // pkt
        call = bench.build(pkt, n, links, dirs, land)
        call()
        ttnn.synchronize_device(mesh)
        name = f"stream_p{pkt}_l{links}_{dirs}_{land}"
        doc = ccl_perf.run(
            mesh,
            call,
            experiments=int(os.environ.get("LRK_STREAM_EXP", "3")),
            out_path=OUT / f"{name}.json",
            label=name,
            dispatch=False,
        )
        s = doc["summary"]
        f, sl = s["fastest"]["mean"], s["slowest"]["mean"]
        gbs = n * pkt / (sl * 1e3)
        ns_pkt = sl * 1e3 / n
        rows.append((name, n, f, sl, gbs, ns_pkt))
        print(
            f"LRK stream {name}: n={n} fastest {f:.2f} us slowest {sl:.2f} us -> {gbs:.2f} GB/s/link, "
            f"{ns_pkt:.1f} ns/pkt (slowest)"
        )
    for r in rows:
        print("LRK stream row", r)


DOMAIN_VARIANTS = ["base_rp13_g4_i8", "rp13_g4_i16", "rp13_g4_i32"]


def test_domain(_fabric_mesh_cache):
    """One domain sweep: inc_every 8 / 16 / 32 on other LOOSE_CASES (bf16 pages, dim 3, small shard) + a tiny shard."""
    mesh = _mesh(_fabric_mesh_cache)
    cases = _loose_cases()
    picked = [(f"loose{i}", cases[i].values) for i in (3, 5, 7)]
    inputs, axes, extras = _focus().values
    picked.append(("tiny_64x1024_bf8b", (((1, 1, 64, 1024),), axes, extras)))
    picked.append(("small_256x1536_bf16", (((1, 1, 256, 1536),), {**axes, "dtype": ttnn.bfloat16}, extras)))
    rows = {}
    for cname, (inputs, axes, extras) in picked:
        print("LRK domain case", cname, inputs, axes["dtype"], axes["dim"])
        call, check = prepare_line_all_gather(
            inputs, mesh_device=mesh, extras=extras, op=lag_mod.line_all_gather, **axes
        )
        names = DOMAIN_VARIANTS if cname != "tiny_64x1024_bf8b" else DOMAIN_VARIANTS
        order = names if len(rows) % 2 == 0 else list(reversed(names))  # alternate the variant order per case
        for name in order:
            rp, g, inc = KNOB_VARIANTS[name]
            lag_pd.RUN_PAGES, lag_pd.MAX_GROUP, lag_pd.INC_EVERY = rp, g, inc
            lag_pd.CB_BYTES = 2 * g * 14400
            lag_mod._DESC_CACHE.clear()
            check(call())
            doc = ccl_perf.run(
                mesh,
                call,
                experiments=EXP,
                out_path=OUT / f"domain_{cname}_{name}.json",
                label=f"{cname}:{name}",
                dispatch=False,
            )
            s = doc["summary"]
            rows[f"{cname}:{name}"] = (s["fastest"]["mean"], s["slowest"]["mean"])
            print(
                f"LRK domain {cname} {name}: fastest {rows[f'{cname}:{name}'][0]:.2f} us "
                f"slowest {rows[f'{cname}:{name}'][1]:.2f} us (golden exact OK)"
            )
    print("LRK domain summary", json.dumps(rows))
