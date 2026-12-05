# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""MP.1 probe: what bounds ttnn.bringup.ds41.mhc_post at the packed 8192 chunk ([256, 5120] bf16 a chip, fast + v2,
feed ports beyond the 11 x 10 cap), the ffn call (norm, no feed) and the attn call (norm + feed, 2 links). An op-level
zone probe (no model load) on its own mesh: the device profiler must be on at the open (as tests/perf/
test_mhc_post_probe.py, whose helpers it uses), so each run is one fresh device open through the safe runner.

  MP1_VARIANTS=base,...   each variant: a list of KEY=VALUE environment settings joined by '+' ('base' = none), set
                          before the variant's calls with the program cache cleared (the op reads them on a cache miss)
                          or a call option 'opt:<name>=<value>' passed to the op. MP.1's own variants were temporary
                          diagnostic knobs in the fork (reads on NoC 1, columns in flight by grid row), removed after
                          the probe (BREADCRUMBS MP.1). Several env variants in one process aborted the profiler's
                          readback at the close (marker mismatch): run one env variant a process.
  MP1_CALLS=4             profiled calls a variant and site (after 2 warm-ups)
  MP1_SITES=ffn,attn

Prints per variant and site the slowest chip's span (median), and per NoC row y of that chip the latest unit
partial end (wr_partial): the units' phase by grid row.
"""

import importlib.util
import os
import statistics
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")

import torch  # noqa: E402

import ttnn  # noqa: E402

_spec = importlib.util.spec_from_file_location("mhcp", Path(__file__).with_name("test_mhc_post_probe.py"))
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)

T = 256


def _variant(v):
    env, opts = {}, {}
    if v != "base":
        for item in v.split("+"):
            if item.startswith("opt:"):
                k, val = item[4:].split("=")
                opts[k] = {"True": True, "False": False}.get(val, val)
            else:
                k, val = item.split("=")
                env[k] = val
    return env, opts


def _rows(chips, ns):
    """{y: latest wr_partial end (us from the chip's first zone)} on the slowest chip."""
    chip = max(chips, key=lambda c: max(e[3] for e in chips[c]) - min(e[3] for e in chips[c]))
    ev = chips[chip]
    t0 = min(e[3] for e in ev)
    by_y = defaultdict(float)
    for x, y, risc, cyc, zone, typ in ev:
        if zone == "wr_partial" and typ == "ZONE_END":
            by_y[int(y)] = max(by_y[int(y)], (cyc - t0) * ns / 1000)
    return dict(sorted(by_y.items()))


def test_mp1_mhc_post_probe():
    variants = os.environ.get("MP1_VARIANTS", "base").split(",")
    sites = os.environ.get("MP1_SITES", "ffn,attn").split(",")
    calls = int(os.environ.get("MP1_CALLS", "4"))
    if os.path.exists(P._CSV):
        os.remove(P._CSV)
    labels, results = [], {}
    mesh = P._open()
    try:
        nd = mesh.get_num_devices()
        ins = P._inputs(mesh, 5, T)
        feed = P._dev(torch.zeros(nd, 1, 4 * T, P.C // 4), mesh, ttnn.bfloat16)
        for v in variants:
            env, opts = _variant(v)
            saved = {k: os.environ.get(k) for k in env}
            os.environ.update(env)
            mesh.clear_program_cache()
            try:
                for site in sites:
                    for k in range(2 + calls):
                        f, x, md, wd, hc, gamma = ins
                        kw = dict(
                            stats_weight=wd,
                            compute_kernel_config=ttnn.ComputeConfigDescriptor(**P.CFG),
                            post_col=P.N,
                            comb_col=2 * P.N,
                            max_grid=P._grid(mesh),
                            fast=True,
                            v2=True,
                            **opts,
                        )
                        if site == "attn":
                            kw.update(
                                feed_output=feed,
                                feed_semaphores=P._sems(mesh),
                                feed_num_links=2,
                                feed_cluster_axis=1,
                                feed_ports_beyond=True,
                            )
                        out = ttnn.bringup.ds41.mhc_post(
                            f, x, md, md, collapse_pre=md, norm_weight=gamma, norm_eps=1e-6, **kw, **hc
                        )
                        labels.append((f"{v} {site}", k >= 2))
                    ttnn.synchronize_device(mesh)
                    got = [P._chips(t) for t in out]
                    if site == "attn":
                        got.append(P._chips(feed))
                    results[(v, site)] = got
                    ttnn.ReadDeviceProfiler(mesh)
            finally:
                for k, val in saved.items():
                    if val is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = val
    finally:
        P._close(mesh)
    launches, ns = P._calls()
    print(f"\n{len(launches)} stats launches profiled, {len(labels)} calls made")
    spans, rows = {}, {}
    for (label, timed), chips in zip(labels, launches):
        if timed:
            spans.setdefault(label, []).append(P._analyze(chips, ns, label, zones=False))
            rows.setdefault(label, _rows(chips, ns))
    for label, s in spans.items():
        print(f"[{label}] spans (slowest chip, us): {[round(v, 1) for v in s]}  median {statistics.median(s):.1f}")
        print(f"[{label}] latest partial end by grid row y: {({y: round(t, 1) for y, t in rows[label].items()})}")
    names = ["x_out", "stats", "hc", "y", "feed"]
    base = variants[0]
    for v in variants[1:]:
        for site in sites:
            for i, (ta, tb) in enumerate(zip(results[(base, site)], results[(v, site)])):
                diff = sum(int((P._bits(p) != P._bits(q)).sum()) for p, q in zip(ta, tb))
                print(f"[{v} vs {base} {site}] {names[i]}: differing elements {diff}")
