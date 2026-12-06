# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""MP.2 probe (F340, op level): ttnn.bringup.ds41.mhc_post as the model calls it (fast + v2, collapse_pre + norm, the
11 x 10 cap; the attn call with the feed, 2 links, ports past the cap) with the fork's tail_v2 off (v1, PM.1's program)
and on (v2; roots_beyond as the model passes it outside a gather-hide region, and v2nb without it, as inside one), at
the model's per-chip shapes ([256, 5120] the packed 8192 chunk, [160, 5120] the 5120 chunk). Every variant in one
process and one open (the option is a call argument: one program each). The device profiler must be on at the open,
so this test opens its own mesh through the safe runner (not BATCH_SHARED; helpers from test_mhc_post_probe.py).

  MP2_VARIANTS=v1,v2,v2nb   the variants (the first is the reference of the bit comparison)
  MP2_SITES=ffn,attn
  MP2_T=256,160             rows a chip
  MP2_CALLS=6               profiled calls a variant and site (after 2 warm-ups)
  MP2_ZONES=1               print each variant's zone table (slowest chip, first timed call)

Prints per (T, site, variant) the slowest chip's span (median of the calls) and the latest unit partial end per grid
row; then every variant's outputs against the first's (differing elements a tensor).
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

_OPTS = {"v1": {}, "v2": {"tail_v2": True, "roots_beyond": True}, "v2nb": {"tail_v2": True}}


def _rows(chips):
    chip = max(chips, key=lambda c: max(e[3] for e in chips[c]) - min(e[3] for e in chips[c]))
    ev = chips[chip]
    t0 = min(e[3] for e in ev)
    by_y = defaultdict(float)
    for x, y, risc, cyc, zone, typ in ev:
        if zone == "wr_partial" and typ == "ZONE_END":
            by_y[int(y)] = max(by_y[int(y)], cyc - t0)
    return chip, t0, dict(sorted(by_y.items()))


def test_mp2_mhc_post_tail_probe():
    variants = os.environ.get("MP2_VARIANTS", "v1,v2,v2nb").split(",")
    sites = os.environ.get("MP2_SITES", "ffn,attn").split(",")
    rows_list = [int(v) for v in os.environ.get("MP2_T", "256,160").split(",")]
    calls = int(os.environ.get("MP2_CALLS", "6"))
    zones = os.environ.get("MP2_ZONES", "1") == "1"
    if os.path.exists(P._CSV):
        os.remove(P._CSV)
    labels, results = [], {}
    mesh = P._open()
    try:
        nd = mesh.get_num_devices()
        g = mesh.compute_with_storage_grid_size()
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        handles = [ttnn.create_global_semaphore(mesh, crs, 0) for _ in range(2)]  # (the ports past the cap)
        ttnn.synchronize_device(mesh)
        sems = [int(ttnn.get_global_semaphore_address(h)) for h in handles]
        for tr in rows_list:
            ins = P._inputs(mesh, 5, tr)
            feed = P._dev(torch.zeros(nd, 1, 4 * tr, P.C // 4), mesh, ttnn.bfloat16)
            f, x, md, wd, hc, gamma = ins
            for site in sites:
                for v in variants:
                    kw = dict(
                        stats_weight=wd,
                        compute_kernel_config=ttnn.ComputeConfigDescriptor(**P.CFG),
                        post_col=P.N,
                        comb_col=2 * P.N,
                        max_grid=P._grid(mesh),
                        fast=True,
                        v2=True,
                        **_OPTS[v],
                    )
                    if site == "attn":
                        kw.update(
                            feed_output=feed,
                            feed_semaphores=sems,
                            feed_num_links=2,
                            feed_cluster_axis=1,
                            feed_ports_beyond=True,
                        )
                    for k in range(2 + calls):
                        out = ttnn.bringup.ds41.mhc_post(
                            f, x, md, md, collapse_pre=md, norm_weight=gamma, norm_eps=1e-6, **kw, **hc
                        )
                        labels.append(((tr, site, v), k >= 2))
                    ttnn.synchronize_device(mesh)
                    got = [P._chips(t) for t in out]
                    if site == "attn":
                        got.append(P._chips(feed))
                    results[(tr, site, v)] = got
                    ttnn.ReadDeviceProfiler(mesh)
    finally:
        P._close(mesh)
    launches, ns = P._calls()
    print(f"\n{len(launches)} stats launches profiled, {len(labels)} calls made")
    spans, rows = {}, {}
    for (key, timed), chips in zip(labels, launches):
        if timed:
            label = f"T{key[0]} {key[1]} {key[2]}"
            first = key not in spans
            spans.setdefault(key, []).append(P._analyze(chips, ns, label, zones and first))
            if key not in rows:
                chip, t0, r = _rows(chips)
                rows[key] = {y: round(c * ns / 1000, 1) for y, c in r.items()}
    for key, s in spans.items():
        print(
            f"[T{key[0]} {key[1]} {key[2]}] spans (slowest chip, us): {[round(v, 1) for v in s]}  "
            f"median {statistics.median(s):.1f}"
        )
        print(f"[T{key[0]} {key[1]} {key[2]}] latest partial end by grid row y: {rows[key]}")
    for tr in rows_list:
        for site in sites:
            base = statistics.median(spans[(tr, site, variants[0])])
            for v in variants[1:]:
                m = statistics.median(spans[(tr, site, v)])
                print(f"[T{tr} {site}] {v} vs {variants[0]}: {m:.1f} vs {base:.1f} us ({m - base:+.1f})")
    names = ["x_out", "stats", "hc", "y", "feed"]
    for tr in rows_list:
        for site in sites:
            for v in variants[1:]:
                for i, (ta, tb) in enumerate(zip(results[(tr, site, variants[0])], results[(tr, site, v)])):
                    diff = sum(int((P._bits(p) != P._bits(q)).sum()) for p, q in zip(ta, tb))
                    print(f"[T{tr} {site}] {v} vs {variants[0]} {names[i]}: differing elements {diff}")
