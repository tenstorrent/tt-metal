"""Device job: where the traced NemoChonk sampler step (QB2Sampling, 32 rows, 4 x 65536 vocab, grammar + min_p) spends
its time. Each segment of TTSampling.forward is captured in its own trace and replayed N times (wall time per replay,
device-bound: no host dispatch inside a trace).

  python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.prof_sampler [--profile DIR]
--profile: TT_METAL_DEVICE_PROFILER=1 must be set; replays the full grammar step a few times and prints, per program of
one replay on chip 0, the device span (first kernel start to last kernel end) and the gap to the next program.
"""
from __future__ import annotations

import argparse
import collections
import csv
import os
import time

import torch

import ttnn

from ..tt.common import close_mesh, open_mesh
from .test_sampler_card import ROWS, V, Harness, pack

N = 200


def setup(h):
    g = torch.Generator().manual_seed(3)
    x = torch.randn(ROWS, V, generator=g) * 2.0
    h.set_logits(x)
    allowed = torch.rand(ROWS, V, generator=g) < 0.7  # a dense grammar mask (content regex: most tokens allowed)
    allowed[:, 0] = True
    h.s.update_grammar_bitmask(pack(allowed))
    h.set_params([V] * ROWS, [1.0] * ROWS, [1.0] * ROWS, [0.005] * ROWS, list(range(ROWS)), watch=[1.0] * ROWS)


def prep(h):
    """The forward's intermediate tensors (QB2 1x4 path: per-chip topk, all-gather, global indices, untilize)."""
    s = h.s
    v, i = ttnn.topk(h.logits, k=s.max_top_k, dim=-1, stable=False)
    axis = s._get_sampling_cluster_axis()
    vg = s._perform_all_gather(v, dim=3, cluster_axis=axis, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               num_links=s.num_gather_links, buffer_key="SAMPLING_VALUES")
    ig = s._perform_all_gather(i, dim=3, cluster_axis=axis, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               num_links=s.num_gather_links, buffer_key="SAMPLING_INDICES")
    i32 = ttnn.typecast(ig, dtype=ttnn.int32)
    gi = ttnn.add(s.tt_indices_device_offsets, i32, dtype=ttnn.uint32)
    gi = ttnn.to_memory_config(gi, ttnn.DRAM_MEMORY_CONFIG)
    rm = ttnn.untilize(gi, use_multicore=True)
    return {"v": v, "i": i, "vg": vg, "ig": ig, "gi": gi, "rm": rm}


def segments(h, t):
    s = h.s
    axis = s._get_sampling_cluster_axis()

    def full_grammar():
        s(h.logits, tt_out_tok=h.tok, apply_grammar=True)

    def full_nogrammar():
        s(h.logits, tt_out_tok=h.tok, apply_grammar=False)

    def grammar_mask():
        s._apply_grammar_bitmask(h.logits)
        if getattr(s.local_topk, "pending_mask", None) is not None:  # GMASK=fold: the mask is inside LocalTopK
            s.local_topk.pending_mask = None

    def topk():
        v, i = ttnn.topk(h.logits, k=s.max_top_k, dim=-1, stable=False)
        ttnn.deallocate(v)
        ttnn.deallocate(i)

    def gather():
        a = s._perform_all_gather(t["v"], dim=3, cluster_axis=axis, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                  num_links=s.num_gather_links, buffer_key="SAMPLING_VALUES")
        b = s._perform_all_gather(t["i"], dim=3, cluster_axis=axis, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                  num_links=s.num_gather_links, buffer_key="SAMPLING_INDICES")
        ttnn.deallocate(a)
        ttnn.deallocate(b)

    def indices():
        i32 = ttnn.typecast(t["ig"], dtype=ttnn.int32)
        gi = ttnn.add(s.tt_indices_device_offsets, i32, dtype=ttnn.uint32)
        ttnn.deallocate(i32)
        gi2 = ttnn.to_memory_config(gi, ttnn.DRAM_MEMORY_CONFIG)
        rm = ttnn.untilize(gi2, use_multicore=True)
        ttnn.deallocate(rm)
        ttnn.deallocate(gi2)

    def min_p():
        ttnn.deallocate(s._apply_min_p(t["vg"]))

    def tiebreak():
        ttnn.deallocate(s._adjust_values_for_tiebreak(t["vg"], t["gi"]))

    def draw():
        ttnn.manual_seed(seeds=s.seeds_tt_tensor, user_ids=s.user_ids_tt_tensor, sub_core_grids=s._sampling_sub_core_grids)
        ttnn.sampling(t["vg"], t["rm"], k=s.k_tensor, p=s.p_tensor, temp=s.temp_tensor,
                      sub_core_grids=s._sampling_sub_core_grids, output_tensor=h.tok)

    return {"full_grammar": full_grammar, "full_nogrammar": full_nogrammar, "grammar_mask": grammar_mask,
            "topk": topk, "gather": gather, "indices": indices, "min_p": min_p, "tiebreak": tiebreak, "draw": draw}


def time_trace(mesh, fn, n=N):
    fn()  # compile
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    fn()
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(n):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    us = (time.perf_counter() - t0) / n * 1e6
    ttnn.release_trace(mesh, tid)
    return us


def profile_report(path):
    files = [os.path.join(d, f) for d, _, fs in os.walk(path) for f in fs if f == "profile_log_device.csv"]
    if not files:
        print("PROFILE no profile_log_device.csv under", path)
        return
    with open(files[0]) as f:
        mhz = float(f.readline().split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        rows = list(csv.reader(f))
    hdr = [x.strip() for x in rows[0]]
    ix = {x: i for i, x in enumerate(hdr)}
    span = collections.defaultdict(lambda: [float("inf"), 0])
    open_ = {}
    chips = set()
    for r in rows[1:]:
        r = [x.strip() for x in r]
        name = r[ix["zone name"]]
        if not name.endswith("-KERNEL"):
            continue
        chip = r[ix["PCIe slot"]]
        chips.add(chip)
        key = (chip, r[ix["core_x"]], r[ix["core_y"]], r[ix["RISC processor type"]], name)
        t = int(r[ix["time[cycles since reset]"]])
        run = (chip, r[ix["run host ID"]], r[ix["trace id counter"]])
        if r[ix["type"]] == "ZONE_START":
            open_[key] = t
        elif key in open_:
            t0 = open_.pop(key)
            span[run][0] = min(span[run][0], t0)
            span[run][1] = max(span[run][1], t)
    chip0 = sorted(chips)[0]
    runs = sorted(((a, b, k) for k, (a, b) in span.items() if k[0] == chip0), key=lambda x: x[0])
    # one replay = the programs of the last trace id counter
    counters = sorted({k[2] for _, _, k in runs if k[2]}, key=lambda c: int(c))
    last = [x for x in runs if counters and x[2][2] == counters[-1]] or runs
    print(f"PROFILE chip {chip0}: {len(last)} programs in one replay (trace counter {counters[-1] if counters else '-'})")
    busy = 0.0
    for j, (a, b, k) in enumerate(last):
        gap = (last[j + 1][0] - b) / mhz if j + 1 < len(last) else 0.0
        busy += (b - a) / mhz
        print(f"PROG {j:3d} run {k[1]:>6s} span {(b - a) / mhz:9.2f} us  gap after {gap:8.2f} us")
    total = (last[-1][1] - last[0][0]) / mhz
    print(f"PROFILE one replay: {total:.1f} us first start to last end; kernels busy {busy:.1f} us; "
          f"gaps {total - busy:.1f} us over {len(last) - 1} program boundaries")
    # named zones (DeviceZoneScopedN in the sampler kernels) of that replay on chip 0: duration max / mean over cores
    zones = collections.defaultdict(list)
    zopen = {}
    want = counters[-1] if counters else None
    for r in rows[1:]:
        r = [x.strip() for x in r]
        name = r[ix["zone name"]]
        if name.endswith("-KERNEL") or name.endswith("-FW") or r[ix["PCIe slot"]] != chip0:
            continue
        if want is not None and r[ix["trace id counter"]] != want:
            continue
        key = (r[ix["core_x"]], r[ix["core_y"]], r[ix["RISC processor type"]], name)
        t = int(r[ix["time[cycles since reset]"]])
        if r[ix["type"]] == "ZONE_START":
            zopen[key] = t
        elif key in zopen:
            zones[name].append((t - zopen.pop(key)) / mhz)
    for name, d in sorted(zones.items()):
        print(f"ZONE {name:12s} max {max(d):8.2f} us  mean {sum(d) / len(d):8.2f} us  over {len(d)} (core, risc)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=None)
    args = ap.parse_args()
    mesh = open_mesh()
    try:
        h = Harness(mesh, cand=32)
        setup(h)
        h.sample(grammar=True)  # warm
        if args.profile:
            fn = segments(h, prep(h))["full_grammar"]
            fn()
            ttnn.synchronize_device(mesh)
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            fn()
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            for _ in range(3):
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            ttnn.synchronize_device(mesh)
            ttnn.ReadDeviceProfiler(mesh)
            ttnn.release_trace(mesh, tid)
        else:
            t = prep(h)
            for name, fn in segments(h, t).items():
                us = time_trace(mesh, fn)
                print(f"SEG {name:16s} {us:9.1f} us per traced replay", flush=True)
    finally:
        close_mesh(mesh)
    if args.profile:
        profile_report(args.profile)


if __name__ == "__main__":
    main()
