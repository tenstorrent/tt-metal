# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IZ.1 probe (op level, investigation): where ttnn.bringup.ds41.ring_indexer_score's time goes inside its kernels.

The op as TtIndexer.scores calls it on the 8x4 (tt/indexer.py): q [8, 4 x 32 heads, Sq, 128] bfloat4_b (INDEX_Q_FORMAT
bfp4), the gathered key buffer and the SP-local keys bfloat8_b (INDEX_K_FORMAT bfp8), gates bf16, HiFi2 + fp32 DEST
(attn_compute_config), q chunk 32 (DS41-117) x k chunk 32, head_group 0, the 11 x 10 matmul cap with the all-gather
workers past it (score_config: ccl_beyond_grid), 2 links, Linear, the SP ring on axis 0, the TP query sub-shard on axis
1, block-cyclic keys, natural query blocks; at 1M the block path (block_keys 32, block_max_compute, the strip-major
bf16 buffer) as use_block_select picks it (kv_len >= 262144). Random data (timing only).

Cases (IZ1_CASES, comma-separated rows-a-chip@position): 160@131072 / 160@1024000 (the 5120 chunk: 5 query tiles a
chip, 110 score cores) and 256@131072 / 256@1024000 (the packed 8192 chunk's rows a chip in the single form: 8 query
tiles, the grid's rows_for_groups(8, 10) = 8 rows -> 88 score cores).

Variants (IZ1_VARIANTS, comma-separated; the first is the reference of the byte / top-512 comparison): off (the
model's call, no timers), on (the fork's diagnostic phase timers, kernels/indexer_score_zones.hpp, env
DS41_INDEXER_SCORE_ZONES=1 read when the program is built; the program cache is cleared between variants), or tokens
joined by '+': lofi (MathFidelity.LoFi), qc64 / qc128 (q_chunk_size), e.g. on+lofi+qc128. Each variant: IZ1_WARM warm
calls then IZ1_CALLS profiled calls, a sync after each; a variant without timers compares its last call's scores on
the last chip (it sees every key) with the first variant's: differing bf16 values, rel L2, top-512 set overlap a row.

The device profiler must be on at the open (TT_METAL_DEVICE_PROFILER=1, set here), so this test opens its own mesh
through the safe runner (the resident runner refuses a device-profiler variable: core/batch.py). One open.

    TT_METAL_DEVICE_PROFILER=1 scripts/run_safe_pytest.sh --run-all \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_iz1_score_zones.py

Prints per (case, variant): the slowest chip's span (median of the calls); per RISC the phase sums (cycles, median and
max over the score cores; share of that RISC's loop) and cycles a score tile; writes IZ1_OUT (json).
"""

import csv
import json
import os
import statistics
from collections import defaultdict

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")

import torch  # noqa: E402

import ttnn  # noqa: E402

D, H = 128, 32
RATIO = 2
_CSV = os.path.join(os.environ.get("TT_METAL_HOME", "."), "generated/profiler/.logs/profile_log_device.csv")
ZONES_ENV = "DS41_INDEXER_SCORE_ZONES"
COMPUTE_PHASES = ("MmCfg", "Mm", "Relu", "MulCfg", "Mul", "Mask", "Bmax", "Until", "KWait", "QWait", "Loop", "Units")
READER_PHASES = ("RGate", "RKRes", "RKRead", "RMSendW", "RMSend", "RMRecv", "RStart", "RLoop")
WRITER_PHASES = ("WStrip", "WWrite")


def _open():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D_TORUS_XY)  # the spec's device_params (2D fabric)
    return ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(8, 4), l1_small_size=24576)


def _close(m):
    ttnn.close_mesh_device(m)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def _put(mesh, t, mapper, dtype, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(
        t.contiguous(),
        device=mesh,
        dtype=dtype,
        layout=layout,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=mapper,
    )


class Case:
    """One call geometry: rows a chip ``sq``, query position ``start``; capacity ``t`` keys (a 1M slot)."""

    def __init__(self, mesh, sq: int, start: int, seed: int = 7):
        sp, tp = int(mesh.shape[0]), int(mesh.shape[1])
        self.sq, self.start = sq, start
        w = sq * tp  # the query rows an SP rank (block_cyclic_chunk_local)
        s = w * sp  # the chunk
        stripe = s // RATIO
        self.t = -(-(1044480 // RATIO) // stripe) * stripe  # the slot's capacity, whole stripes
        self.w = w
        self.kv_len = min(self.t, -(-((start + s) // RATIO) // 32) * 32)
        self.block = self.kv_len >= 262144  # use_block_select (INDEXER_BLOCK_SELECT_MIN auto, P1.2)
        g = torch.Generator().manual_seed(seed)
        rep = ttnn.ReplicateTensorToMesh(mesh)
        # SP-local keys (the all-gather input): [sp, 1, t / sp, D]; the gathered buffer [1, 1, t, D]
        kl = torch.randn(sp, 1, self.t // sp, D, generator=g)
        self.k_local = _put(mesh, kl, ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=(0, None)), ttnn.bfloat8_b)
        self.kbuf = _put(mesh, torch.zeros(1, 1, self.t, D), rep, ttnn.bfloat8_b)
        q = torch.randn(sp, tp * H, sq, D, generator=g)
        wt = torch.randn(sp, tp, sq, H, generator=g) / 64
        mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=(0, 1))
        self.q = _put(mesh, q, mapper, ttnn.bfloat4_b)
        self.wt = _put(mesh, wt, mapper, ttnn.bfloat16)
        self.ep = {}
        if self.block:  # tt/indexer.bsel_buffers: [1, 1, Sq / 32 x NB / 8, 256] bf16, NB = bsel_blocks(t)
            nb = -(-(self.t // 8) // 128) * 128 // 4
            strip = _put(mesh, torch.zeros(1, 1, sq // 32 * nb // 8, 256), rep, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
            self.ep = dict(block_keys=32, block_max_out=strip, block_max_compute=True)
        g2 = mesh.compute_with_storage_grid_size()
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g2.x - 1, g2.y - 1))])
        self.sems = [[ttnn.create_global_semaphore(mesh, crs, 0) for _ in range(2)] for _ in range(2)]
        self.ncall = 0
        mg = (min(g2.x, 11), min(g2.y, 10)) if g2.x * g2.y > 110 else (0, 0)
        self.cfg = {
            qc: ttnn.bringup.ds41.IndexerScoreProgramConfig(
                q_chunk_size=qc,
                k_chunk_size=32,
                head_group_size=0,
                max_grid_x=mg[0],
                max_grid_y=mg[1],
                ccl_beyond_grid=bool(mg[0]),
            )
            for qc in (32, 64, 128)
            if sq % qc == 0
        }
        self.ckc = {
            f: ttnn.init_device_compute_kernel_config(
                mesh.arch(),
                math_fidelity=getattr(ttnn.MathFidelity, f),
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=False,
            )
            for f in ("HiFi2", "LoFi")
        }
        self.num_links = 2 if mesh.arch() == ttnn.Arch.BLACKHOLE else 1

    def call(self, fidelity="HiFi2", qc=32, qk=None):
        """The model's call (HiFi2, q chunk 32); ``fidelity`` / ``qc`` the candidate configs (IZ.1 ranking); ``qk`` the
        IL.1 options (qk_transposed / qk_lofi / qk_bf16)."""
        sems = self.sems[self.ncall % 2]
        self.ncall += 1
        return ttnn.bringup.ds41.ring_indexer_score(
            self.q,
            self.kbuf,
            self.wt,
            self.k_local,
            sems,
            cluster_axis=0,
            topology=ttnn.Topology.Linear,
            num_links=self.num_links,
            chunk_start_idx=self.start,
            key_compression_ratio=RATIO,
            program_config=self.cfg[qc],
            compute_kernel_config=self.ckc[fidelity],
            kv_len=self.kv_len,
            seq_subshard_axis=1,
            block_cyclic_sp_axis=0,
            block_cyclic_chunk_local=self.w,
            natural_query_blocks=True,
            **(qk or {}),
            **self.ep,
        )

    def free(self):
        for x in [self.q, self.kbuf, self.wt, self.k_local] + ([self.ep["block_max_out"]] if self.ep else []):
            ttnn.deallocate(x)


def _variant(v: str) -> dict:
    """off | on (the phase timers) | tokens joined by '+': lofi (MathFidelity.LoFi), qc64 / qc128 (q_chunk_size), xt
    (IL.1: qk_transposed + qk_lofi at HiFi2, relu tiles fp32), xb (xt + qk_bf16)."""
    toks = set(v.split("+"))
    qc = 128 if "qc128" in toks else (64 if "qc64" in toks else 32)
    qk = None
    if "xt" in toks or "xb" in toks:
        qk = dict(qk_transposed=True, qk_lofi=True, qk_bf16="xb" in toks)
    return dict(zones="on" in toks, fidelity="LoFi" if "lofi" in toks else "HiFi2", qc=qc, qk=qk)


def _last_chip(t, kv_len):
    """The last chip's scores [Sq, kv_len] as float (it sees every key: no future columns but its own chunk's)."""
    return ttnn.to_torch(ttnn.get_device_tensors(t)[-1]).float().reshape(-1, t.shape[-1])[:, :kv_len]


def _compare(base, got, k=512) -> dict:
    """Bytes, rel L2 over the finite scores, and the per-row top-k set overlap of ``got`` against ``base``."""
    fin = torch.isfinite(base) & torch.isfinite(got)
    same_inf = bool((torch.isfinite(base) == torch.isfinite(got)).all())
    d = (got - base)[fin]
    rel = float(d.norm() / base[fin].norm().clamp_min(1e-30))
    diff = int((got.to(torch.bfloat16).view(torch.int16) != base.to(torch.bfloat16).view(torch.int16)).sum())
    kk = min(k, base.shape[-1])
    ib = torch.topk(base.nan_to_num(neginf=-1e30), kk, dim=-1).indices
    ig = torch.topk(got.nan_to_num(neginf=-1e30), kk, dim=-1).indices
    ov = [len(set(a.tolist()) & set(b.tolist())) / kk for a, b in zip(ib, ig)]
    return dict(
        differing=diff, rel_l2=rel, same_inf=same_inf, topk_overlap_mean=sum(ov) / len(ov), topk_overlap_min=min(ov)
    )


def _read_csv():
    """{chip: {run: [(x, y, risc, cycle, zone, type, data)]}} and ns a cycle."""
    by = defaultdict(lambda: defaultdict(list))
    with open(_CSV, newline="") as fh:
        head = fh.readline()
        fh.readline()
        freq = 1000.0
        for part in head.split(","):
            if "CHIP_FREQ" in part:
                freq = float(part.split(":")[1])
        for r in csv.reader(fh):
            if len(r) < 12:
                continue
            typ = r[11].strip()
            if typ not in ("ZONE_START", "ZONE_END", "TS_DATA"):
                continue
            zone = r[10].strip()
            try:
                chip, run, cyc = int(r[0]), int(r[7]), int(r[5])
                data = int(r[6]) if r[6].strip() else 0
            except ValueError:
                continue
            by[chip][run].append((r[1].strip(), r[2].strip(), r[3].strip(), cyc, zone, typ, data))
    return by, 1000.0 / freq


def _score_runs(by):
    """Per chip, the run ids of the score programs in launch order: >= 50 compute cores and more data-movement cores
    than compute cores (the fused all-gather's worker cores run no TRISC; the input conversions' programs have none)."""
    out = {}
    for chip, runs in by.items():
        keep = []
        for run, ev in runs.items():
            comp = {(x, y) for x, y, risc, _, _, _, _ in ev if risc == "TRISC_0"}
            dm = {(x, y) for x, y, risc, _, _, _, _ in ev if risc == "BRISC"}
            if len(comp) >= 50 and len(dm) > len(comp):
                keep.append(run)
        out[chip] = sorted(keep)
    return out


def _span(ev):
    cyc = [e[3] for e in ev if e[5] != "TS_DATA" and not e[4].endswith("-FW")]
    return max(cyc) - min(cyc) if cyc else 0


def _phases(ev):
    """{(risc, phase): [value a core]} of the IZ timestamped data; {risc: cores}."""
    per = defaultdict(list)
    for x, y, risc, _, zone, typ, data in ev:
        if typ == "TS_DATA" and zone.startswith("IZ-"):
            per[(risc, zone[3:])].append(data)
    return per


def _med(v):
    return statistics.median(v) if v else 0


def _report(label, calls, ns, zones, unit_tiles=1):
    """calls: [{chip: events}] -> dict; prints the slowest chip's span and, with zones, the phase table (cycles a score
    tile: a work unit is ``unit_tiles`` = q chunk / 32 score tiles)."""
    spans = []
    worst = None
    for chips in calls:
        sp = {c: _span(ev) for c, ev in chips.items()}
        c = max(sp, key=sp.get)
        spans.append(sp[c] * ns / 1000)
        if worst is None:
            worst = (c, chips[c])
    res = {"span_us": spans, "span_med_us": _med(spans)}
    print(f"\n[{label}] slowest-chip span us: {[round(s, 1) for s in spans]}  median {_med(spans):.1f}")
    if not zones or not calls:
        return res
    chip, ev = worst
    per = _phases(ev)
    table = {}
    loop_by = {}
    for risc in sorted({r for r, _ in per}):
        loopk = "Loop" if risc.startswith("TRISC") else ("RLoop" if (risc, "RLoop") in per else "WStrip")
        loop_by[risc] = per.get((risc, loopk), [])
    units = [u * unit_tiles for u in (per.get(("TRISC_1", "Units"), []) or per.get(("TRISC_0", "Units"), []))]
    tiles_med = _med(units)
    print(
        f"  chip {chip} (first profiled call): {len(units)} compute cores, score tiles a core med {tiles_med:.0f} "
        f"(min {min(units) if units else 0}, max {max(units) if units else 0})"
    )
    print(f"  {'risc':8s} {'phase':8s} {'cyc med':>11s} {'cyc max':>11s} {'share':>6s} {'cyc/tile':>9s}")
    for (risc, phase), v in sorted(per.items()):
        if phase == "Units":
            continue
        loop = _med(loop_by.get(risc, []))
        m = _med(v)
        share = m / loop if loop else 0
        per_tile = m / tiles_med if tiles_med else 0
        table[f"{risc}/{phase}"] = {"med": m, "max": max(v), "n": len(v), "share": share, "per_tile": per_tile}
        print(f"  {risc:8s} {phase:8s} {m:11.0f} {max(v):11.0f} {share:6.1%} {per_tile:9.0f}")
    res.update(chip=chip, tiles_med=tiles_med, tiles=units, phases=table, ns_per_cycle=ns)
    return res


def test_iz1_score_zones():
    cases = [
        c.split("@") for c in os.environ.get("IZ1_CASES", "160@131072,160@1024000,256@131072,256@1024000").split(",")
    ]
    variants = os.environ.get("IZ1_VARIANTS", "off,on").split(",")
    warm = int(os.environ.get("IZ1_WARM", "2"))
    calls = int(os.environ.get("IZ1_CALLS", "3"))
    out_path = os.environ.get("IZ1_OUT", "generated/iz1_score_zones.json")
    if os.path.exists(_CSV):
        os.remove(_CSV)
    labels = []  # (label, profiled) a call, in launch order (every chip launches each call)
    meta = {}
    mesh = _open()
    try:
        for sq, pos in cases:
            case = Case(mesh, int(sq), int(pos))
            base = None
            for v in variants:
                var = _variant(v)
                if var["qc"] not in case.cfg:
                    continue
                os.environ[ZONES_ENV] = "1" if var["zones"] else "0"
                mesh.clear_program_cache()  # (the factory reads the switch when it builds the program)
                label = f"{sq}@{pos} {v}"
                meta[label] = dict(sq=int(sq), pos=int(pos), kv_len=case.kv_len, t=case.t, block=case.block, variant=v)
                for k in range(warm + calls):
                    o = case.call(var["fidelity"], var["qc"], var["qk"])
                    ttnn.synchronize_device(mesh)
                    if k == warm + calls - 1 and not var["zones"]:
                        sc = _last_chip(o, case.kv_len)
                        if base is None:
                            base = sc
                        else:
                            meta[label]["vs_" + variants[0]] = _compare(base, sc)
                            print(f"[{label}] vs {variants[0]}: {meta[label]['vs_' + variants[0]]}")
                    ttnn.deallocate(o)
                    labels.append((label, k >= warm))
                ttnn.ReadDeviceProfiler(mesh)
            case.free()
    finally:
        os.environ.pop(ZONES_ENV, None)
        _close(mesh)
    analyze(labels, meta, out_path)


def plan(cases, variants, warm, calls):
    """The calls' (label, profiled) in launch order and each label's meta, as test_iz1_score_zones makes them."""
    labels, meta = [], {}
    for sq, pos in cases:
        for v in variants:
            if int(sq) % _variant(v)["qc"]:
                continue
            label = f"{sq}@{pos} {v}"
            meta[label] = dict(sq=int(sq), pos=int(pos), variant=v)
            labels += [(label, k >= warm) for k in range(warm + calls)]
    return labels, meta


def analyze(labels, meta, out_path):
    """Read the device CSV (complete after the close) and report every label's profiled calls."""
    by, ns = _read_csv()
    runs = _score_runs(by)
    n = {c: len(r) for c, r in runs.items()}
    print(f"\nscore programs a chip: {sorted(set(n.values()))} for {len(labels)} calls; ns a cycle {ns:.4f}")
    assert all(v == len(labels) for v in n.values()), n
    grouped = defaultdict(list)
    for i, (label, timed) in enumerate(labels):
        if timed:
            grouped[label].append({c: by[c][runs[c][i]] for c in runs})
    results = {}
    for label, cl in grouped.items():
        var = _variant(meta[label]["variant"])
        results[label] = dict(meta[label], **_report(label, cl, ns, var["zones"], var["qc"] // 32))
        print(f"  kv_len {meta[label].get('kv_len')}, block path {meta[label].get('block')}")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=1, default=str)
    print(f"\nwritten {out_path}")
