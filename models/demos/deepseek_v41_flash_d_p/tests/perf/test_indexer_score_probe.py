# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IX.5 (OWNER 2026-12-15, investigation only, no model / fork change): where the plain indexer's ring score
(ttnn.bringup.ds41.ring_indexer_score, the dynamic glued call of a 4x2k steady chunk: 256 query rows a chip, q chunk
128, qk_transposed + qk_lofi, keys_gathered + lane_ranges, main's block maxima where the model takes the block path)
spends its time at long history, its roofline and how it scales with the key count.

The op's per-kernel phase timers (IZ.1, DS41_INDEXER_SCORE_ZONES) need the device profiler at the mesh open, which the
resident runner refuses (core/batch.py) and this task's one-load rule forbids opening a mesh for. IL.1 recorded them on
the shipped form (known_issues_detail.md "q in srcA makes ..."; results/IL.1_report.md): they are reused, not
re-measured. Here the call is taken apart with the real-time profiler (per program, per chip: start / end) on the
held model's TtIndexer (its dtypes, grid, compute config, ring settings; no layer runs), by forms that each remove or
halve ONE part of the work, at the model's real shapes (random q / keys / gates: the time does not depend on values):

- ``ship``: the model's call (main's block maxima only where use_block_select(packed=True) takes the block path);
- ``plain``: the same without any epilogue; ``max``: with main's block maxima at every position (the epilogue's cost
  = max - plain);
- ``hifi2``: the default operand order at the compute config's fidelity (no qk_transposed / qk_lofi; no epilogue):
  how much of the call is the matmul's fidelity;
- ``k4``: keys bfloat4_b (half the key bytes; no epilogue): whether the call is bound by streaming keys;
- ``ring``: the single-request form (no lane_ranges, keys NOT gathered: the op's fused all-gather moves every SP shard
  over the ring while the cores score; no epilogue): the ring transfers' cost next to ``plain``;
- ``h16``: 16 heads instead of 32 (q / gates); ``d64``: head dim 64 instead of 128 (q / keys); no epilogue. With
  ``plain`` they split a call into per-tile fixed work (masks, the bf16 transpose copy, untilize, the writer),
  per-head x per-dim work (the qk matmul's unpacks and MACs) and per-head work (the relu packs, the gate MAC):
  plain = c0 + H (Dt a + g), so 2 (plain - h16) = H (Dt a + g), 2 (plain - d64) = H Dt a;
- ``resumed``: ``ship`` at the resumed path's start (write_start = p + 128: the 128-row bounded replay), OV-115.

Per position (IX5_POS, default 131072,262144,524288,1024000) and form: IX5_REPS calls back to back after 2 warm calls,
per chip the program's device time (the first call of the window dropped), the slowest chip's median. keys_gathered
calls have no cross-chip barrier (each chip's own time); ``ring`` waits for its peers' shards (charged in).

The model-level in-chunk times of the same op (3 calls a 4x2k steady chunk at 131k / 262k / 1M) are WD.6's record
(results/WD.6_tables.md), not re-measured (owner rule 2026-12-03).

    BRINGUP_CHUNK=8192 <the gate's packed env> DS41_DECODER_SKIP=decode scripts/run_safe_pytest.sh --run-all \\
        --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_indexer_score_probe.py  (resident submit)

Writes results/IX.5_probe.json (summary: per position and form the slowest chip's us, the split, the roofline, the
fit ms = a + b x keys). ``analyse(raw)`` is pure Python (no device): the tables of results/IX.5_report.md.
"""

from __future__ import annotations

import json
import os
import statistics
import time

import pytest
import torch

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec

S = spec()
BATCH_SHARED = True
BATCH_LAYERS = "executed"
BATCH_ITEM_VARS = ("IX5_POS", "IX5_FORMS", "IX5_REPS", "IX5_OUT")
RANGE_STRIDE = 41  # ring_indexer_score lane_ranges: words a device
FORMS = ("ship", "plain", "max", "hifi2", "k4", "ring", "resumed", "h16", "d64")
BFP_BYTES = {"bfloat8_b": 1088 / 1024, "bfloat4_b": 576 / 1024, "bfloat16": 2.0}  # bytes a value in DRAM
LOFI_FLOP_CYCLE = 4096  # a Tensix core's matmul at LoFi, FLOP a cycle (DS41-299: 32x32x32 MACs in 16 cycles)
DRAM_GBS = 512.0  # Blackhole GDDR6 peak a chip (the DS41 roofline's figure)
CORES = 110  # the score's matmul cores (11 x 10, rule 18)


def _med(xs):
    return statistics.median(xs) if xs else 0.0


def _words(R: int, n: int, rows: list, starts: list, lens: list, qc: int) -> list:
    """lane_ranges words (tt/packed_glued._ranges: one buffer, keys gathered), chip-aligned segments
    (as tests/perf/test_il1_qk_probe._words)."""
    out = []
    off = 0
    chips = [[] for _ in range(n)]
    for j, k in enumerate(rows):
        for q in range(off // R, (off + k - 1) // R + 1):
            b = min(off + k, (q + 1) * R) - q * R
            chips[q].append((0, b, starts[j] + q * R - off, lens[j]))
        off = -(-(off + k) // R) * R
    for q in range(n):
        w, last = [], 0
        for a, b, p, kv in chips[q]:
            bb = min(R, -(-b // qc) * qc)
            w.append((a, bb, 0, p, kv))
            last = bb
        if last < R:
            w.append((last, R, 0, 0, 32))
        flat = [len(w)]
        for r in w:
            flat += [int(v) for v in r]
        out += flat + [0] * (RANGE_STRIDE - len(flat))
    return out


class _Window:
    """Every score program record (chip, start ns, end ns, GHz) of the work ``fn`` enqueues (as MI.1's)."""

    def __init__(self, mesh, dev_to_chip):
        self.mesh, self.d2c, self.rows, self.dropped = mesh, dev_to_chip, [], 0

    def _cb(self, batch_):
        self.dropped += int(getattr(batch_, "dropped", 0) or 0)
        for r in batch_.records:
            f = float(r.frequency)
            if f <= 0 or r.end_timestamp <= r.start_timestamp:
                continue
            src = [str(s).replace("\\", "/") for s in r.kernel_sources]
            if not any("indexer_score" in s for s in src):
                continue
            c = self.d2c.get(int(r.chip_id), int(r.chip_id))
            self.rows.append((c, r.start_timestamp / f, r.end_timestamp / f, f))

    def run(self, fn, settle_s: float = 0.15, timeout_s: float = 5.0):
        import ttnn

        self.rows, self.dropped = [], 0
        h = ttnn.device.RegisterProgramRealtimeProfilerCallback(self._cb)
        try:
            fn()
            ttnn.synchronize_device(self.mesh)
            t_end, n, t_last = time.monotonic() + timeout_s, -1, time.monotonic()
            while time.monotonic() < t_end:
                if len(self.rows) != n:
                    n, t_last = len(self.rows), time.monotonic()
                elif n and time.monotonic() - t_last >= settle_s:
                    break
                time.sleep(0.01)
        finally:
            ttnn.device.UnregisterProgramRealtimeProfilerCallback(h)
        assert not self.dropped, f"the real-time profiler dropped {self.dropped} records"

    def per_chip(self) -> dict:
        by = {}
        for c, s, e, f in self.rows:
            by.setdefault(c, []).append((s, e))
        out = {}
        for c, v in by.items():
            v.sort()
            us = [(e - s) / 1e3 for s, e in v]
            out[c] = us[1:] if len(us) > 1 else us
        return out

    def ghz(self) -> float:
        return _med([r[3] for r in self.rows])


@mesh_parametrize(timeout_s=3600)
def test_indexer_score_probe(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt.common import SP_AXIS, TP_AXIS
    from models.demos.deepseek_v41_flash_d_p.tt.indexer import TtIndexer, score_config, two_level_fits, use_block_select
    from tt_py_test_utils_common.realtime_profiler_utils import require_realtime_profiler

    require_realtime_profiler("IX.5's program times")
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    model = batch.device_model(S, mesh_device, layers, lm_head=False)
    mesh = model.mesh
    sp, tp = int(mesh.shape[SP_AXIS]), int(mesh.shape[TP_AXIS])
    n = sp * tp
    ix = next(
        (b.indexer for i in model.layers if type(getattr(b := model.blocks[i], "indexer", None)) is TtIndexer), None
    )
    assert ix is not None, "no plain indexer layer held"
    R, nh, hd, ratio = ix.sq, ix.nh, ix.hd, ix.ratio
    assert R == 256 and R * n == model.chunk, (R, n, model.chunk)
    stripe = model.chunk // ratio
    T = max(ix._kbuf) if ix._kbuf else -(-(1044480 // ratio) // stripe) * stripe
    q_dtype = ttnn.bfloat4_b if ix.q_bfp4 else ttnn.bfloat16
    poss = [int(x) for x in os.environ.get("IX5_POS", "131072,262144,524288,1024000").split(",") if x.strip()]
    forms = [f for f in os.environ.get("IX5_FORMS", ",".join(FORMS)).split(",") if f]
    assert set(forms) <= set(FORMS), forms
    reps = int(os.environ.get("IX5_REPS", "6"))
    qc = 128
    cfg_g = score_config(ix.score_cfg_for(qc), gathered=True)
    cfg_r = score_config(ix.score_cfg_for(qc))
    exact = dict(qk_transposed=True, qk_lofi=True)
    dev_ids = [int(d) for d in mesh.get_device_ids()]
    d2c = {d: i for i, d in enumerate(dev_ids)}
    win = _Window(mesh, d2c)

    def up(t, dtype, dims):
        return ttnn.from_torch(
            t.contiguous(),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=dims),
        )

    def rep(t, dtype):
        return ttnn.from_torch(
            t.contiguous(),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    torch.manual_seed(20261215)
    # inputs a (heads, head dim, key dtype) shape, made once (each form reads its own)
    shapes = {"base": (nh, hd, ix.k_dtype)}
    if "k4" in forms:
        shapes["k4"] = (nh, hd, ttnn.bfloat4_b)
    if "h16" in forms:
        shapes["h16"] = (nh // 2, hd, ix.k_dtype)
    if "d64" in forms:
        shapes["d64"] = (nh, hd // 2, ix.k_dtype)
    inp = {}
    for name, (h_, d_, kdt) in shapes.items():
        inp[name] = dict(
            q=up(torch.randn(sp, tp * h_, R, d_), q_dtype, (0, 1)),
            w=up((torch.randn(sp, tp, R, h_) / 64).bfloat16().float(), ttnn.bfloat16, (0, 1)),
            kg=rep(torch.randn(1, 1, T, d_), kdt),
            kl=up(torch.randn(sp, 1, T // sp, d_), kdt, (0, None)),
            kdt=str(kdt).split(".")[-1].lower().replace("datatype", ""),
            heads=h_,
            dim=d_,
        )
    kbuf_ring = rep(torch.zeros(1, 1, T, hd), ix.k_dtype)  # the ring form's gathered-key destination (own buffer)
    maxima = (
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, R, T // 32]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        if two_level_fits(T, ix.topk)
        else None
    )
    common = dict(
        cluster_axis=SP_AXIS,
        topology=ix.topology,
        num_links=ix.num_links,
        key_compression_ratio=ratio,
        seq_subshard_axis=TP_AXIS if tp > 1 else None,
        block_cyclic_sp_axis=SP_AXIS,
        block_cyclic_chunk_local=ix.key_rows,
        natural_query_blocks=True,
        natural_query_rows=0 if ix.key_rows == ix.w_rows else ix.w_rows,
    )

    def kv_of(start):
        return min(T, -(-((start + ix.chunk) // ratio) // 32) * 32)

    def call_of(form, start):
        """(callable launching one call of ``form`` at ``start``, its description)."""
        name = form if form in ("k4", "h16", "d64") else "base"
        x = inp[name]
        kv = kv_of(start)
        bsel = use_block_select(ix, kv, T, packed=True)
        ep = {}
        if (form in ("ship", "resumed") and bsel) or form == "max":
            if maxima is None:
                return None, dict(skipped="no two-level maxima at this capacity")
            ep = dict(block_max_output=maxima)
        qk = {} if form == "hifi2" else exact
        if form == "ring":
            kw = dict(chunk_start_idx=start, kv_len=kv, program_config=cfg_r)
            k_in, kl_in = kbuf_ring, x["kl"]
        else:
            words = _words(R, n, [n * R], [start], [kv], qc)
            kw = dict(
                chunk_start_idx=0,
                kv_len=kv,
                k_extra=[],
                k_local_extra=[],
                keys_gathered=True,
                lane_ranges=words,
                program_config=cfg_g,
            )
            k_in, kl_in = x["kg"], x["kl"]

        def go():
            return ttnn.bringup.ds41.ring_indexer_score(
                x["q"],
                k_in,
                x["w"],
                kl_in,
                ix.ccl.get_and_cycle_ag_semaphore_handles(cluster_axis=SP_AXIS),
                compute_kernel_config=ix.score_ckc,
                **qk,
                **common,
                **kw,
                **ep,
            )

        desc = dict(
            kv=kv,
            start=start,
            bsel=bool(bsel),
            epilogue=bool(ep),
            qk="hifi2" if not qk else "exact_lofi",
            keys=x["kdt"],
            heads=x["heads"],
            dim=x["dim"],
            gathered=form != "ring",
        )
        return go, desc

    raw = dict(T=T, R=R, nh=nh, hd=hd, ratio=ratio, sp=sp, tp=tp, reps=reps, k_dtype=str(ix.k_dtype), rows=[])
    out_path = os.environ.get("IX5_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/ix5/raw.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    for pos in poss:
        base = min(pos, T * ratio - model.chunk - 128) // 32 * 32
        for form in forms:
            start = base + 128 if form == "resumed" else base
            go, desc = call_of(form, start)
            row = dict(pos=pos, form=form, **desc)
            if go is None:
                raw["rows"].append(row)
                continue
            try:
                for _ in range(2):  # warm (the program built once a form)
                    ttnn.deallocate(go())
                ttnn.synchronize_device(mesh)

                def burst():
                    for _ in range(reps + 1):
                        ttnn.deallocate(go())

                win.run(burst)
            except Exception as e:  # (a form the op refuses: recorded, the rest goes on)
                row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                print(f"IX5 p{pos} {form}: {row['error']}", flush=True)
                raw["rows"].append(row)
                continue
            pc = win.per_chip()
            med = {int(c): round(_med(v), 2) for c, v in pc.items() if v}
            row.update(
                chips=med,
                max_us=max(med.values()),
                min_us=min(med.values()),
                med_us=round(_med(list(med.values())), 2),
                argmax=max(med, key=med.get),
                ghz=round(win.ghz(), 4),
                nchips=len(med),
            )
            print(
                f"IX5 p{pos} {form}: kv {desc['kv']} slowest {row['max_us']} us (chip {row['argmax']}), "
                f"min {row['min_us']}, med {row['med_us']}, {row['ghz']} GHz",
                flush=True,
            )
            raw["rows"].append(row)
            with open(out_path, "w") as f:
                json.dump(raw, f, indent=1)
    for x in inp.values():
        for k in ("q", "w", "kg", "kl"):
            ttnn.deallocate(x[k])
    ttnn.deallocate(kbuf_ring)
    if maxima is not None:
        ttnn.deallocate(maxima)
    with open(out_path, "w") as f:
        json.dump(raw, f, indent=1)
    summary = analyse(raw)
    summary["raw"] = out_path
    target = metrics.results_dir() / f"{metrics.record_task()}_probe.json"
    with open(target, "w") as f:
        json.dump(dict(summary=summary, raw=raw), f, indent=1)
    for line in report_lines(summary):
        print(line, flush=True)
    for p, r in summary["per_pos"].items():
        if "ship_us" in r:
            metrics.record(f"ix5_ship_us_p{p}", r["ship_us"])
    ok = [r for r in raw["rows"] if "max_us" in r and r["form"] in ("ship", "plain")]
    assert ok, "no ship / plain timing recorded"


# --------------------------------------------------------------------------------------------- analysis (no device)
def _fit(xs, ys):
    """least squares y = a + b x -> (a, b, max relative residual)."""
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    res = max(abs(a + b * x - y) / y for x, y in zip(xs, ys))
    return a, b, res


def analyse(raw: dict) -> dict:
    R, nh, hd = raw["R"], raw["nh"], raw["hd"]
    by = {}
    for r in raw["rows"]:
        by.setdefault(r["pos"], {})[r["form"]] = r
    per_pos = {}
    for pos, f in sorted(by.items()):
        t = {k: v["max_us"] for k, v in f.items() if "max_us" in v}
        kv = f.get("ship", f.get("plain", {})).get("kv", 0)
        ghz = _med([v["ghz"] for v in f.values() if v.get("ghz")]) or 1.3
        d = dict(kv=kv, ghz=round(ghz, 4))
        for k, v in t.items():
            d[f"{k}_us"] = v
        for k, v in f.items():
            if "error" in v:
                d[f"{k}_error"] = v["error"]
        p = t.get("plain")
        if p:
            if "max" in t:
                d["epilogue_us"] = round(t["max"] - p, 1)
            if "hifi2" in t:
                d["hifi2_minus_lofi_us"] = round(t["hifi2"] - p, 1)
            if "k4" in t:
                d["keys_bfp8_minus_bfp4_us"] = round(p - t["k4"], 1)
            if "ring" in t:
                d["ring_minus_gathered_us"] = round(t["ring"] - p, 1)
            if "h16" in t and "d64" in t:
                per_head = 2 * (p - t["h16"])  # H (Dt a + g)
                mm = 2 * (p - t["d64"])  # H Dt a
                d["split_us"] = dict(
                    fixed=round(p - per_head, 1),
                    qk_matmul=round(mm, 1),
                    per_head_other=round(per_head - mm, 1),
                )
            # roofline (plain call; slowest chip): FLOP of the qk matmul, key bytes a chip (lane_ranges: key multicast
            # off, every core reads its band; the 2 query groups of q chunk 128 each read every key: 2 x)
            flop = 2.0 * R * kv * nh * hd
            kbytes = 2 * kv * hd * BFP_BYTES.get(f.get("plain", {}).get("keys", "bfloat8_b"), 1088 / 1024)
            peak = CORES * LOFI_FLOP_CYCLE * ghz * 1e9
            tiles = (R // 32) * (kv // 32)
            d["roofline"] = dict(
                flop_g=round(flop / 1e9, 1),
                tflops=round(flop / (p * 1e-6) / 1e12, 1),
                mm_peak_frac=round(flop / (p * 1e-6) / peak, 3),
                key_mb=round(kbytes / 1e6, 1),
                dram_gbs=round(kbytes / (p * 1e-6) / 1e9, 1),
                dram_frac=round(kbytes / (p * 1e-6) / 1e9 / DRAM_GBS, 3),
                score_tiles_a_core=round(tiles / CORES, 1),
                cycles_a_tile=round(p * 1e-6 * ghz * 1e9 / (tiles / CORES)),
            )
        if "ship" in t and "resumed" in t:
            d["resumed_minus_steady_us"] = round(t["resumed"] - t["ship"], 1)
        per_pos[pos] = d
    fits = {}
    for form in ("ship", "plain", "max", "ring", "k4", "hifi2"):
        pts = [(d["kv"], d[f"{form}_us"]) for d in per_pos.values() if f"{form}_us" in d]
        fr = _fit([x for x, _ in pts], [y for _, y in pts])
        if fr:
            a, b, res = fr
            fits[form] = dict(a_us=round(a, 1), b_us_per_1k_keys=round(b * 1000, 4), max_rel_residual=round(res, 4))
    return dict(per_pos=per_pos, fits=fits)


def report_lines(sm: dict) -> list:
    out = ["IX5 per position (slowest chip, us a call):"]
    for pos, d in sm["per_pos"].items():
        cells = " ".join(f"{k[:-3]} {v}" for k, v in d.items() if k.endswith("_us") and isinstance(v, (int, float)))
        out.append(f"IX5 {pos} kv {d['kv']}: {cells}")
        if "split_us" in d:
            out.append(f"IX5 {pos} split: {d['split_us']}")
        if "roofline" in d:
            out.append(f"IX5 {pos} roofline: {d['roofline']}")
    for k, v in sm["fits"].items():
        out.append(f"IX5 fit {k}: {v}")
    return out
