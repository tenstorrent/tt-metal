# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""FIX.15 (agent rule 18, owner 2026-10-30): how many Tensix cores each op of one warm chunk runs on, per chip.

Runs the profile rung's chunk (or one chunk at BRINGUP_POS, fresh state) through the all-device model, warm, with the
program real-time profiler: every program record carries its core count (``core_count``). Each record is charged to
the outermost ttnn call that launched it (testing/profiler.py op mode), so each row is (section, op, shape) with its
calls, the largest core count of any of its programs on any chip, and its kernel ms. Rows above
tt/common.max_worker_cores(mesh) are printed as OVER and listed in generated/ds41_cores/cores<tag>.json; the test
fails if any program exceeds the cap (CORES_AUDIT_STRICT=0: report only). Not a gate.

    PYTHONPATH=$PWD scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_core_audit.py
    DS41_MAX_WORKER_CORES=0 CORES_TAG=_before CORES_AUDIT_STRICT=0 ...   (no cap: the grid every op picks by itself)
    CORES_LOAD=1 ...   (also the model's load and its first, compiling chunk); CORES_SYNC=all (every ttnn op fenced)

CC.1 (OWNER 2026-12-03, agent rule 18: at most 110 cores of a chip run MATMUL; nothing else is capped). Every row is
classified: ``matmul`` (its programs' cores run matmul_tiles / matmul blocks: dense matmuls, grouped_matmul,
sparse_sdpa / sdpa, the RoPE fork, the rms_norm fork's one-hot combine, mhc_post with stats;
``fused`` = a fused op whose non-matmul roles may sit past the cap: the MoE block, the ring indexer score with its
all-gather workers, mhc_post with the feed's ports beyond) or not, and ``capped``: a call of the row passed the matmul
grid (a sub_core_grids / core_grid / max_grid argument of max_worker_cores cores, e.g. mm_cores / max_grid /
worker_grid; inside a gather-hide region, ``cores.in_region``, counted apart), or it passed no grid argument and its
programs ran on exactly max_worker_cores cores where the chip has more (a fork capping itself; the program records carry
a core count, not the cores, so a call given the whole grid whose own work split lands on 110 cores is not counted). Recorded (metrics):
    cores_over_cap<tag>                 rows whose every core runs matmul (not ``fused``) on more than the cap (== 0)
    cores_nonmatmul_capped<tag>         non-matmul rows on the matmul grid, op names in ``first`` (== 0)
    cores_nonmatmul_capped_outside_regions<tag>   the same, rows with a capped call outside a gather-hide region
    cores_nonmatmul_in_regions<tag>     non-matmul rows that ran inside a region (on its 11 x 10 compute sub-device)
CORES_AUDIT_REGIONS=report: rows capped only inside regions are listed and do not fail the test (CC.1P); otherwise
they count in cores_nonmatmul_capped. With DS41_PACKED=on at BRINGUP_CHUNK=8192 the chunk is a packed one
(CORES_PACKED_CASE: lanes4x2k / lanes4x1792s / lanes8x1k, at history CORES_PACKED_POS, default 1024000, through the
serving runtime's held model: tt/packed_device.run_chunk) after its previous chunk; else the profile rung's chunk.
"""

from __future__ import annotations

import bisect
import inspect
import json
import os
import pathlib
import time
from collections import defaultdict

import ttnn
from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.reference.golden import Golden
from models.demos.common.bringup.testing import profiler
from models.demos.common.bringup.testing.harness import begin_chunk, mesh_parametrize, spec
from models.demos.common.bringup.testing.profile import PositionGolden, position, profile_rung
from models.demos.deepseek_v41_flash_d_p.tt import cores as _cores
from models.demos.deepseek_v41_flash_d_p.tt.cores import max_worker_cores
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

OUT = pathlib.Path("generated/ds41_cores")
BATCH_SHARED = True  # FIX.29 / CC.1: takes the model of a bring-up batch process (core/batch.shareable)
BATCH_LAYERS = "executed"  # F285: a performance measurement: the layers a chunk executes (0-20 under decode)
BATCH_ITEM_VARS = (
    "CORES_TAG",
    "CORES_AUDIT_STRICT",
    "CORES_AUDIT_REGIONS",
    "CORES_SYNC",
    "CORES_LOAD",
    "CORES_PACKED_CASE",
    "CORES_PACKED_POS",
)

# CC.1: ops whose every core runs a matmul phase (agent rule 18 holds the whole program to the cap) ...
_MM_WHOLE = ("matmul", "linear", "sparse_sdpa", "scaled_dot_product_attention", "ring_mla", "sdpa", "conv2d")
_MM_BRINGUP = ("rotary_embedding", "rms_norm")  # (the forks: llama's x @ trans_mat; the one-hot combine)
# ... and fused ops with matmul AND other roles (only their matmul cores are capped; their own tests count those:
# tests/test_p17_moe_plan.py, indexer.score_config's ccl_beyond_grid, mhc_post feed_ports_beyond)
_MM_FUSED = ("moe_block", "indexer_score", "routed_expert", "experts_combine", "shared_expert")
_GRID_KW = ("sub_core_grids", "core_grid", "core_range_set", "max_grid", "worker_grid", "cores")


def _base(name: str) -> str:
    return name.split(" @ ")[0].split(".")[-1]


def matmul_kind(name: str, kw: dict):
    """'whole' (every core runs matmul), 'fused' (matmul and other roles), '' (no matmul), None (unknown: a program no
    call launched)."""
    if name.startswith("("):
        return None
    b = _base(name)
    if any(k in name.split(" @ ")[0] for k in _MM_FUSED):  # (e.g. bringup.ds41.moe_block.moe_head: the shared expert)
        return "fused"
    # (no mhc_pre rule: ttnn.bringup.ds41.mhc_pre, the former mhc_pre, and mhc_pre_pack have no matmul; the plain
    # mhc_pre with its projection is glm53_flash_d_p's, DS.3)
    if b == "mhc_post":  # (with stats: X' @ W on every unit core; the feed's ports may sit beyond the cap)
        if kw.get("stats_weight") is None:
            return ""
        return "fused" if kw.get("feed_output") is not None else "whole"
    if any(k in b for k in _MM_WHOLE):
        return "whole"
    if "bringup" in name and any(k in b for k in _MM_BRINGUP):
        return "whole"
    if b in ("rotary_embedding_llama", "rotary_embedding"):
        return "whole"
    return ""


def capped_arg(kw: dict, w, cap: int):
    """(``"cap"`` | ``"full"``, keyword) of a call's grid argument: the matmul grid (max_worker_cores cores from (0, 0))
    or a larger one; None when the call passed no grid (the op's own default: the device's whole grid)."""
    for k in _GRID_KW:
        v = kw.get(k)
        if v is None:
            continue
        try:
            if isinstance(v, ttnn.CoreCoord):
                return ("cap" if v.x * v.y <= cap and (v.x, v.y) == (w.x, w.y) else "full"), k
            if isinstance(v, ttnn.CoreRangeSet):
                return ("cap" if v.num_cores() <= cap else "full"), k
        except Exception:  # (an argument of another type under the same name)
            continue
    return None


def _packed_setup(mesh, s):
    """CC.1 packed mode: (run, layers) for one packed chunk of CORES_PACKED_CASE at history CORES_PACKED_POS through the
    serving runtime's model (its previous chunk run first, untimed: the slots' history)."""
    import torch

    from models.demos.common.bringup.testing import batch
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed.packed_common import switch
    from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD
    from models.demos.deepseek_v41_flash_d_p.tt.packed import GluedChunk, Segment

    lens = {
        "lanes4x2k": (2048,) * 4,
        "lanes4x1792s": (1792,) * 4 + (1024,),
        "lanes8x1k": (1024,) * 8,
    }[os.environ.get("CORES_PACKED_CASE", "lanes4x2k")]
    want = int(os.environ.get("CORES_PACKED_POS", "1024000"))
    chunk = int(s.get("target.chunk"))
    layers = batch.run_layers(s, list(s.layers()), last_chunk=False)
    deploy = int(s.get("deploy.seq") or s.get("target.seq"))
    cap = max(-(-deploy // chunk) * chunk, int(s.data["target"]["seq"]))
    s.data["target"]["seq"] = cap
    os.environ["WALLS_FRESH_SLOTS"] = str(len(lens))
    runtime, adapter, hf, params = SP._runtime(mesh, layers, chunk, cap)
    model = runtime.model
    if model.skip_mode != settings.get("DECODER_SKIP"):
        model.use_decoder_skip(settings.get("DECODER_SKIP"))
    h = min(want, (int(model.max_seq) - chunk) // 64 * 64)  # (the deepest history the held load serves)
    kv = adapter.allocate_kv_cache(mesh_device=mesh, hf_config=hf, params=params)
    states = [runtime.state(kv, k) for k in range(len(lens))]
    shift = 4096
    text = PositionGolden(s, (len(lens) - 1) * shift + h + 2048 + chunk, chunk).tokens()
    print(f"[cores] packed {lens} at history {h}, layers {layers[0]}..{layers[-1]}")

    def one(prev: bool):
        segs, ids = [], []
        for k, n in enumerate(lens):
            st = h - (n if prev else 0)
            segs.append(Segment(k, st, st + n, None))
            ids.append(torch.as_tensor(text[k * shift + st : k * shift + st + n]).long())
        desc = GluedChunk(chunk, tuple(segs))
        inp = PD.make_input(mesh, desc, ids)
        model.sync()
        nat = PD.ids_from_input(mesh, inp, desc)
        profiler.set_layer(layers[0])

        def on_layer(i, _h):
            k = layers.index(i)
            profiler.set_layer(layers[k + 1] if k + 1 < len(layers) else None)

        with switch("PACKED_GLUED", "on"):
            PD.run_chunk(model, desc, nat, states, layers, last=False, on_layer=on_layer, inp=inp)
        model.sync()
        ttnn.deallocate(inp)

    one(True)  # (the slots' previous chunk; its compile)
    return (lambda: one(False)), layers


@mesh_parametrize
def test_core_audit(mesh_device):
    s = spec()
    mesh = mesh_device
    recs = []  # (runtime id, chip, cores, device ns), in arrival order

    def on_batch(batch):
        for r in batch.records:
            f = float(r.frequency) or 1.0
            ns = max(0.0, (int(r.end_timestamp) - int(r.start_timestamp)) / f)
            recs.append((int(r.runtime_id), int(r.chip_id), int(r.core_count), ns))

    cap = max_worker_cores(mesh)
    grid = mesh.compute_with_storage_grid_size()
    wgrid = _cores.worker_grid(mesh)
    capped_mesh = cap < grid.x * grid.y
    # CC.1: per row key, what its calls passed: {"kind": matmul_kind, "cap_out" / "cap_in": capped calls outside / inside
    # a gather-hide region, "in" / "out": calls inside / outside one, "arg": the capped keyword}
    flags = defaultdict(lambda: {"kind": set(), "cap_out": 0, "cap_in": 0, "in": 0, "out": 0, "arg": set(), "full": 0})

    def note(key, name, kw):
        f = flags[key]
        f["kind"].add(matmul_kind(name, kw))
        reg = _cores.in_region()
        f["in" if reg else "out"] += 1
        a = capped_arg(kw, wgrid, cap) if capped_mesh else None
        if a is not None and a[0] == "cap":
            f["arg"].add(a[1])
            f["cap_in" if reg else "cap_out"] += 1
        elif a is not None:
            f["full"] += 1

    def section() -> str:
        return ".".join(str(profiler._P.get("current_full") or "?").split(".")[1:2]) or "?"

    # CORES_SYNC=1 (default): the programs Python dispatches itself (ttnn.generic_op) share
    # runtime ids with the ops around them, so each such call is fenced (sync + settle before and after) and owns the
    # records that arrive inside its fence, named by its caller's file:line
    fenced, depth = [], [0]

    def settle():
        ttnn.synchronize_device(mesh)
        n, t0 = -1, time.monotonic()
        while n != len(recs) and time.monotonic() - t0 < 0.5:
            n = len(recs)
            time.sleep(0.01)

    def where() -> str:
        here = pathlib.Path(__file__).name
        skip = (here, "testing/profiler.py", "ttnn/ttnn/decorators.py")
        fr = [f for f in inspect.stack()[2:] if not any(k in f.filename for k in skip)]
        rel = [f for f in fr if "models/demos" in f.filename or "ttnn/ttnn/bringup" in f.filename]
        f = (rel or fr)[0]
        return f"{f.filename.split('tt-metal/')[-1]}:{f.lineno}"

    def fence(name, fn):
        def wrapped(*a, **k):
            if depth[0]:
                return fn(*a, **k)
            depth[0] += 1
            try:
                settle()
                n0 = len(recs)
                out = fn(*a, **k)
                settle()
                at = where()
                full = profiler._P.get("current_full")
                fenced.append((name, at, full, n0, len(recs)))
                note((section(), f"{name} @ {at}", ""), name, k)
                return out
            finally:
                depth[0] -= 1

        return wrapped

    patched, notes_patch = [], []
    mode = os.environ.get("CORES_SYNC", "1")

    def install():
        if patched or mode not in ("1", "all"):
            return
        # (and every public ttnn.bringup callable: a fork's C++ op the profiler's call bookkeeping does not wrap -
        # flat_routed_expert_with_program, the exchange's programs - is then named by its caller's file:line too)
        names = [(ttnn, "generic_op")]
        ds41 = ttnn.bringup.ds41  # (DS.2-DS.4: every fork the model calls)
        for n in dir(ds41):
            f = getattr(ds41, n, None)
            if n.startswith("_") or inspect.ismodule(f):
                continue
            if inspect.isclass(f) or not callable(f):
                continue
            names.append((ds41, n))
        # (host uploads: a TILE upload may tilize on the device)
        names += [(ttnn, n) for n in ("from_torch", "as_tensor")]
        for mod, name in names:
            orig = getattr(mod, name)
            patched.append((mod, name, orig))
            setattr(mod, name, fence(f"{'bringup.ds41.' if mod is ds41 else ''}{name}", orig))  # noqa
        if mode == "all":  # every ttnn operation fenced: each record owned by the call it arrived in (slow, exact)
            FO = ttnn.decorators.FastOperation
            orig_call = FO.__call__

            def op_call(self, *a, **k):
                return fence(self.python_fully_qualified_name, lambda: orig_call(self, *a, **k))()

            patched.append((FO, "__call__", orig_call))
            FO.__call__ = op_call

    def install_notes():
        """CC.1: every outermost stock op call's grid arguments and region (on top of the profiler's wrapper)."""
        FO = ttnn.decorators.FastOperation
        inner = FO.__call__
        level = [0]

        def call(self, *a, **k):
            if level[0] or depth[0]:
                return inner(self, *a, **k)
            level[0] += 1
            try:
                name = self.python_fully_qualified_name
                name = name[5:] if name.startswith("ttnn.") else name
                note((section(), name, profiler._shape_of(a, k)), name, k)
                return inner(self, *a, **k)
            finally:
                level[0] -= 1

        notes_patch.append((FO, "__call__", inner))
        FO.__call__ = call

    pos = position()
    packed_mode = settings.get("PACKED") == "on" and int(s.get("target.chunk")) == 8192
    load = os.environ.get("CORES_LOAD", "0") == "1" and not packed_mode
    h = None
    load_rows = []
    if packed_mode:
        run, layers = _packed_setup(mesh, s)
    else:
        if pos is not None:
            chunk = int(s.get("target.chunk"))
            rung = {"name": f"pos{pos}", "seq": pos + chunk, "chunk": chunk}
            g = PositionGolden(s, pos, chunk)
            s.data["target"]["seq"] = max(int(s.data["target"]["seq"]), pos + chunk)
        else:
            rung_name = profile_rung(s)
            rung = s.rung(rung_name)
            g = Golden.for_rung(s, rung_name)
        from models.demos.common.bringup.testing import batch

        layers = batch.run_layers(s, [i for i in s.layers() if i in g.layers], last_chunk=False)
        chunk = rung["chunk"]
        start = rung["seq"] - chunk
        # CORES_LOAD=1: the model's load and its first (compile) chunk too - weight / table uploads, the MoE block's
        # build and warm-up - each record owned by the fenced call it arrived in, else "(load, no call)"
        if load:
            install()
            h = ttnn.device.RegisterProgramRealtimeProfilerCallback(on_batch)
        model = s.hooks().device_model(mesh, s, layers, lm_head=False)
        state = model.new_state(rung["seq"])
        prefix = {i: g.state(i, at=start) for i in layers}
        tokens = g.tokens()[start:]
        starts = {i for k, i in enumerate(layers) if k == 0 or layers[k - 1] != i - 1}

        def run():
            if pos is None:
                for i in layers:
                    state.load_prefix(i, prefix[i], start)
            begin_chunk(model, tokens, start)
            h = None
            for i in layers:
                if i in starts:
                    if h is not None:
                        model.free(h)
                    h = model.embed(tokens) if i == 0 else model.from_host(g.layer(g.n_chunks - 1, i)["in"].float())
                profiler.set_layer(i)
                h2 = model.layer(i, h, start, state)
                model.free(h)
                h = h2
            model.sync()
            model.free(h)

        run()  # compile
    if load:
        settle()
        lr = defaultdict(lambda: {"calls": 0, "programs": 0, "cores": 0})
        owned_l = set()
        for name, at, _full, n0, n1 in fenced:
            r = lr[f"{name} @ {at}"]
            r["calls"] += 1
            r["programs"] += len({x[0] for x in recs[n0:n1]})
            r["cores"] = max([r["cores"]] + [x[2] for x in recs[n0:n1]])
            owned_l.update(range(n0, n1))
        free_l = defaultdict(int)
        for k, (rid, _chip, c, _ns) in enumerate(recs):
            if k not in owned_l:
                free_l[(rid, c)] += 0
        by_c = defaultdict(set)
        for rid, c in free_l:
            by_c[c].add(rid)
        for c, ids in by_c.items():
            lr[f"(load, no call) cores {c}"].update(programs=len(ids), cores=c)
        load_rows = sorted(({"op": k, **v} for k, v in lr.items()), key=lambda r: -r["cores"])
        ttnn.device.UnregisterProgramRealtimeProfilerCallback(h)
        recs.clear()
        fenced.clear()
        flags.clear()
    install()
    profiler.enable(mesh, rt=True, calls=True)
    install_notes()
    h = ttnn.device.RegisterProgramRealtimeProfilerCallback(on_batch)
    try:
        run()
        profiler.set_layer(None)
        profiler.signpost("end")
        calls = [dict(c) for c in profiler._P["calls"]]  # before finish_rt drops each call's id range
        marks = list(profiler._P.get("markers") or [])
        profiler.finish_rt()
        time.sleep(0.5)
    finally:
        ttnn.device.UnregisterProgramRealtimeProfilerCallback(h)
        for mod, name, orig in notes_patch:  # (first: the profiler's own wrapper is under it)
            setattr(mod, name, orig)
        profiler.disable()
        for mod, name, orig in patched:
            setattr(mod, name, orig)
    rows = defaultdict(lambda: {"calls": 0, "programs": 0, "cores": 0, "ns": 0.0})
    dev_ns = defaultdict(lambda: defaultdict(float))  # row key -> chip -> device ns (the records' own stamps)
    in_fence = set()
    for name, at, full, n0, n1 in fenced:
        sec = ".".join(str(full or "?").split(".")[1:2]) or "?"
        mine = recs[n0:n1]
        in_fence.update(range(n0, n1))
        key = (sec, f"{name} @ {at}", "")
        r = rows[key]
        r["calls"] += 1
        r["programs"] += len({x[0] for x in mine})
        r["cores"] = max([r["cores"]] + [x[2] for x in mine])
        for x in mine:
            dev_ns[key][x[1]] += x[3]
    cores = {}  # runtime id -> {chip: max cores}, the records no fence owns
    rec_ns = defaultdict(lambda: defaultdict(float))  # runtime id -> chip -> ns
    lo = marks[0][0] if marks else 0
    for k, (rid, chip, c, ns) in enumerate(recs):
        if k not in in_fence:
            rid = lo + (rid - lo) % profiler.RT_ID_SPAN  # (F262: a record's runtime_id is the op id's low 16 bits)
            d = cores.setdefault(rid, {})
            d[chip] = max(d.get(chip, 0), c)
            rec_ns[rid][chip] += ns
    owned = set()
    for c in calls:
        a, b = c["ids"]
        ids = [i for i in range(a, b) if i in cores]
        if not ids:
            continue
        owned.update(ids)
        sec = ".".join(str(c.get("key") or "?").split(".")[1:2]) or "?"
        key = (sec, c["op"], c.get("shape", ""))
        r = rows[key]
        r["calls"] += 1
        r["programs"] += len(ids)
        r["cores"] = max(r["cores"], max(max(v.values()) for i in ids for v in [cores[i]]))
        r["layers"] = sorted(set(r.get("layers", [])) | {str(c.get("key") or "?").split(".")[0]})
        for i in ids:
            for chip, ns in rec_ns[i].items():
                dev_ns[key][chip] += ns
    # programs no wrapped call launched (prepared / generic programs dispatched outside a ttnn op): by section
    starts = [m[0] for m in marks]
    for i in sorted(i for i in cores if i not in owned):
        k = bisect.bisect_right(starts, i) - 1
        full = str(marks[k][2]) if k >= 0 and marks[k][2] is not None else "?"
        sec = ".".join(full.split(".")[1:]) or "?"
        c = max(cores[i].values())
        key = (sec, "(no call)", f"cores {c}")
        r = rows[key]
        r["programs"] += 1
        r["cores"] = max(r["cores"], c)
        for chip, ns in rec_ns[i].items():
            dev_ns[key][chip] += ns
    # device ms per row: the busiest chip's summed program spans (the records' start / end stamps)
    for k, r in rows.items():
        r["ns"] = max(dev_ns[k].values()) if dev_ns.get(k) else 0.0
    full_cores = grid.x * grid.y
    out = []
    for k, v in rows.items():
        f = flags.get(k)
        kinds = (f["kind"] if f else set()) - {None}
        kind = None if not f else ("whole" if "whole" in kinds else "fused" if "fused" in kinds else "")
        on_cap_cores = capped_mesh and v["cores"] == cap
        # (exactly the cap's core count with no grid argument at all: a fork may cap itself; a call that passed the
        # whole grid and lands on 110 cores by its own work split - 1100 tiles, 10 a core - is not capped)
        capped_out = bool(f and f["cap_out"]) or (
            on_cap_cores and not (f and (f["full"] or (f["in"] and not f["out"])))
        )
        capped_in = bool(f and f["cap_in"])
        out.append(
            {
                "section": k[0],
                "op": k[1],
                "shape": k[2],
                **{kk: vv for kk, vv in v.items() if kk != "ns"},
                "ms": round(v["ns"] / 1e6, 4),
                "matmul": kind,
                "capped_outside_regions": capped_out,
                "capped_in_regions": capped_in,
                "region_calls": f["in"] if f else 0,
                "capped_args": sorted(f["arg"]) if f else [],
            }
        )
    out.sort(key=lambda r: (-r["cores"], -r["ms"]))
    over = [r for r in out if r["cores"] > cap and r["matmul"] == "whole"]
    nonmm_out = [r for r in out if r["matmul"] == "" and r["capped_outside_regions"]]
    nonmm_in = [r for r in out if r["matmul"] == "" and r["capped_in_regions"] and not r["capped_outside_regions"]]
    unknown_cap = [r for r in out if r["matmul"] is None and capped_mesh and r["cores"] == cap]
    report_regions = os.environ.get("CORES_AUDIT_REGIONS", "") == "report"
    OUT.mkdir(parents=True, exist_ok=True)
    tag = os.environ.get("CORES_TAG", "") + ("" if pos is None or packed_mode else f"_p{pos}")
    path = OUT / f"cores{tag}.json"
    doc = {"grid": [grid.x, grid.y], "cap": cap, "pos": pos, "packed": packed_mode, "rows": out}
    print(
        f"[cores] grid {grid.x}x{grid.y} ({full_cores}), matmul cap {cap}: {len(out)} (section, op, shape) rows, "
        f"{len(over)} matmul rows over the cap, {len(nonmm_out)} non-matmul rows on the matmul grid outside regions, "
        f"{len(nonmm_in)} only inside gather-hide regions, {len(unknown_cap)} unclassified at {cap}"
    )
    for r in out:
        flag = (
            "OVER"
            if r in over
            else ("NMMC" if r in nonmm_out else "NMMR" if r in nonmm_in else "UNKN" if r in unknown_cap else "    ")
        )
        mm = {"whole": "mm   ", "fused": "fused", "": "-    ", None: "?    "}[r["matmul"]]
        print(
            f"[cores] {flag} {r['cores']:4d} {mm} {r['section']:16s} {r['op']:48s} calls {r['calls']:4d} "
            f"{r['ms']:9.4f} ms  {r['shape'][:100]}"
        )
    for r in load_rows:
        flag = "OVER" if r["cores"] > cap else "    "
        print(
            f"[cores] {flag} {r['cores']:4d} load/compile     {r['op'][:110]:110s} calls {r['calls']:5d} progs {r['programs']}"
        )
    if load_rows:
        over += [dict(r, section="load", matmul=None) for r in load_rows if r["cores"] > cap]
        doc["load"] = load_rows
    path.write_text(json.dumps(doc, indent=1))
    print(f"[cores] wrote {path}")

    def names(rs):
        return sorted({f"{r['section']} {r['op']} ({r['cores']})" for r in rs})

    metrics.record(f"cores_over_cap{tag}", len(over), first=names(over)[:20])
    metrics.record(
        f"cores_nonmatmul_capped{tag}",
        len(nonmm_out) + (0 if report_regions else len(nonmm_in)),
        first=names(nonmm_out + ([] if report_regions else nonmm_in))[:30],
    )
    metrics.record(f"cores_nonmatmul_capped_outside_regions{tag}", len(nonmm_out), first=names(nonmm_out)[:30])
    metrics.record(f"cores_nonmatmul_in_regions{tag}", len(nonmm_in), first=names(nonmm_in)[:30])
    metrics.record(f"cores_unclassified_on_cap{tag}", len(unknown_cap), first=names(unknown_cap)[:20])
    if os.environ.get("CORES_AUDIT_STRICT", "1") == "1":
        assert not over, f"{len(over)} matmul op rows run on more than {cap} cores: " + "; ".join(names(over)[:20])
        bad = nonmm_out + ([] if report_regions else nonmm_in)
        assert not bad, f"{len(bad)} non-matmul op rows on the {cap}-core matmul grid: " + "; ".join(names(bad)[:20])
