# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP7 CENSUS: every device program of one plain decode step of ONE chip slice, with count, device time, in-trace slot and gap (b6 brief 'Program-count budget').

    chips.sh run b5-model -- python census.py --mode eager  --live 4  --out DIR     # eager step, device profiler read after every segment -> one row per program
    chips.sh run b5-model -- python census.py --mode replay --live 4  --out DIR     # TT_METAL_TRACE_PROFILER=1: every stage trace replayed once under the profiler -> in-trace start / end per program
    chips.sh run b5-model -- python census.py --mode time   --live 4  --out DIR     # no profiler: replay-only us of the step and of every stage, wall per step
    python census_report.py DIR                                                    # merge -> DIR/census.jsonl + DIR/census.md ranked by us

``census.sh`` runs all of it for B = 4 and B = 32 (one claimed chip, ~25 min).  The modes are separate processes because the profiler's trace-only mode excludes eager programs, and the timing run must have the
profiler off.  Names: a ttnn graph capture of every segment (the same dispatch order as the programs), generic_op programs by their kernel directory (``ttnn.generic_op`` is wrapped to record it).  SIGTERM-clean.
"""

import argparse
import json
import os
import signal
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["eager", "replay", "time"], required=True)
    ap.add_argument("--live", type=int, default=4, help="B: live users of the plain decode step (4 | 8 | 16 | 32)")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--chip", type=int, default=0, help="converter chip slice (weights)")
    ap.add_argument("--root", default="/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1")
    ap.add_argument("--out", required=True, help="output directory (census_<mode>_B<B>.jsonl)")
    ap.add_argument(
        "--warm-steps", type=int, default=0, help="decode steps before the census (0 = 16 eager / 24 traced)"
    )
    ap.add_argument("--trace-mb", type=int, default=256)
    ap.add_argument(
        "--experts",
        action="store_true",
        help="eager mode: also read the router ids after every layer's MoE (rows: live / all) and report the experts of this chip's id range [0, 64) that are active per layer (the bytes the expert kernel must stream)",
    )
    ap.add_argument(
        "--full-profiler",
        action="store_true",
        help="replay mode without TT_METAL_TRACE_PROFILER (trace-only mode asserts on the custom kernels' zone markers: 'Start and end marker names do not match'); the regular profiler tolerates dropped markers",
    )
    ap.add_argument(
        "--names-only",
        action="store_true",
        help="eager mode without the device profiler (the simulator): rows are the graph-capture primitives (names and programs per step), us = 0",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt-len", type=int, default=8)
    ap.add_argument(
        "--lever",
        action="append",
        default=[],
        help="ModelOptions field=value, repeatable (default: ModelOptions.best, the shipped step)",
    )
    return ap.parse_args()


A = parse()
# the device profiler is configured from the environment BEFORE the device opens; the trace-only mode excludes eager programs, 'time' runs without any profiler
for k in (
    "TT_METAL_DEVICE_PROFILER",
    "TT_METAL_PROFILER_MID_RUN_DUMP",
    "TT_METAL_PROFILER_CPP_POST_PROCESS",
    "TT_METAL_TRACE_PROFILER",
):
    os.environ.pop(k, None)
if A.mode in ("eager", "replay") and not A.names_only:
    os.environ.update(
        TT_METAL_DEVICE_PROFILER="1", TT_METAL_PROFILER_MID_RUN_DUMP="1", TT_METAL_PROFILER_CPP_POST_PROCESS="1"
    )
if A.mode == "replay" and not A.full_profiler:
    os.environ["TT_METAL_TRACE_PROFILER"] = "1"
os.environ.setdefault("QWEN4_LAYER_IMPL", "")


def _term(*_):
    raise SystemExit(143)


signal.signal(signal.SIGTERM, _term)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.census import census_tables as CT  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG  # noqa: E402

OUT = Path(A.out)
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / f"census_{A.mode}_B{A.live}.jsonl"


def emit(**kw):
    line = json.dumps(kw, default=str)
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


# ------------------------------------------------------------------------------------------------ profiler access
def read_programs(mesh) -> list[dict]:
    """The programs of the last ``ReadDeviceProfiler``: dict(uid, kernel_ns, fw_ns, start_ns, end_ns, cores) in dispatch (eager) / trace order."""
    ttnn.synchronize_device(mesh)
    if A.names_only:
        return []
    ttnn.ReadDeviceProfiler(mesh)
    data = ttnn.get_latest_programs_perf_data() or {}
    out = []
    for _dev, progs in data.items():
        for p in progs:
            res = p.program_analyses_results
            k, fw = res.get("DEVICE KERNEL DURATION [ns]"), res.get("DEVICE FW DURATION [ns]")
            if k is None:
                continue
            uid = p.program_execution_uid
            out.append(dict(uid=(int(uid.trace_id_counter), int(uid.runtime_id)), trace_id=int(uid.trace_id), kernel_ns=k.duration, start_ns=k.start_timestamp,
                            end_ns=k.end_timestamp, fw_ns=fw.duration if fw else None, cores=int(p.core_count)))  # fmt: skip
    out.sort(key=lambda d: d["uid"])
    return out


# ------------------------------------------------------------------------------------------------ model
def build():
    kw = {}
    for item in A.lever:
        k, v = item.split("=")
        cur = getattr(M.ModelOptions, k)
        kw[k] = type(cur)(int(v)) if isinstance(cur, bool) else type(cur)(v)
    kw.setdefault("ple_warm", False)  # the PLE table gather is host work: not a census item
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=A.trace_mb << 20)
    opts = M.ModelOptions.best(live=A.live, split_trace=True, use_trace=A.mode != "eager", **kw)
    hooks = M.SliceGatherHooks(A.chip) if opts.device_feed else M.Hooks()
    model = M.Qwen4Model(mesh, CFG, A.root, chip=A.chip, layer_ids=list(range(A.layers)), options=opts, hooks=hooks)
    return mesh, model


def warm(mesh, model, steps):
    """``steps`` greedy decode steps of B random prompts (compiles every program, captures the traces of a traced model).  With the profiler on, its buffers are drained after every step."""
    g = torch.Generator().manual_seed(A.seed)
    prompts = torch.randint(0, CFG.vocab_size, (A.live, A.prompt_len), generator=g).tolist()
    t0 = time.time()
    drain = (lambda pos, r: read_programs(mesh)) if A.mode != "time" else None
    res = model.generate(prompts, steps - A.prompt_len + 1, on_step=drain)
    emit(ev="warm", steps=len(res.steps), secs=round(time.time() - t0, 1), traces=len(model._traces), pos=model.pos)
    return res


# ------------------------------------------------------------------------------------------------ eager census
class Census:
    """Wraps the model's per-segment callables: the segment runs inside a graph capture (names), then the device profiler is read (programs, kernel times)."""

    def __init__(self, mesh, model):
        self.mesh, self.model, self.B = mesh, model, A.live
        self.rows, self.mismatch, self.on = [], [], False
        self.stage, self.generic, self.copies = "A", [], dict(copies=0, bytes=0, host_us=0.0)
        self.layer_open = None

    # a segment = one top-level call of the step body
    def flush(self, seg: dict, cap) -> None:
        names = [n["params"].get("name", "") for n in (cap or []) if n.get("node_type") == "function_start"]
        prim = [x for x in names if x.startswith("ttnn::prim::") or "DeviceOperation" in x]
        progs = read_programs(self.mesh)
        if A.names_only:  # no profiler: one zero-time program per primitive of the capture
            progs = [dict(kernel_ns=0, fw_ns=0, start_ns=0, end_ns=0, cores=0) for _ in prim]
        rows, ok = CT.make_rows(self.B, self.stage, seg, progs, CT.name_programs(prim, self.generic))
        self.rows += rows
        if not ok:
            self.mismatch.append(f"{seg['label']}({len(prim)} names/{len(progs)} programs)")
        for r in rows:
            emit(ev="row", **r)

    def expert_hook(self, orig, layer, layer_id):
        """After the layer's MoE (outside the graph capture): the routed ids of every row (fused router output), unique ids per row group."""

        def f(*a, **k):
            out = orig(*a, **k)
            if self.on:
                try:
                    t = self.model.parts.read_all(layer.moe_shard.blk.front.idx)
                    ids = t.reshape(t.shape[0], -1, 8).to(torch.int64)[0].numpy()
                    live = ids[: self.B]
                    local = lambda x, lo=0: int(
                        ((x >= lo) & (x < lo + 64)).sum()
                    )  # noqa: E731  (a chip's expert ids: [lo, lo + 64), chip 0 = [0, 64))
                    ua, ul = np.unique(ids), np.unique(live)
                    self.expert_rows.append(dict(layer=layer_id, all_rows=local(ua), live_rows=local(ul), union_all=int(ua.size), union_live=int(ul.size), chips_all=[local(ua, lo) for lo in (0, 64, 128, 192)], chips_live=[local(ul, lo) for lo in (0, 64, 128, 192)]))  # fmt: skip
                except Exception as e:  # noqa: BLE001 - diagnostics must not stop the census
                    if not self.expert_rows or "error" not in self.expert_rows[-1]:
                        self.expert_rows.append(dict(layer=layer_id, error=f"{type(e).__name__}: {e}"))
            return out

        return f

    def wrap(self, obj, attr, seg_fn):
        orig = getattr(obj, attr)

        def f(*a, **k):
            if not self.on:
                return orig(*a, **k)
            seg = seg_fn(a, k)
            self.generic = []
            ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
            try:
                out = orig(*a, **k)
            finally:
                cap = ttnn.graph.end_graph_capture()
            self.flush(seg, cap)
            return out

        setattr(obj, attr, f)

    def install(self):
        m, p = self.model, self.model.parts
        fixed = lambda label, sub: (lambda a, k: dict(label=label, layer=-1, kind="", sub=sub))  # noqa: E731
        for idx, layer in enumerate(m.layers):
            i, kind = m.layer_ids[idx], layer.kind

            def seg(sub_of, i=i, kind=kind):
                return lambda a, k: dict(label=f"L{i:02d}.{sub_of(a)}", layer=i, kind=kind, sub=sub_of(a))

            self.wrap(layer, "hc_read", seg(lambda a: f"hc_read_{a[0]}"))
            self.wrap(layer, "mixer", seg(lambda a: "mixer"))
            self.wrap(layer, "moe", seg(lambda a: "moe"))
            self.wrap(layer, "hc_write", seg(lambda a: f"hc_write_{a[0]}"))
        if A.experts:
            self.expert_rows = []
            for idx, layer in enumerate(m.layers):
                layer.moe = self.expert_hook(layer.moe, layer, m.layer_ids[idx])
        for name, sub in (
            ("residual", "embed"),
            ("residual_from_token_row", "embed"),
            ("head_logits", "head_logits"),
            ("tail", "tail"),
            ("resolve", "resolve"),
            ("copy_into", "copy"),
        ):
            if hasattr(p, name):
                self.wrap(p, name, fixed(sub, sub))
        if getattr(p, "ple", None) is not None:
            self.wrap(p.ple, "step", fixed("ple", "ple"))
        self.wrap(m.hooks, "candidate_gather", fixed("gather", "gather"))
        # stage name for the rows
        run_stage = m._run_stage

        def rs(st, ctx):
            self.stage = st.name
            return run_stage(st, ctx)

        m._run_stage = rs
        # generic_op programs get their kernel directory as name; host-feed copies are counted
        generic_op, copy_h2d = ttnn.generic_op, ttnn.copy_host_to_device_tensor

        def go(tensors, descriptor, *a, **k):
            if self.on:
                try:
                    self.generic.append(CT.kernel_label([kd.kernel_source for kd in descriptor.kernels]))
                except Exception:  # noqa: BLE001 - an unknown descriptor type must not stop the census
                    self.generic.append("generic:?")
            return generic_op(tensors, descriptor, *a, **k)

        def cp(host, dev, *a, **k):
            if not self.on:
                return copy_h2d(host, dev, *a, **k)
            t0 = time.perf_counter()
            try:
                return copy_h2d(host, dev, *a, **k)
            finally:
                self.copies["copies"] += 1
                self.copies["host_us"] += (time.perf_counter() - t0) * 1e6
                try:
                    self.copies["bytes"] += int(host.volume()) * int(host.element_size())
                except Exception:  # noqa: BLE001
                    pass

        ttnn.generic_op, ttnn.copy_host_to_device_tensor = go, cp


def run_eager():
    mesh, model = build()
    try:
        steps = A.warm_steps or 16
        warm(mesh, model, steps)
        c = Census(mesh, model)
        c.install()
        read_programs(mesh)  # drop everything the warm-up left in the profiler
        tokens = model.last_tokens
        c.on = True
        t0 = time.time()
        res = model.step(tokens)
        c.on = False
        c.flush(dict(label="rest", layer=-1, kind="", sub="rest"), None)  # programs no wrapper claimed (should be none)
        rest = [r for r in c.rows if r["seg"] == "rest"]
        if A.experts:
            er = [r for r in c.expert_rows if "error" not in r]
            emit(ev="experts", B=A.live, layers=len(er), errors=[r for r in c.expert_rows if "error" in r][:1],
                 mean_active_all_rows=round(float(np.mean([r["all_rows"] for r in er])), 2) if er else None,
                 mean_active_live_rows=round(float(np.mean([r["live_rows"] for r in er])), 2) if er else None,
                 max_active_all_rows=max((r["all_rows"] for r in er), default=None), mean_active_per_chip_all=[round(float(np.mean([r["chips_all"][c] for r in er])), 2) for c in range(4)] if er else None, mean_active_per_chip_live=[round(float(np.mean([r["chips_live"][c] for r in er])), 2) for c in range(4)] if er else None, union_all_mean=round(float(np.mean([r["union_all"] for r in er])), 2) if er else None,
                 per_layer=er)  # fmt: skip
        emit(ev="eager_done", B=A.live, programs=len(c.rows), rest_programs=len(rest), secs=round(time.time() - t0, 1), mismatch=c.mismatch, host=c.copies, traced=res.traced,
             by_stage={st: sum(1 for r in c.rows if r["stage"] == st) for st in "APB"})  # fmt: skip
    finally:
        ttnn.close_mesh_device(mesh)


# ------------------------------------------------------------------------------------------------ trace replay under the profiler
def captured_pos(model, last):
    for p in range(last, -1, -1):
        ctx = M.phases(model.cfg, p)
        if all(st.key(ctx) in model._traces for st in model.stages):
            return p, ctx
    raise RuntimeError("no position with every stage captured")


def run_replay():
    mesh, model = build()
    try:
        warm(mesh, model, A.warm_steps or 24)
        pos, ctx = captured_pos(model, model.pos - 1)
        read_programs(mesh)
        for st in model.stages:
            h = model._traces[st.key(ctx)][0]
            try:
                read_programs(mesh)  # flush
                model.driver.replay(h, blocking=True)
                progs = read_programs(mesh)
                latest = max((p["uid"][0] for p in progs), default=0)
                progs = [p for p in progs if p["uid"][0] == latest]  # the last replay only
                emit(ev="replay_stage", B=A.live, stage=st.name, pos=pos, programs=len(progs), trace_ids=sorted({p["trace_id"] for p in progs})[:4],
                     progs=[{k: p[k] for k in ("kernel_ns", "fw_ns", "start_ns", "end_ns", "cores")} for p in progs])  # fmt: skip
            except Exception as e:  # noqa: BLE001 - the eager census stands without the replay profile
                emit(ev="replay_error", stage=st.name, error=f"{type(e).__name__}: {e}")
    finally:
        ttnn.close_mesh_device(mesh)


# ------------------------------------------------------------------------------------------------ clean timing
def stage_us(model, ctx, reps=20, windows=5):
    res = {}
    for st in model.stages:
        h = model._traces[st.key(ctx)][0]
        ws = []
        for _ in range(windows):
            model.driver.sync()
            t0 = time.perf_counter()
            for _ in range(reps):
                model.driver.replay(h, blocking=False)
            model.driver.sync()
            ws.append((time.perf_counter() - t0) / reps * 1e6)
        res[st.name] = round(statistics.median(ws), 1)
    return res


def run_time():
    mesh, model = build()
    try:
        res = warm(mesh, model, A.warm_steps or 24)
        pos, ctx = captured_pos(model, model.pos - 1)
        rep = model.replay_only_us(pos)
        walls = sorted(s.wall_s * 1e3 for s in res.steps if s.traced)
        emit(ev="timing", B=A.live, pos=pos, replay_only_median_us=rep["median_us"], replay_only_min_us=rep["min_us"], stage_us=stage_us(model, ctx),
             wall_median_ms=round(walls[len(walls) // 2], 3) if walls else None, steady_steps=len(walls))  # fmt: skip
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    emit(
        ev="start",
        mode=A.mode,
        B=A.live,
        layers=A.layers,
        env={
            k: os.environ.get(k) for k in ("TT_VISIBLE_DEVICES", "TT_METAL_DEVICE_PROFILER", "TT_METAL_TRACE_PROFILER")
        },
    )
    {"eager": run_eager, "replay": run_replay, "time": run_time}[A.mode]()
    emit(ev="done", mode=A.mode, B=A.live)
