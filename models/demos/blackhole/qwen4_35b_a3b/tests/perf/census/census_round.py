# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP7 CENSUS addendum: every device program of ONE MTP k=1 V2 round (stages A | P | B + the commit) of one chip slice, same rows / report as ``census.py`` (the plain step).

    chips.sh run b5-model -- python census_round.py --live 4 --out DIR/round        # profiler on: kernel us per program
    sim.sh run b5-census -- python census_round.py --live 4 --layers 4 --names-only --out DIR/round_sim   # no profiler: programs per round by graph capture
    python census_report.py DIR/round                                              # census.md / census.jsonl of the round

The round runs eagerly (``use_trace`` off) on ``MtpV2Model`` (slice, ``SliceGatherHooks``, ``B`` live users = 2 B live rows + dead rows, the shipped dead-row lever): every layer segment (HC read, ``mixer_v2``, MoE, HC write),
the dead-row fill, the PLE two-call, the head, every segment of the MTP draft (``draft.body`` driven between its Seams) and the commit are captured (names) and attributed (profiler read).  Host feeds of the round
(``copy_host_to_device_tensor``) are counted.  Stage ``C`` = the commit.  The V2 round of B = 32 does not exist yet (64 rows, WP8): B in 4 | 8 | 16.
"""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--live", type=int, default=4, help="B users of the V2 round (2 B live rows): 4 | 8 | 16")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--chip", type=int, default=0)
    ap.add_argument("--root", default="/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--context", type=int, default=4224)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt-len", type=int, default=4)
    ap.add_argument(
        "--names-only",
        action="store_true",
        help="no device profiler (the simulator): rows = graph-capture primitives, us = 0",
    )
    return ap.parse_args()


A = parse()
if not A.names_only:
    os.environ.update(
        TT_METAL_DEVICE_PROFILER="1", TT_METAL_PROFILER_MID_RUN_DUMP="1", TT_METAL_PROFILER_CPP_POST_PROCESS="1"
    )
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
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import MtpV2Model  # noqa: E402

OUT = Path(A.out)
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / f"census_eager_B{A.live}.jsonl"


def emit(**kw):
    line = json.dumps(kw, default=str)
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def read_programs(mesh) -> list[dict]:
    """The programs of the last ``ReadDeviceProfiler`` in dispatch order (see census.py)."""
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
            out.append(dict(uid=(int(uid.trace_id_counter), int(uid.runtime_id)), kernel_ns=k.duration, start_ns=k.start_timestamp, end_ns=k.end_timestamp,
                            fw_ns=fw.duration if fw else None, cores=int(p.core_count)))  # fmt: skip
    out.sort(key=lambda d: d["uid"])
    return out


class RoundCensus:
    def __init__(self, mesh, model):
        self.mesh, self.model, self.B = mesh, model, A.live
        self.rows, self.mismatch, self.on = [], [], False
        self.stage, self.generic, self.copies = "A", [], dict(copies=0, bytes=0, host_us=0.0)
        self.n_draft = 0

    def flush(self, seg: dict, cap) -> None:
        names = [n["params"].get("name", "") for n in (cap or []) if n.get("node_type") == "function_start"]
        prim = [x for x in names if x.startswith("ttnn::prim::") or "DeviceOperation" in x]
        progs = read_programs(self.mesh)
        if A.names_only:
            progs = [dict(kernel_ns=0, fw_ns=0, start_ns=0, end_ns=0, cores=0) for _ in prim]
        rows, ok = CT.make_rows(self.B, self.stage, seg, progs, CT.name_programs(prim, self.generic))
        self.rows += rows
        if not ok:
            self.mismatch.append(f"{seg['label']}({len(prim)} names/{len(progs)} programs)")
        for r in rows:
            emit(ev="row", **r)

    def captured(self, orig, seg_fn):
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

        return f

    def wrap(self, obj, attr, seg_fn):
        setattr(obj, attr, self.captured(getattr(obj, attr), seg_fn))

    def wrap_generator(self, obj, attr, label):
        """``obj.attr(...)`` is a generator that yields Seams: capture every stretch between two yields."""
        orig = getattr(obj, attr)

        def gen(*a, **k):
            g = orig(*a, **k)
            sent, i = None, 0
            while True:
                if self.on:
                    self.generic = []
                    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
                try:
                    seam = g.send(sent)
                except StopIteration:
                    if self.on:
                        self.flush(
                            dict(label=f"{label}.{i}", layer=-1, kind="", sub=label), ttnn.graph.end_graph_capture()
                        )
                    return
                except BaseException:
                    if self.on:
                        ttnn.graph.end_graph_capture()
                    raise
                if self.on:
                    self.flush(dict(label=f"{label}.{i}", layer=-1, kind="", sub=label), ttnn.graph.end_graph_capture())
                i += 1
                sent = yield seam

        setattr(obj, attr, gen)

    def install(self):
        m, p = self.model, self.model.parts
        fixed = lambda label, sub: (lambda a, k: dict(label=label, layer=-1, kind="", sub=sub))  # noqa: E731
        for idx, layer in enumerate(m.layers):
            i, kind = m.layer_ids[idx], layer.kind

            def seg(sub_of, i=i, kind=kind):
                return lambda a, k: dict(label=f"L{i:02d}.{sub_of(a)}", layer=i, kind=kind, sub=sub_of(a))

            self.wrap(layer, "hc_read", seg(lambda a: f"hc_read_{a[0]}"))
            self.wrap(layer, "mixer_v2", seg(lambda a: "mixer"))
            self.wrap(layer, "moe", seg(lambda a: "moe"))
            self.wrap(layer, "hc_write", seg(lambda a: f"hc_write_{a[0]}"))
        for name, sub in (
            ("residual", "embed"),
            ("head_logits", "head_logits"),
            ("tail", "tail"),
            ("resolve", "resolve"),
            ("copy_into", "copy"),
        ):
            if hasattr(p, name):
                self.wrap(p, name, fixed(sub, sub))
        self.wrap(m, "_ple", fixed("ple", "ple"))
        self.wrap(m.v2, "fill_dead", fixed("dead_rows", "dead_rows"))
        self.wrap(m.hooks, "candidate_gather", fixed("gather", "gather"))
        self.wrap_generator(m.draft, "body", "draft")
        self.wrap(m, "_commit_body", fixed("commit", "commit"))
        run_stage, commit_body = m._run_stage, m._commit_body

        def rs(st, ctx):
            self.stage = st.name
            return run_stage(st, ctx)

        m._run_stage = rs

        def cb():
            self.stage = "C"
            return commit_body()

        m._commit_body = cb
        generic_op, copy_h2d = ttnn.generic_op, ttnn.copy_host_to_device_tensor

        def go(tensors, descriptor, *a, **k):
            if self.on:
                try:
                    self.generic.append(CT.kernel_label([kd.kernel_source for kd in descriptor.kernels]))
                except Exception:  # noqa: BLE001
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


def main():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3

    emit(ev="start", mode="round", B=A.live, layers=A.layers, names_only=A.names_only)
    gdn_p3.configure()
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        opts = M.ModelOptions(
            context=A.context, live=A.live, split_trace=True, ple_mode="mmap", mtp_lanes=True, use_trace=False
        )
        t0 = time.time()
        m = MtpV2Model(
            mesh,
            CFG,
            A.root,
            chip=A.chip,
            layer_ids=list(range(A.layers)),
            options=opts,
            hooks=M.SliceGatherHooks(A.chip),
        )
        emit(ev="built", secs=round(time.time() - t0, 1), dead_rows=m.v2.dead_rows, stages=[st.name for st in m.stages])
        B = A.live
        g = torch.Generator().manual_seed(A.seed)
        prompts = torch.randint(0, CFG.vocab_size, (B, A.prompt_len), generator=g).tolist()
        t0 = time.time()
        res = m.generate_mtp(prompts, 1)  # compiles every program (eager prefill rounds + one decode round)
        emit(ev="warm", secs=round(time.time() - t0, 1), rounds=len(res.rounds))
        c = RoundCensus(mesh, m)
        c.install()
        read_programs(mesh)  # drop what the warm-up left in the profiler
        x = torch.randint(0, CFG.vocab_size, (B,), generator=g)
        d = torch.randint(0, CFG.vocab_size, (B,), generator=g)
        pos = np.full(B, A.prompt_len + 4, dtype=np.int64)
        acc = np.arange(B) % 2 == 0
        c.on = True
        t0 = time.time()
        m.round(x, d, pos)
        m.commit(pos, acc)
        c.on = False
        c.stage = "rest"
        c.flush(dict(label="rest", layer=-1, kind="", sub="rest"), None)
        rest = [r for r in c.rows if r["seg"] == "rest"]
        emit(ev="eager_done", B=B, programs=len(c.rows), rest_programs=len(rest), secs=round(time.time() - t0, 1), mismatch=c.mismatch, host=c.copies, traced=False,
             by_stage={st: sum(1 for r in c.rows if r["stage"] == st) for st in sorted({r["stage"] for r in c.rows})})  # fmt: skip
        m.close()
    finally:
        ttnn.close_mesh_device(mesh)
    emit(ev="done", mode="round", B=A.live)


if __name__ == "__main__":
    main()
