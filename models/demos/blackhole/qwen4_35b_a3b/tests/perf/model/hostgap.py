# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B5-HOSTGAP: where does the wall-vs-replay gap of the decode step go? ONE chip slice (chips.sh), real converter weights, no new kernel.

  chips.sh run b5-hostgap -- python hostgap.py --layers 40 --steps 100 --label baseline [--lever ...]

Builds ``Qwen4Model`` (identity hooks), runs ``--steps`` greedy decode steps (32 random 8-token prompts, teacher forced, then generated
tokens), and times every host segment of ``step()`` with perf_counter by wrapping the model's methods (no change of behaviour):

    feed_tokens  feed_positions (qsa build / from_torch / h2d)  replay A  feed_ple (lookup / from_torch / h2d)  replay P  replay B  read_tokens

Per steady step it also reports the host timeline (offsets from the start of the step) and a device-stage model: each stage's device time
is measured alone (``stage_us``: back-to-back replays of ONE trace, synchronised), then the step schedule is replayed on those durations
with the measured launch times to predict where the device idles (``bubble_*``). Levers (model options, all default off) are toggled with
``--lever`` (see ``ttnn/model.py`` ``ModelOptions``).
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
OUT = Path("/home/ttuser/ssinghal/qwen4_program/b5/b5-hostgap/logs")
os.environ.setdefault("QWEN4_LAYER_IMPL", "")  # the layer module is in the base tree now


def _term(*_):
    raise SystemExit(143)


signal.signal(signal.SIGTERM, _term)

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG  # noqa: E402

ROOT = "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"


# ------------------------------------------------------------------------------------------------ host timeline recorder
class Recorder:
    """Wraps callables so every call appends (label, depth, t0, t1) to ``events`` (perf_counter seconds)."""

    def __init__(self):
        self.events, self.depth, self.on = [], 0, False

    def wrap(self, obj, name, label):
        orig = getattr(obj, name)

        def f(*a, **k):
            if not self.on:
                return orig(*a, **k)
            d = self.depth
            self.depth += 1
            t0 = time.perf_counter()
            try:
                return orig(*a, **k)
            finally:
                t1 = time.perf_counter()
                self.depth = d
                self.events.append((label, d, t0, t1))

        setattr(obj, name, f)


def instrument(model, rec: Recorder):
    rec.wrap(model, "_feed_tokens", "feed_tokens")
    rec.wrap(model, "_feed_positions", "feed_positions")
    rec.wrap(model, "_feed_ple", "feed_ple")
    rec.wrap(model.driver, "replay", "replay")
    rec.wrap(model.parts, "read_tokens", "read_tokens")
    rec.wrap(model.parts, "read_tokens_async", "read_async")
    rec.wrap(model.parts, "read_tokens_finish", "read_finish")
    if model.parts.ple_host is not None:
        rec.wrap(model.parts.ple_host, "step", "ple_lookup")
    rec.wrap(model.parts, "upload_ple_rows", "ple_upload")
    rec.wrap(ttnn, "from_torch", "from_torch")
    rec.wrap(ttnn, "copy_host_to_device_tensor", "h2d")
    rec.wrap(ttnn, "to_torch", "to_torch")
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs

    rec.wrap(qs.StepInputs, "host", "qsa_build")


def split_steps(events):
    """Group the events of the recorder into steps: one step = from one ``feed_tokens`` to its ``read_tokens`` (depth 0 of those labels)."""
    steps, cur = [], None
    for ev in sorted(events, key=lambda e: e[2]):
        if ev[0] == "feed_tokens" and ev[1] == 0:
            cur = [ev]
            steps.append(cur)
        elif cur is not None:
            cur.append(ev)
    return steps


def summarize_step(evs, prev_end):
    """Per-step numbers (ms) from the events of one step."""
    t0 = evs[0][2]
    top = lambda lab: [e for e in evs if e[0] == lab and e[1] == 0]  # noqa: E731
    one = lambda lab: sum(e[3] - e[2] for e in top(lab)) * 1e3  # noqa: E731
    inside = (
        lambda lab, parent: sum(  # noqa: E731
            e[3] - e[2] for e in evs if e[0] == lab and any(p[2] <= e[2] and e[3] <= p[3] for p in top(parent))
        )
        * 1e3
    )
    reps = sorted((e for e in evs if e[0] == "replay"), key=lambda e: e[2])
    rt = top("read_tokens")
    out = dict(
        wall_ms=(rt[-1][3] - t0) * 1e3,
        feed_tokens=one("feed_tokens"),
        feed_positions=one("feed_positions"),
        qsa_build=inside("qsa_build", "feed_positions"),
        pos_from_torch=inside("from_torch", "feed_positions"),
        pos_h2d=inside("h2d", "feed_positions"),
        tok_from_torch=inside("from_torch", "feed_tokens"),
        tok_h2d=inside("h2d", "feed_tokens"),
        feed_ple=one("feed_ple"),
        ple_lookup=inside("ple_lookup", "feed_ple"),
        ple_from_torch=inside("from_torch", "feed_ple"),
        ple_h2d=inside("h2d", "feed_ple"),
        read_tokens=one("read_tokens"),
        replay_total=sum(e[3] - e[2] for e in reps) * 1e3,
        n_replay=len(reps),
    )
    for i, name in enumerate("APB"[: len(reps)]):
        out[f"launch_{name}_ms"] = (reps[i][3] - reps[i][2]) * 1e3  # enqueue cost of the trace launch
        out[f"launch_{name}_at"] = (reps[i][2] - t0) * 1e3  # start of the launch, offset from the step start
        out[f"launch_{name}_end"] = (reps[i][3] - t0) * 1e3
    out["read_start_at"] = (rt[-1][2] - t0) * 1e3
    out["read_end_at"] = (rt[-1][3] - t0) * 1e3
    if prev_end is not None:
        out["gap_prev_read_end_to_step_start"] = (t0 - prev_end) * 1e3
    return out, rt[-1][3]


def summarize_pipelined(events):
    """Per-iteration numbers (ms) of ``decode_pipelined``: iteration i = from the start of read_finish(i-1) to the start of read_finish(i)."""
    evs = sorted(events, key=lambda e: e[2])
    fin = [e for e in evs if e[0] == "read_finish" and e[1] == 0]
    rows = []
    for a, b in zip(fin[:-1], fin[1:]):
        g = [e for e in evs if a[2] <= e[2] < b[2]]
        top = lambda lab: [e for e in g if e[0] == lab and e[1] == 0]  # noqa: E731
        dur = lambda lab: sum(e[3] - e[2] for e in top(lab)) * 1e3  # noqa: E731
        inside = (
            lambda lab, parent: sum(  # noqa: E731
                e[3] - e[2] for e in g if e[0] == lab and any(p[2] <= e[2] and e[3] <= p[3] for p in top(parent))
            )
            * 1e3
        )
        reps = sorted((e for e in g if e[0] == "replay"), key=lambda e: e[2])
        if len(reps) != 3:
            continue
        rows.append(dict(
            interval_ms=(b[3] - a[3]) * 1e3,
            wait_ms=(a[3] - a[2]) * 1e3,  # host blocked on the event of the previous step (device still running)
            token_to_P_launch_ms=(reps[0][2] - a[3]) * 1e3,  # critical host path: token arrival -> PLE lookup + upload -> P enqueued
            feed_ple=dur("feed_ple"),
            ple_lookup=inside("ple_lookup", "feed_ple"),
            ple_from_torch=inside("from_torch", "feed_ple"),
            ple_h2d=inside("h2d", "feed_ple"),
            feed_positions=dur("feed_positions"),
            qsa_build=inside("qsa_build", "feed_positions"),
            pos_from_torch=inside("from_torch", "feed_positions"),
            pos_h2d=inside("h2d", "feed_positions"),
            read_async=dur("read_async"),
            launch_total=sum(e[3] - e[2] for e in reps) * 1e3,
            B_launch_to_next_wait=(b[2] - reps[1][3]) * 1e3,  # host time between B enqueued and the next blocking wait
        ))  # fmt: skip
    return rows


def stage_us(model, pos, reps=20, windows=5):
    """Device time of ONE stage alone: back-to-back replays of the single trace, synchronised (us per replay, median)."""
    ctx = M.phases(model.cfg, pos)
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


def ahead_ms(model, prompts, res, start=36, reps=3):
    """Device time of the REAL step sequence with the host out of the way: replay the recorded token sequence from a reset state, every host
    feed (token row / ids, positions, PLE rows) enqueued ahead of the device (in-order queue, no reads), synchronise once. ms per step
    over steps ``start..N-1`` (the first ``start`` steps run first and are not timed), mean of ``reps`` passes. Same tokens as the run => the
    same routing/state => the same device time per step, whatever the host does. Needs every variant captured (the run did it).
    """
    n_steps = len(res.steps)
    plen = len(prompts[0])
    inputs = [torch.tensor([p[n] for p in prompts]) if n < plen else res.steps[n - 1].tokens for n in range(n_steps)]
    out = []
    for _ in range(reps):
        model.reset_state()
        model.driver.sync()
        t0 = None
        for n in range(n_steps):
            if n == start:
                model.driver.sync()
                t0 = time.perf_counter()
            ctx = M.phases(model.cfg, n)
            model._feed_tokens(inputs[n])
            model._feed_positions(n)
            for st in model.stages:
                model._run_stage(st, ctx)
                if st.name == "A":
                    model._feed_ple(inputs[n])
        model.driver.sync()
        out.append((time.perf_counter() - t0) / (n_steps - start) * 1e3)
    return [round(x, 3) for x in out]


def med(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--steps", type=int, default=100, help="decode steps (prompt 8 + generated)")
    ap.add_argument("--chip", type=int, default=0, help="converter chip slice")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--label", default="run")
    ap.add_argument(
        "--lever", action="append", default=[], help="ModelOptions field=value (e.g. device_feed=1); repeatable"
    )
    ap.add_argument("--fused-trace", action="store_true")
    ap.add_argument(
        "--ahead",
        action="store_true",
        help="also time the real token sequence with every host feed enqueued ahead (the device floor)",
    )
    ap.add_argument("--pipelined", action="store_true", help="generate(pipelined=True): needs --lever device_feed=1")
    ap.add_argument("--trace-mb", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt-len", type=int, default=8)
    ap.add_argument("--no-profile", action="store_true", help="no wrappers (timings of the plain model)")
    ap.add_argument(
        "--torch-threads",
        type=int,
        default=0,
        help="torch.set_num_threads (0 = leave): the box runs at load ~16, intra-op threads of the small host tensors thrash",
    )
    a = ap.parse_args()
    if a.torch_threads:
        torch.set_num_threads(a.torch_threads)
    OUT.mkdir(parents=True, exist_ok=True)
    kw = {}
    for item in a.lever:
        k, v = item.split("=")
        cur = getattr(M.ModelOptions, k)
        kw[k] = type(cur)(int(v)) if isinstance(cur, bool) else type(cur)(v)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=a.trace_mb << 20)
    try:
        opts = M.ModelOptions(split_trace=not a.fused_trace, **kw)
        hooks = M.SliceGatherHooks(a.chip) if opts.device_feed else M.Hooks()
        model = M.Qwen4Model(mesh, CFG, a.root, chip=a.chip, layer_ids=list(range(a.layers)), options=opts, hooks=hooks)
        rec = Recorder()
        if not a.no_profile:
            instrument(model, rec)
        g = torch.Generator().manual_seed(a.seed)
        prompts = torch.randint(0, CFG.vocab_size, (32, a.prompt_len), generator=g).tolist()
        new = a.steps - a.prompt_len + 1
        rec.on = not a.no_profile
        t_start = time.perf_counter()
        res = model.generate(prompts, new, pipelined=a.pipelined)
        rec.on = False
        gen_s = time.perf_counter() - t_start
        steady = [s for s in res.steps if s.traced]
        walls = sorted(s.wall_s * 1e3 for s in steady)
        summary = dict(label=a.label, layers=a.layers, chip=a.chip, steps=len(res.steps), steady=len(steady), levers=kw,
                       fused=a.fused_trace, gen_s=round(gen_s, 1))  # fmt: skip
        if walls:
            summary.update(wall_median_ms=round(walls[len(walls) // 2], 3), wall_min_ms=round(walls[0], 3),
                           wall_p25_ms=round(walls[len(walls) // 4], 3), wall_p75_ms=round(walls[3 * len(walls) // 4], 3))  # fmt: skip
        import hashlib

        # fingerprint of the run's FINAL state, taken before any extra replay: last step's candidate row (max logits + local ids) and the
        # residual the PLE stage left in R_buf, plus every step's tokens
        cand = ttnn.to_torch(model._cand).float().reshape(32, -1)[:, :16].contiguous()  # chip slot 0 when gathered
        rbuf = ttnn.to_torch(model.R_buf).float().contiguous()
        summary["final_cand_sha"] = hashlib.sha256(cand.numpy().tobytes()).hexdigest()[:16]
        summary["final_R_sha"] = hashlib.sha256(rbuf.numpy().tobytes()).hexdigest()[:16]
        summary["tokens_sha"] = hashlib.sha256(json.dumps([r.tokens.tolist() for r in res.steps]).encode()).hexdigest()[
            :16
        ]
        last = len(res.steps) - 1
        pos, rep = None, None
        for p in range(last, -1, -1):
            try:
                rep = model.replay_only_us(p)
                pos = p
                break
            except KeyError:
                continue
        if rep:
            summary.update(
                replay_only_pos=pos, replay_only_median_us=rep["median_us"], replay_only_min_us=rep["min_us"]
            )
            summary["stage_us"] = stage_us(model, pos)
        if a.ahead:
            summary["ahead_ms_per_step"] = ahead_ms(model, prompts, res)
            ws = [s_.wall_s * 1e3 for s_ in res.steps[36:]]
            summary["wall_mean_ms_36_"] = round(sum(ws) / len(ws), 3)
        if walls and rep:
            summary["gap_median_ms"] = round(summary["wall_median_ms"] - rep["median_us"] / 1e3, 3)
            summary["gap_min_ms"] = round(summary["wall_min_ms"] - rep["min_us"] / 1e3, 3)
            summary["tok_s_user_wall"] = round(1e3 / summary["wall_median_ms"], 2)
            summary["tok_s_user_replay_only"] = round(1e6 / rep["median_us"], 2)
        if not a.no_profile:
            if a.pipelined:
                per = summarize_pipelined(rec.events)
            else:
                steps = split_steps(rec.events)
                per, prev = [], None
                for evs in steps:
                    row, prev = summarize_step(evs, prev)
                    per.append(row)
                # steady steps = the last len(steady) ones (every stage replayed)
                per = per[-len(steady) :] if steady else per
            keys = sorted({k for r in per for k in r})
            summary["host_ms_median"] = {k: round(med([r[k] for r in per if k in r]), 3) for k in keys}
            summary["host_ms_min"] = {k: round(min(r[k] for r in per if k in r), 3) for k in keys}
            (OUT / f"{a.label}_perstep.json").write_text(json.dumps(per))
        print(json.dumps(summary), flush=True)
        with open(OUT / f"{a.label}.jsonl", "a") as f:
            f.write(json.dumps(summary) + "\n")
        (OUT / f"{a.label}_tokens.json").write_text(json.dumps([r.tokens.tolist() for r in res.steps]))
        model.close()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
