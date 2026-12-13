#!/usr/bin/env python3
# task 1758: the VBench scorer of tt-metal pull request 68772 (models/tt_dit/vbench_tt, head c75cccda0748, unchanged) on
# several clips in one process, one backend. From task 1711's score1711.py; what differs: a list of clips, all five
# models loaded up front (each load timed apart), one score() call a clip with all five dimensions (the seconds of each
# dimension from the scorer's own timings), a checkpoint after each clip, and a clip is only started when the time
# left covers it (a stop inside a device call is the backstop, not the plan).
#   score1758.py --backend cpu|tt --clips FILE --out DIR --run N [--only tag,tag] [--budget S] [--threads N] [--stop-file F]
# FILE: lines "<tag> <path>". Record: <out>/<backend>-run<N>.json, {"clips": {tag: {...}}, "calls": [...]}.
# Exit 0 all clips done, 7 stopped on time (send it again: clips done are kept), 6 failed.
import argparse
import json
import os
import signal
import sys
import time
import traceback

DIMS = ["subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness", "dynamic_degree"]


class Stop(Exception):
    pass


def num(v):
    return None if v is None else float(v)


def load1():
    with open("/proc/loadavg") as f:
        return float(f.read().split()[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["cpu", "tt"], required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--budget", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--stop-file", default="")
    ap.add_argument("--first-s", type=float, default=200.0, help="seconds kept free for the first clip of a process")
    ap.add_argument("--later-s", type=float, default=90.0, help="seconds kept free for a later clip")
    a = ap.parse_args()

    t0 = time.time()
    clips = []
    with open(a.clips) as f:
        for line in f:
            p = line.split()
            if len(p) == 2 and not p[0].startswith("#"):
                clips.append((p[0], p[1]))
    only = [x for x in a.only.split(",") if x]
    if only:
        clips = [c for c in clips if c[0] in only]
    if not clips:
        print("no clip to score", flush=True)
        return 6
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "%s-run%d.json" % (a.backend, a.run))
    rec = {"backend": a.backend, "run": a.run, "clips": {}, "calls": []}
    if os.path.exists(path):
        with open(path) as f:
            rec = json.load(f)

    def save():
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def say(msg):
        print("%s %s" % (time.strftime("%H:%M:%S"), msg), flush=True)

    def on_signal(signum, frame):
        raise Stop("signal %d" % signum)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    if a.budget:
        signal.signal(signal.SIGALRM, on_signal)
        signal.alarm(a.budget)

    def check_stop():
        if a.stop_file and os.path.exists(a.stop_file):
            raise Stop("stop file")

    def done(tag):
        c = rec["clips"].get(tag)
        return bool(c) and all(c["dims"].get(d, {}).get("value") is not None for d in DIMS)

    todo = [c for c in clips if not done(c[0])]
    if not todo:
        say("RESULT DONE nothing left")
        return 0
    call = {"start": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "load1_start": load1(), "pid": os.getpid(), "clips": []}
    rec["calls"].append(call)
    scorer_mod = None
    rc = 0
    try:
        check_stop()
        import torch

        from models.tt_dit.vbench_tt import scorer as scorer_mod

        if a.threads:
            torch.set_num_threads(a.threads)
        call["torch_threads"] = torch.get_num_threads()
        call["torch"] = torch.__version__
        sc = scorer_mod.get_scorer(a.backend)
        call["tolerance"] = {d: scorer_mod.SCORE_TOLERANCE.get(d) for d in DIMS}
        call["load_wall_by_dim"] = {}
        tl = time.time()
        for d in DIMS:
            check_stop()
            t = time.time()
            say("load %s" % d)
            sc.load([d])
            call["load_wall_by_dim"][d] = round(time.time() - t, 2)
        call["load_s"] = {k: round(v, 2) for k, v in getattr(sc.models, "load_s", {}).items()}
        call["load_wall_s"] = round(time.time() - tl, 1)
        if a.backend == "tt":
            try:
                m = sc.models.mesh
                m = m() if callable(m) else m
                call["mesh"] = {"shape": str(m.shape), "devices": m.get_num_devices()}
            except Stop:
                raise
            except Exception:
                tb = traceback.format_exc()
                call["mesh"] = {"error": tb[:700] + " ... " + tb[-600:]}
                save()
                raise
        save()
        say("loaded: %s" % json.dumps({k: call.get(k) for k in ("load_wall_by_dim", "load_wall_s", "mesh", "torch_threads")}))

        nth = 0
        for tag, clip in todo:
            check_stop()
            if a.budget:
                left = a.budget - (time.time() - t0)
                need = a.first_s if nth == 0 else a.later_s
                if left < need:
                    raise Stop("%.0f s left, a clip needs %.0f s" % (left, need))
            nth += 1
            before = dict(sc.timings)
            row = {
                "clip": clip,
                "nth_in_process": nth,
                "pid": os.getpid(),
                "at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "load1_start": load1(),
                "mode": "one call",
                "dims": {},
            }
            t = time.time()
            vals, err = {}, None
            try:
                vals = sc.score(clip, dimensions=list(DIMS))
            except Stop:
                raise
            except Exception:
                err = traceback.format_exc()[-1500:]
            row["wall_s"] = round(time.time() - t, 3)
            for d in DIMS:
                row["dims"][d] = {"value": num(vals.get(d)), "metric_s": round(sc.timings.get(d, 0.0) - before.get(d, 0.0), 3)}
            if err:
                # one call failed: each dimension in a call of its own, so one failing dimension does not hide the others
                row["mode"] = "one call failed, then a call a dimension"
                row["one_call_error"] = err
                say("clip %s: the one call failed, a call a dimension now: %s" % (tag, err[-300:].replace("\n", " | ")))
                t = time.time()
                for d in DIMS:
                    check_stop()
                    b = sc.timings.get(d, 0.0)
                    td = time.time()
                    try:
                        v = num(sc.score(clip, dimensions=[d]).get(d))
                        row["dims"][d] = {"value": v, "metric_s": round(sc.timings.get(d, 0.0) - b, 3), "call_s": round(time.time() - td, 3)}
                    except Stop:
                        raise
                    except Exception:
                        row["dims"][d] = {"value": None, "error": traceback.format_exc()[-1500:], "call_s": round(time.time() - td, 3)}
                row["wall_s"] = round(time.time() - t, 3)
            fm = getattr(sc, "last_flow_magnitudes", None)
            if fm is not None:
                try:
                    row["flow_magnitudes"] = [round(float(x), 4) for x in fm]
                except Exception:
                    pass
            row["load1_end"] = load1()
            rec["clips"][tag] = row
            call["clips"].append(tag)
            save()
            say(
                "CLIP %s nth %d wall %.1f s: %s"
                % (tag, nth, row["wall_s"], " ".join("%s=%s/%.1fs" % (d[:4], row["dims"][d].get("value"), row["dims"][d].get("metric_s", 0)) for d in DIMS))
            )
        bad = [c[0] for c in clips if not done(c[0])]
        if bad:
            say("RESULT FAILED a dimension has no value on: %s" % ",".join(bad))
            rc = 6
        else:
            say("RESULT DONE")
    except Stop as e:
        call["stopped"] = str(e)
        say("RESULT STOPPED %s" % e)
        rc = 7
    except Exception:
        call["failed"] = traceback.format_exc()[-3000:]
        say("RESULT FAILED " + call["failed"])
        rc = 6
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        call["end"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
        call["wall_s"] = round(time.time() - t0, 1)
        call["load1_end"] = load1()
        save()
        if scorer_mod is not None:
            try:
                tc = time.time()
                scorer_mod.close_scorer(a.backend)
                call["close_s"] = round(time.time() - tc, 1)
                save()
                say("closed")
            except Exception:
                say("close failed: " + traceback.format_exc()[-800:])
    return rc


if __name__ == "__main__":
    sys.exit(main())
