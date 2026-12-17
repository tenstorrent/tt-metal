#!/usr/bin/env python3
"""Task 2019: seconds of an arm from out/<job>/<arm>/rows.jsonl (secs1971.py's reads, task 2019's rows).

python secs2019.py <arm> [<arm> ...]   prints the text; summary() / text() are used by judge2019.py.
Timed clips only (n > 1: the first clip of a model load is not timed). Per clip the forwards are step_end_s[0] and the
differences of step_end_s; the steady forward is the mean of forwards 2..8 (the first holds the set-up). The arm is
compared with arm A of the SAME job only (B: j1/A; C, C2: j2/A).
Reconcile: forwards x steady + the first forward's extra + the rest of the denoising section after the last forward
+ every other section + what is outside the sections = the whole clip (wall_s)."""
import statistics as st
import sys

import lay2019 as lay

TARGETS = (8.0, 3.7)


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def sd(v):
    return st.stdev(v) if len(v) > 1 else 0.0


def summary(job, arm):
    clips, loads = lay.rows(job, arm)
    rs = sorted((r for r in clips if r.get("n", 0) > 1 and r.get("step_end_s")), key=lambda r: (r["scene"], r["seed"]))
    out = {
        "job": job,
        "arm": arm,
        "clips": len(clips),
        "timed": len(rs),
        "untimed": ["%s s%s" % (r.get("scene"), r["seed"]) for r in clips if r.get("n", 0) <= 1],
        "mm": (loads[-1].get("mm") if loads else None),
        "load_s": (loads[-1].get("load_s") if loads else None),
    }
    if not rs:
        return out
    d = [[r["step_end_s"][0]] + [b - a for a, b in zip(r["step_end_s"], r["step_end_s"][1:])] for r in rs]
    n = min(map(len, d))
    steady_each = [mean(x[1:]) for x in d]
    steady, first = mean(steady_each), mean([x[0] for x in d])
    wall = [r["wall_s"] for r in rs]
    keys = []
    for r in rs:
        keys += [k for k in r.get("sections_s", {}) if k not in keys]
    sec = {k: mean([r["sections_s"].get(k) for r in rs]) for k in keys}
    den = sec.get("denoising")
    last = mean([r["step_end_s"][-1] for r in rs])
    others = {k: v for k, v in sec.items() if k != "denoising" and v is not None}
    outside = mean(wall) - sum(v for v in sec.values() if v is not None)
    rec = {
        "forwards": n,
        "steady_x_n": n * steady,
        "first_extra": first - steady,
        "denoise_after_last": (den - last) if den is not None else None,
        "other_sections": others,
        "outside": outside,
    }
    total = rec["steady_x_n"] + rec["first_extra"] + (rec["denoise_after_last"] or 0.0) + sum(others.values()) + outside
    if den is None:  # no denoising section in the rows: the forwards are counted from their own first end
        total = None
    out.update(
        {
            "scenes_seeds": ["%s s%s" % (r["scene"], r["seed"]) for r in rs],
            "wall_s": round(mean(wall), 3),
            "wall_sd": round(sd(wall), 3),
            "wall_each": wall,
            "forward_steady_s": round(steady, 4),
            "forward_steady_sd": round(sd(steady_each), 4),
            "forward_steady_each": [round(x, 4) for x in steady_each],
            "forward_first_s": round(first, 3),
            "steps_s": [round(mean([x[i] for x in d]), 3) for i in range(n)],
            "sections_s": {k: round(v, 3) for k, v in sec.items() if v is not None},
            "sections_sum": round(sum(v for v in sec.values() if v is not None), 3),
            "decode_device_s": mean([r.get("decode_device_s") for r in rs]),
            "decode_join_s": mean([r.get("decode_join_s") for r in rs]),
            "export_s": mean([r.get("export_s") for r in rs]),
            "reconcile": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()},
            "reconcile_sum": None if total is None else round(total, 3),
            "load1": [r.get("load1") for r in rs],
            "aiclk": [r.get("aiclk") for r in rs][:2],
            "misses": [sum((r.get("misses") or {}).values()) for r in rs],
            "against": {
                ("%.1f" % t): {"over_s": round(mean(wall) - t, 3), "times": round(mean(wall) / t, 2)} for t in TARGETS
            },
        }
    )
    return out


def both(arm):
    """The arm's seconds and arm A's of the same job, with the saving."""
    job = lay.job_of(arm)
    a, b = summary(job, lay.REF), summary(job, arm)
    out = {"arm": b, "ref": a}
    if a.get("timed") and b.get("timed"):
        out["saved"] = {
            "clip_s": round(a["wall_s"] - b["wall_s"], 3),
            "forward_s": round(a["forward_steady_s"] - b["forward_steady_s"], 4),
            "forwards_x_n_s": round(b["reconcile"]["forwards"] * (a["forward_steady_s"] - b["forward_steady_s"]), 3),
            "ref_wall_sd": a["wall_sd"],
            "arm_wall_sd": b["wall_sd"],
        }
    return out


def f(v, n=3):
    return "-" if v is None else ("%." + str(n) + "f") % v


def one(s):
    L = [
        "%s/%s: %d clip rows, %d timed (%s)%s"
        % (
            s["job"],
            s["arm"],
            s["clips"],
            s["timed"],
            ", ".join(s.get("scenes_seeds", [])) or "none",
            "; not timed: " + ", ".join(s["untimed"]) if s["untimed"] else "",
        )
    ]
    if not s.get("timed"):
        return L
    L.append(
        "  a forward (steady, forwards 2-%d): %s s (SD over clips %s); first forward %s s; forwards: %s"
        % (
            s["reconcile"]["forwards"],
            f(s["forward_steady_s"], 4),
            f(s["forward_steady_sd"], 4),
            f(s["forward_first_s"]),
            " ".join(f(x) for x in s["steps_s"]),
        )
    )
    L.append(
        "  a clip: %s s (SD %s; each %s)" % (f(s["wall_s"]), f(s["wall_sd"]), " ".join(f(x, 2) for x in s["wall_each"]))
    )
    L.append(
        "  stages: %s; sum %s; VAE decode device %s s, join %s s (inside its stage); export %s s (not in the clip)"
        % (
            ", ".join("%s %s" % (k, f(v)) for k, v in s["sections_s"].items()),
            f(s["sections_sum"]),
            f(s["decode_device_s"]),
            f(s["decode_join_s"]),
            f(s["export_s"], 2),
        )
    )
    r = s["reconcile"]
    parts = [
        "%d x %s = %s" % (r["forwards"], f(s["forward_steady_s"], 4), f(r["steady_x_n"])),
        "first forward's extra %s" % f(r["first_extra"]),
    ]
    if r["denoise_after_last"] is not None:
        parts.append("denoising after the last forward %s" % f(r["denoise_after_last"]))
    parts += ["%s %s" % (k, f(v)) for k, v in r["other_sections"].items()]
    parts.append(
        "%s %s" % ("outside the sections" if r["outside"] >= 0 else "sections overlap (counted twice)", f(r["outside"]))
    )
    L.append("  reconcile: " + " + ".join(parts) + " = %s (clip %s)" % (f(s["reconcile_sum"]), f(s["wall_s"])))
    L.append(
        "  against the targets: "
        + "; ".join("%s s: %+.2f s (%s times)" % (t, v["over_s"], f(v["times"], 2)) for t, v in s["against"].items())
    )
    L.append(
        "  host: load1 %s; aiclk %s; program cache misses %s"
        % (" ".join(str(x) for x in s["load1"]), s["aiclk"], s["misses"])
    )
    return L


def text(arm, b=None):
    b = b or both(arm)
    L = ["Seconds, arm %s against arm %s of the same job (%s); timed clips only" % (arm, lay.REF, b["arm"]["job"])]
    L += one(b["ref"]) + one(b["arm"])
    if "saved" in b:
        s = b["saved"]
        L.append(
            "  saved by %s: %+.3f s a clip (A's clip SD %s, %s's %s); %+.4f s a forward, x %d = %+.3f s"
            % (
                arm,
                s["clip_s"],
                f(s["ref_wall_sd"]),
                arm,
                f(s["arm_wall_sd"]),
                s["forward_s"],
                b["arm"]["reconcile"]["forwards"],
                s["forwards_x_n_s"],
            )
        )
    else:
        L.append("  saved: not known (timed clips of both arms are needed)")
    return "\n".join(L)


if __name__ == "__main__":
    for arm in sys.argv[1:]:
        print(text(arm))
