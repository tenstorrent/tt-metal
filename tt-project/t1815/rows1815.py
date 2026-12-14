#!/usr/bin/env python3
"""t1815 rows: formats only (stdlib). Part 1: seconds per clip from the job's records.
rows1815.py seconds OUT_DIR  -> prints the seconds lines; the other parts are added by rows1815b.py"""
import json, os, statistics as st, sys

LT = "t1815-served"
KINDS = (("text", "st1s-n243-f4-t-s%d-d3"), ("first+last", "ex4s-n243-f4-e-s%d-d3"))
SEEDS = (42, 43, 44)
TARGET = 8.0


def rec(d, tok):
    return json.load(open(os.path.join(d, "%s-%s.json" % (LT, tok))))


def split(r):
    m, fs, se = r["marks"], r["forward_start_t"], r["step_t"]
    fw = [round(e - s, 3) for s, e in zip(fs, se)]
    gaps = [round(fs[i + 1] - se[i], 3) for i in range(len(fs) - 1)]
    p = {
        "call": r["call_s"],
        "forwards": fw,
        "encode": round(m["encoder:end"] - m["encoder:start"], 3),
        "setup": round(fs[0] - m["denoising:start"], 3),
        "between": gaps,
        "after": round(m["denoising:end"] - se[-1], 3),
        "audio": round(m["audio:end"] - m["audio:start"], 3),
        "decode": round(m["vae:end"] - m["vae:start"], 3),
        "pre": round(m["denoising:start"] - m["encoder:end"], 3),
    }
    dp = r.get("decode_profile") or {}
    p["decode_device"] = round(dp.get("device", 0), 3)
    p["decode_join"] = round(dp.get("readback", 0) + dp.get("blend", 0) + dp.get("stitch", 0), 3)
    known = sum(fw) + p["encode"] + p["setup"] + sum(gaps) + p["after"] + p["audio"] + p["decode"] + p["pre"]
    p["other"] = round(p["call"] - known, 3)
    p["load1"] = round(r["host"]["load1"], 1)
    p["padded"], p["rows"] = r["padded"], r["rows"]
    p["stages"] = [(s[1], s[3]) for s in r["sdpa_stages"]]
    p["dense"] = r.get("sol_dense_set")
    p["ok"] = bool(r.get("sdpa_arm_ok")) and bool(r.get("sol_dense_ok")) and not r.get("warm_up_clip")
    p["lowres"] = r.get("lowres_clip")
    p["packed"] = r.get("packed")
    p["export"] = r.get("export_s")
    return p


def seconds(d):
    out, L = {}, []
    for kind, pat in KINDS:
        for arm, suf in (("twin", ""), ("arm", "-r")):
            ps = [split(rec(d, pat % s + suf)) for s in SEEDS]
            out[kind, arm] = ps
            for s, p in zip(SEEDS, ps):
                f = " ".join("%.2f" % x for x in p["forwards"])
                L.append(
                    "%s | %s s%d | %.2f s (to 8.0: %+.2f) | forwards %s = %.2f | encode %.2f before %.2f set-up %.2f between %s | after %.2f audio %.2f | video decode %.2f (device %.2f, readback + joining %.2f) | other %+.2f | padded %s | stages (padded rows, steps) %s | all dense %s | load1 %.1f | checks ok %s"
                    % (arm, kind, s, p["call"], p["call"] - TARGET, f, sum(p["forwards"]), p["encode"], p["pre"], p["setup"],
                       "+".join("%.2f" % g for g in p["between"]), p["after"], p["audio"], p["decode"], p["decode_device"], p["decode_join"],
                       p["other"], p["padded"], p["stages"], all(p["dense"] or [False]), p["load1"], p["ok"]))
    S = []
    for kind, _ in KINDS:
        t, a = out[kind, "twin"], out[kind, "arm"]
        mt, ma = st.median(p["call"] for p in t), st.median(p["call"] for p in a)
        S.append("%s | twin %s median %.2f s (to 8.0: %+.2f) | arm %s median %.2f s (to 8.0: %+.2f) | saved %.2f s (per seed %s) | load1 twin %s arm %s"
                 % (kind, " ".join("%.2f" % p["call"] for p in t), mt, mt - TARGET, " ".join("%.2f" % p["call"] for p in a), ma, ma - TARGET, mt - ma,
                    " ".join("%.2f" % (x["call"] - y["call"]) for x, y in zip(t, a)),
                    "-".join("%.1f" % v for v in (min(p["load1"] for p in t), max(p["load1"] for p in t))),
                    "-".join("%.1f" % v for v in (min(p["load1"] for p in a), max(p["load1"] for p in a)))))
        for arm, ps in (("twin", t), ("arm", a)):
            mean = lambda k: sum(p[k] for p in ps) / len(ps)
            n = len(ps[0]["forwards"])
            full = [sum(p["forwards"][1:]) / (n - 1) for p in ps]
            first = [p["forwards"][0] for p in ps]
            mf, m1 = sum(full) / 3, sum(first) / 3
            btw = sum(sum(p["between"]) for p in ps) / 3
            parts = m1 + (n - 1) * mf + mean("encode") + mean("pre") + mean("setup") + btw + mean("after") + mean("audio") + mean("decode")
            S.append("reconcile %s | %s (mean of 3 clips, seconds): first forward %.3f + full-size forwards %d x %.3f = %.3f + encode %.3f + before the loop %.3f + set-up %.3f + between forwards %.3f + after the last forward %.3f + audio decode %.3f + video decode %.3f = %.3f | whole clip %.3f | residue %+.3f (time between the marks)"
                     % (arm, kind, m1, n - 1, mf, (n - 1) * mf, mean("encode"), mean("pre"), mean("setup"), btw, mean("after"), mean("audio"), mean("decode"), parts, mean("call"), mean("call") - parts))
    return out, L, S


if __name__ == "__main__":
    o, L, S = seconds(sys.argv[2])
    print("\n".join(L)); print("\n".join(S))
