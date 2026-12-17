#!/usr/bin/env python3
"""Task 2058: one line per arm and case over the timed clips: seconds a clip, per forward, stage split, set-up, residue,
host load, chip clock, jobs; 10 s rows carry the gap to 8.0 s. Usage: table2058.py [arm ...]"""
import glob, json, os, statistics as st, sys

OUT = "/home/smarton/fasth3/data/t2058/out"
NAMES = {"hfs": "proxy Flash Sol", "hfd": "proxy Flash dense", "hhs": "proxy HyperFlow Sol", "hhd": "proxy HyperFlow dense",
         "ofd": "ours Flash as served (dense)", "ofc": "ours Flash, proxy's Sol settings", "ohd": "ours HyperFlow as served (dense)",
         "ohc": "ours HyperFlow, proxy's Sol settings", "ohk": "ours HyperFlow, card Sol set-up",
         "phs": "proxy HyperFlow Sol (same submit)", "poc": "ours HyperFlow, proxy's Sol settings (same submit)"}
KIND = {"t": "text", "i": "start picture", "e": "first+last"}


def m(xs):
    return st.mean(xs) if xs else float("nan")


def main():
    arms = sys.argv[1:] or sorted(os.path.basename(p) for p in glob.glob(OUT + "/*") if os.path.exists(p + "/results.jsonl"))
    for arm in arms:
        seen, rows = set(), []
        for line in open(f"{OUT}/{arm}/results.jsonl"):
            r = json.loads(line)
            rows.append(r)
        groups = {}
        for r in rows:  # a later row of the same token replaces an earlier one (a resend)
            groups.setdefault((r["frames"], r["kind"]), {})[r["token"]] = r
        for (frames, kind), g in sorted(groups.items()):
            t = [r for r in g.values() if r.get("timed")]
            if not t:
                continue
            call = [r["call_s"] for r in t]
            fwd = [r["forward_s"] for r in t]
            n = t[0]["forwards"]
            sec = {k: m([sum(r["sections"].get(k, [0])) for r in t]) for k in ("encoder", "denoising", "vae", "audio")}
            setup = sec["denoising"] - n * m(fwd)
            res = m(call) - sum(sec.values())
            load = [r["host"]["load1"] for r in t]
            clk = sorted({r["host"].get("aiclk_min") for r in t} | {r["host"].get("aiclk_max") for r in t})
            jobs = sorted({str(r.get("job")) for r in t})
            secs = "10 s" if frames == 243 else "4 s"
            clips = ", ".join("%s s%s %.2f" % (r["case"], r["seed"], r["call_s"]) for r in t)
            gap = f"; gap to 8.0 s {m(call) - 8.0:+.2f}" if frames == 243 else ""
            print(f"{arm} | {NAMES.get(arm.rstrip('123'), arm)} | {secs} {KIND.get(kind, kind)} | {m(call):.2f} s a clip "
                  f"({clips}) | {n} fwd x {m(fwd):.3f} | "
                  f"text {sec['encoder']:.2f} + denoise {sec['denoising']:.2f} (set-up {setup:.2f}) + decode {sec['vae']:.2f} "
                  f"+ audio {sec['audio']:.2f}, residue {res:+.2f} | export {m([r['export_s'] for r in t]):.2f} (outside the call) | "
                  f"load {min(load):.0f}-{max(load):.0f} | AICLK {clk} | jobs {','.join(jobs)}{gap}")


if __name__ == "__main__":
    main()
