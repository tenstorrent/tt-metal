#!/usr/bin/env python3
"""t1736: one row per clip record (json) of the arms: seconds by stage, seconds a forward, host load, noise twin."""
import glob, json, os, statistics, sys

D = sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/flash-sol/out"
ARMS = ["fl1736-stock", "fl1736-sol6", "fl1736-lofi3456", "fl1736-sol5d1", "fl1736-sol6lofi", "fl1736-sol6t10",
        "fl1736-sol36", "fl1736-sol46", "fl1736-sol56", "fl1736-sol36t10", "fl1736-sol46t10", "fl1736-sol56t10"]
recs = {}
for arm in ARMS:
    for p in sorted(glob.glob(f"{D}/{arm}/{arm}-*.json")):
        j = json.load(open(p))
        recs[(arm, os.path.basename(p)[len(arm) + 1:-5])] = j


def span(m, name):
    a, b = m.get(name + ":start"), m.get(name + ":end")
    return None if a is None or b is None else b - a


def f(x, n=2):
    return "  n/a" if x is None else f"{x:5.{n}f}"


print("arm clip | job | text enc | pic enc | set-up | 6 fwd | s/fwd (2-6) | audio dec | video dec | call | export | load1 | noise=stock | timed")
out = []
for (arm, clip), j in recs.items():
    m, st = j["marks"], j["step_t"]
    d0 = m["denoising:start"]
    fw = [st[0] - d0] + [b - a for a, b in zip(st, st[1:])]
    steady = statistics.median(fw[1:])
    setup = fw[0] - steady + (m["denoising:end"] - st[-1])
    base = recs.get((ARMS[0], clip.lstrip("w").replace("-r2", ""))) or recs.get((ARMS[0], clip.replace("-r2", "")))
    same = "n/a" if base is None else str(base.get("noise_sha256") == j.get("noise_sha256"))
    timed = not (j.get("first_clip_of_process") or j.get("warm_up_clip") or j.get("first_of_kind_in_process"))
    row = dict(arm=arm, clip=clip, job=j.get("job"), text=span(m, "encoder"), pic=span(m, "vae_encode"), setup=setup,
               fwd6=6 * steady, steady=steady, fw=fw, audio=span(m, "audio"), vae=span(m, "vae"), call=j["call_s"],
               export=j.get("export_s"), load1=j["host"].get("load1"), same=same, timed=timed,
               sol=j.get("sol_schedule"), latent=j.get("latent_sha256", "")[:16], frames=j.get("frames_sha256", "")[:16])
    out.append(row)
    print(f"{arm[7:]:9s} {clip:26s} | {str(row['job'])[:9]:9s} | {f(row['text'])} | {f(row['pic'])} | {f(setup)} | {f(6 * steady)} | {f(steady, 3)} | "
          f"{f(row['audio'])} | {f(row['vae'])} | {f(row['call'])} | {f(row['export'])} | {f(row['load1'], 1)} | {same:5s} | {'yes' if timed else 'no'}")
json.dump(out, open(os.path.join(os.path.dirname(D), "rows1736.json"), "w"), indent=1)
for arm in ARMS:
    s = {r["sol"] for r in out if r["arm"] == arm}
    if s:
        print(arm, "sol_schedule:", "; ".join(str(x)[:150] for x in s))
