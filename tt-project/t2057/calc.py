# Read-only recompute of the means from the tasks' own rows (no measurement).
import json, sys, collections
D = "/home/smarton/fasth3/data"
def rows(p):
    return [json.loads(l) for l in open(p)]
def mean(x):
    return sum(x) / len(x)
def kit(path, base, arms):
    cl = [r for r in rows(path) if r.get("row") == "clip" and r.get("kind") == "timed"]
    by = collections.defaultdict(list)
    for r in cl:
        by[r["arm"]].append(r)
    out = {}
    for a, rs in by.items():
        s = lambda k: mean([r["sections_s"].get(k, 0) for r in rs])
        out[a] = dict(n=len(rs), wall=mean([r["wall_s"] for r in rs]), text=s("encoder"), pic=s("vae_encode"),
                      den=s("denoising"), aud=s("audio"), vae=s("vae"),
                      load=(min(r.get("before", {}).get("load1", 0) for r in rs), max(r.get("before", {}).get("load1", 0) for r in rs)),
                      minpic=min(r["sections_s"].get("vae_encode", 0) for r in rs),
                      mintext=min(r["sections_s"].get("encoder", 0) for r in rs))
    for a in [base] + arms:
        o = out[a]
        ssum = o["text"] + o["pic"] + o["den"] + o["aud"] + o["vae"]
        line = "%-9s n=%d wall=%.3f text=%.3f pic=%.3f den=%.3f aud=%.3f vae=%.3f sum=%.3f residue=%.3f minpic=%.3f mintext=%.3f load=%s" % (
            a, o["n"], o["wall"], o["text"], o["pic"], o["den"], o["aud"], o["vae"], ssum, o["wall"] - ssum, o["minpic"], o["mintext"], o["load"])
        if a != base:
            b = out[base]
            told = b["wall"] - o["wall"]
            ed = (b["text"] + b["pic"]) - (o["text"] + o["pic"])
            line += " | saving=%.3f encdiff=%.3f corrected=%.3f" % (told, ed, told - ed)
        print(line)
print("== 2040 j1"); kit(D + "/t2040/out/j1/rows.jsonl", "srv", ["small03", "ssmall"])
print("== 2040 j2"); kit(D + "/t2040/out/j2/rows.jsonl", "srv", ["scard"])
print("== 2040 j3"); kit(D + "/t2040/out/j3/rows.jsonl", "srv", ["w73a", "w63a", "w82a"])
print("== 2055 j1"); kit(D + "/t2055/out/j1/rows.jsonl", "srv", ["fast31a", "fast32a", "fast32r"])
def flat(path, seeds):
    rs = [r for r in rows(path) if r.get("kind") != "warm" and r.get("seed") in seeds]
    s = lambda k: mean([r["sections_s"].get(k, 0) for r in rs])
    return dict(n=len(rs), wall=mean([r["wall_s"] for r in rs]), text=s("encoder"), pic=s("vae_encode"), den=s("denoising"), aud=s("audio"), vae=s("vae"))
def pair(name, a, b):
    told = a["wall"] - b["wall"]
    ed = (a["text"] + a["pic"]) - (b["text"] + b["pic"])
    for tag, o in (("base", a), ("arm", b)):
        ssum = o["text"] + o["pic"] + o["den"] + o["aud"] + o["vae"]
        print("  %s %-4s n=%d wall=%.3f text=%.3f pic=%.3f den=%.3f aud=%.3f vae=%.3f sum=%.3f residue=%.3f" % (name, tag, o["n"], o["wall"], o["text"], o["pic"], o["den"], o["aud"], o["vae"], ssum, o["wall"] - ssum))
    print("  %s saving=%.3f encdiff=%.3f corrected=%.3f" % (name, told, ed, told - ed))
P = D + "/t2049/out-pair/%s/results.jsonl"; G = D + "/t2049/out-diag/%s/results.jsonl"
print("== 2049")
pair("learned s42-44", flat(P % "D", (42, 43, 44)), flat(P % "S", (42, 43, 44)))
pair("learned s52   ", flat(P % "D", (52,)), flat(P % "S", (52,)))
pair("bicubic s42   ", flat(G % "D", (42,)), flat(G % "SB", (42,)))
pair("bicubic s44 xj", flat(P % "D", (44,)), flat(G % "SB", (44,)))
pair("learned diag42", flat(G % "D", (42,)), flat(G % "S2", (42,)))
print("== 2052")
V = D + "/t2052/out-pair/voice-%s/results.jsonl"
pair("pins s42-44,52", flat(V % "served", (42, 43, 44, 52)), flat(V % "pins", (42, 43, 44, 52)))
