"""Task 2021: read a job's rows.jsonl.  python3 read2021.py <out/job folder> [parts]
Per cell and side: timed clips, mean wall and denoise seconds, load1, misses, stage steps; per seed whether frames and
sound are byte-equal across the sides. With `parts`: the means of task 1996's step marks (a stage's set-up and step
buckets, the hand-off, the refine pass's scale_noise) over the timed clips of each side."""
import json, sys
from collections import defaultdict
from statistics import mean

rows = [json.loads(l) for l in open(sys.argv[1].rstrip("/") + "/rows.jsonl")]
clips = [r for r in rows if r.get("row") == "clip" and r.get("kind") == "timed"]
by = defaultdict(list)
for r in clips:
    by[(r["cell"], r["side"])].append(r)
m = lambda xs: round(mean(xs), 3) if xs else None
for (cell, side), cs in by.items():
    print(cell, side, "n", len(cs), "wall", m([c["wall_s"] for c in cs]), [c["wall_s"] for c in cs],
          "denoise", m([c["sections_s"]["denoising"] for c in cs]), "decode", m([c["sections_s"]["vae"] for c in cs]),
          "encoder", m([c["sections_s"].get("encoder", 0) for c in cs]),
          "vae_encode", m([c["sections_s"].get("vae_encode", 0) for c in cs]),
          "audio", m([c["sections_s"].get("audio", 0) for c in cs]),
          "export", m([c["export_s"] for c in cs if c.get("export_s") is not None]),
          "load1", m([c["load1"] for c in cs]),
          "misses", sum(sum((c.get("misses") or {}).values()) for c in cs), "stages", cs[0]["stage_steps"],
          "tags", [(p["tag"], len(p.get("steps", []))) for p in cs[0].get("parts", [])])
for r in rows:
    if r.get("row") == "batch":  # 10 requests at once (orders 6996 / 7001)
        print("batch", r["cell"], r["side"], "requests", r["requests"], "to device end", r["dev_s"], "/n", r["dev_per_clip_s"],
              "to ready video", r["ready_s"], "/n", r["ready_per_clip_s"], "sum of clip walls", r["wall_sum_s"], "load1", r.get("load1"))
    elif r.get("row") in ("cut", "failed"):
        print(r["row"], {k: str(v)[-300:] for k, v in r.items() if k in ("why", "left_s", "need_s", "before", "error")})
for cell in sorted({c for c, _ in by}):
    sides = [s for c, s in by if c == cell]
    for seed in sorted({c["seed"] for s in sides for c in by[(cell, s)]}):
        sh = {s: [(c["sha"], c["audio_sha"]) for c in by[(cell, s)] if c["seed"] == seed] for s in sides}
        flat = {x for v in sh.values() for x in v}
        print(cell, "seed", seed, "byte-equal" if len(flat) == 1 else "DIFFER", {s: [a[0][:8] + "/" + a[1][:8] for a in v] for s, v in sh.items()})
if "parts" in sys.argv[2:]:
    for (cell, side), cs in by.items():
        acc = defaultdict(list)
        for c in cs:
            seen = defaultdict(int)
            for p in c["parts"]:
                tag = p["tag"]; seen[tag] += 1
                if seen[tag] > 1: tag += "#%d" % seen[tag]
                for k, v in (p.get("pre") or {k: v for k, v in p.items() if k not in ("tag", "steps")}).items():
                    acc[(tag, "pre", k)].append(v)
                for s in p.get("steps", []):
                    for k, v in s.items():
                        if k != "i": acc[(tag, "first" if s["i"] == 0 else "steady", k)].append(v)
                st = p.get("steps", [])
                if st:
                    acc[(tag, "sum", "all steps")].append(sum(v for s in st for k, v in s.items() if k != "i"))
            pcs = [(p["tag"], (p.get("pre") or p)) for p in c["parts"]]
            # gaps between the marks' perf_counter clocks
            for (ta, a), (tb, b) in zip(pcs, pcs[1:]):
                if "end_pc" in a and "enter_pc" in b: acc[("gap", ta + "->" + tb, "s")].append(b["enter_pc"] - a["end_pc"])
            acc[("clip", "", "upscale_s")].append(c.get("upscale_s") or 0)
        print("==", cell, side)
        for (tag, grp, k), v in acc.items():
            if k.endswith("_pc"): continue
            print("  %-12s %-7s %-16s %.4f  (n %d)" % (tag, grp, k, mean(v), len(v)))
