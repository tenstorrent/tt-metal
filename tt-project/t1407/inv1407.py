"""Inventory of clip records on disk (task 1407): one line a clip."""
import glob, json, os, sys
for d in sys.argv[1:]:
    for j in sorted(glob.glob(os.path.join(d, "*.json"))):
        if j.endswith("cases.json"):
            continue
        try:
            r = json.load(open(j))
        except Exception as e:
            print(j, "unreadable", e); continue
        if not isinstance(r, dict) or "name" not in r:
            continue
        env = r.get("request_env") or {}
        keys = ",".join(f"{k.replace('MINIMAX_H3_','').replace('H3_','')}={v}" for k, v in env.items() if "REUSE" not in k)
        yuv = j[:-5] + ".yuv"
        print(r["name"], r.get("model"), r.get("kind"), "fw", r.get("ran_forwards"), r.get("sampler"),
              "frames", r.get("frames"), "size", r.get("size"), "yuv", os.path.exists(yuv), "noise", str(r.get("noise_sha256"))[:10], "|", keys)
