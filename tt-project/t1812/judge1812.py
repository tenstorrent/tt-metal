"""Task 1812: one compact table from a job's results.jsonl (clips, decode arms, exports, errors)."""
import json
import statistics
import sys

rows = [json.loads(line) for line in open(sys.argv[1])]
arms, shas = {}, {}
for r in rows:
    step = r.get("step", "?")
    if "error" in r:
        print("ERROR", step, r["error"][:200])
    elif step.startswith("decode:"):
        shas.setdefault(step.split(":")[1], set()).add(r["sha"])
        if r.get("timed"):
            arms.setdefault(step, []).append(r)
    elif step.startswith("export:"):
        print(step, "file", r["file_sha"][:12], r["bytes"], "frames", r["frames_sha"][:12], "wall", r["wall"])
    elif "sections" in r:
        s = r["sections"]
        print(
            f"{step:20s} key={r.get('key'):5s} wall {r['wall']:7.3f} enc {s.get('encoder', 0):.3f} "
            f"kf {s.get('vae_encode', 0):.3f} den {s.get('denoising', 0):.3f} aud {s.get('audio', 0):.3f} "
            f"vae {s.get('vae', 0):.3f} sha {r['sha'][:12]} load1 {r.get('load1')}"
        )
    else:
        print(step, {k: v for k, v in r.items() if k not in ("step", "decode")})
for step, rs in arms.items():
    med = lambda k: statistics.median(x["decode"].get(k, 0) for x in rs)  # noqa: E731
    print(
        f"{step:18s} n={len(rs)} wall {statistics.median(x['wall'] for x in rs):.4f} device {med('device'):.4f} "
        f"readback {med('readback'):.4f} join {med('readback_join'):.4f} blend {med('blend'):.4f} "
        f"prep {med('host_prep'):.4f} upload {med('upload'):.4f}"
    )
for tag, s in shas.items():
    n = sum(1 for r in rows if r.get("step", "").startswith(f"decode:{tag}:") and "sha" in r)
    print(f"decode {tag}: {n} decodes, {len(s)} distinct sha: {sorted(x[:12] for x in s)}")
