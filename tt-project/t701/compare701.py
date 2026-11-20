# t701: compare the base and new arms request by request. Exit 0 only when both arms ran the same
# requests and every video and audio sha256 matches.
import json
import sys
from pathlib import Path

base, new = (Path(p) for p in sys.argv[1:3])


def gens(d):
    recs = [json.loads(p.read_text()) for p in d.glob("gen_*.json")]
    return {r["tag"]: r for r in sorted(recs, key=lambda r: r["unix_end"])}


def lines(d):
    return [l.split("denoise breakdown: ")[1].strip() for l in (d / "key.txt").read_text().splitlines() if "denoise breakdown: " in l]


b, n = gens(base), gens(new)
bl, nl = lines(base), lines(new)
same = list(b) == list(n) and bool(b)
print(f"base {base.name}: {list(b)}\nnew  {new.name}: {list(n)}")
print("tag shape seed | video audio | wall base/new | denoise base/new | step1 base/new | preamble base/new | new: rung, index rebuilt")
for i, tag in enumerate(n):
    y = n[tag]
    x = b.get(tag)
    if x is None:
        same = False
        continue
    v, a = x["video_sha256"] == y["video_sha256"], x["audio_sha256"] == y["audio_sha256"]
    same = same and v and a
    d = lambda r: r["sections"].get("denoising", float("nan"))
    print(
        f"{tag} {y['shape']} {y['seed']} | {'same' if v else 'DIFF'} {'same' if a else 'DIFF'} | "
        f"{x['wall_s']:.2f}/{y['wall_s']:.2f} | {d(x):.2f}/{d(y):.2f} | {x['steps'][0]:.3f}/{y['steps'][0]:.3f} | "
        f"{x['preamble_s']:.3f}/{y['preamble_s']:.3f} | {y['rung_rebuilt']} {y['index_rebuilt']}"
    )
    print(f"   sha video {y['video_sha256']} audio {y['audio_sha256']}")
    if i < len(bl) and i < len(nl):
        print(f"   base log: {bl[i]}\n   new  log: {nl[i]}")
    print("   base stamps: " + ", ".join(f"{k} {c}x {t:.4f}" for k, (c, t) in x["stamps"].items()))
    print("   new  stamps: " + ", ".join(f"{k} {c}x {t:.4f}" for k, (c, t) in y["stamps"].items()))
hits = [t for t in n if t in b and n[t]["rung_rebuilt"] == 0 and n[t]["index_rebuilt"] == 0]
if hits:
    m = lambda g, k: sum(g[t][k] for t in hits) / len(hits)
    print(
        f"requests that reused everything in the new arm ({', '.join(hits)}): mean clip {m(b, 'wall_s'):.2f}s base, "
        f"{m(n, 'wall_s'):.2f}s new; mean preamble {m(b, 'preamble_s'):.3f}s base, {m(n, 'preamble_s'):.3f}s new"
    )
print(f"bit-identical across arms for all {len(n)} requests: {'yes' if same else 'NO'}")
sys.exit(0 if same else 1)
