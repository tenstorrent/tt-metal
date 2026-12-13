"""Task 1725: base against head for one run folder of the pair driver (out/<run id>/<arm>/results.jsonl).
Usage: rows1725.py <out/run folder> [<base arm> <head arm>]. Writes <folder>/rows1725-<head arm>.md and prints it.
Per clip: seconds, the encode stage and the encoder's forward, whether the encoded reference rows, the picture and
the sound are equal by sha256, the dB of the audio rows (peak of the base rows), the padded rung, and for each arm
the log lines that name memory trouble or a lost trace."""
import json
import math
import re
import os
import sys
from pathlib import Path

O = Path(sys.argv[1])
BASE, HEAD = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("base", "cut")
TROUBLE = re.compile(
    r"Out of Memory|OOM|bad_alloc|adaLN tile-row map not used|trace.*(released|recaptur|invalid)", re.I
)


def clips(arm):
    f = O / arm / "results.jsonl"
    recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    tree = next((r.get("tree") for r in recs if r.get("tree")), None)
    return tree, {r["name"]: r for r in recs if r.get("name") and "total_s" in r}


def rows_db(name):
    """dB of each encoded rows tensor (video rows, audio rows), head against base; None where a file is missing."""
    a, b = O / BASE / "rows" / f"{name}.pt", O / HEAD / "rows" / f"{name}.pt"
    if not (a.exists() and b.exists()):
        return None
    import torch

    out = []
    for x, y in zip(torch.load(a), torch.load(b)):
        if x is None or y is None or x.shape != y.shape:
            out.append(None)
            continue
        mse, peak = torch.mean((x - y) ** 2).item(), x.abs().max().item()
        out.append("equal" if mse == 0 else round(20 * math.log10(peak) - 10 * math.log10(mse), 1))
    return out


def t(r, key):
    v = (r.get("timers") or {}).get(key)
    return "-" if v is None else f"{v['s']:.3f}"


def same(a, b, key):
    x, y = a.get(key), b.get(key)
    return "-" if x is None or y is None else ("equal" if x == y else "differ")


(tb, cb), (th, ch) = clips(BASE), clips(HEAD)
BOX = os.environ.get("ROWS_BOX", "blx04 (its power limit is not read by the job)")
out = [
    f"## {O.name}: {BASE} (tree {str(tb)[:12]}) against {HEAD} (tree {str(th)[:12]}), box {BOX}"
]
out.append(
    "| clip | s base | s head | encode s base | encode s head | encoder forward s base | forward s head | "
    "ref rows sha (video, audio) | audio rows dB | picture sha | sound sha | rung base/head | load1 base/head |"
)
out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for name, a in cb.items():
    b = ch.get(name)
    if b is None:
        out.append(f"| {name} | {a['total_s']:.3f} | missing in {HEAD} |")
        continue
    ra, rb = a.get("reference_rows_sha256"), b.get("reference_rows_sha256")
    if isinstance(ra, list) and isinstance(rb, list):
        refs = ", ".join("-" if x is None else ("equal" if x == y else "differ") for x, y in zip(ra, rb))
    else:
        refs = f"not read ({ra!s:.30} / {rb!s:.30})"
    db = rows_db(name)
    out.append(
        f"| {name}{' (warm-up)' if a.get('warm_up') else ''} | {a['total_s']:.3f} | {b['total_s']:.3f} | "
        f"{t(a, 'encode_references')} | {t(b, 'encode_references')} | {t(a, 'ref_encode:audio')} | {t(b, 'ref_encode:audio')} | "
        f"{refs} | {'-' if db is None or db[-1] is None else db[-1]} | {same(a, b, 'frames_sha256')} | {same(a, b, 'audio_sha256')} | "
        f"{(a.get('seq_len') or {}).get('padded')}/{(b.get('seq_len') or {}).get('padded')} | "
        f"{a.get('load1_start', 0):.0f}/{b.get('load1_start', 0):.0f} |"
    )
for arm in (BASE, HEAD):
    log = O / arm / "run.log"
    hits = (
        [l.strip()[:200] for l in log.read_text(errors="replace").splitlines() if TROUBLE.search(l)]
        if log.exists()
        else None
    )
    out.append(
        f"- {arm}: run.log {'missing' if hits is None else f'{len(hits)} line(s) naming memory trouble or a lost trace'}"
        + ("" if not hits else ": " + " || ".join(hits[:3]))
    )
    if hits is not None:
        text = log.read_text(errors="replace").splitlines()
        oom = sum(bool(re.search(r"Out of Memory|\bOOM\b|bad_alloc", l)) for l in text)
        out.append(
            f"- {arm}: {oom} out-of-memory line(s) in run.log (line: 0, so the denoise kept its top rung): "
            f"{'MISS' if oom else 'PASS'}; the job's own count of 'fallback' lines is the VAE's "
            f"'conv3d blocking [fallback]' warnings, {sum('conv3d blocking [fallback]' in l for l in text)} here"
        )


def sec(r, key):
    v = (r.get("timers") or {}).get(key)
    return v.get("s") if isinstance(v, dict) else None


# the pass line of review 1724, per arm: the encode of a new soundtrack at most 0.3 s, or the clip within 0.5 s of its twin
for arm, c in ((BASE, cb), (HEAD, ch)):
    twin = next((r for r in c.values() if r.get("arm") == "anc" and not r.get("warm_up")), None)
    for name, r in c.items():
        if r.get("warm_up") or r.get("arm") == "anc" or name.endswith("-r2"):
            continue
        enc, over = sec(r, "ref_encode:audio"), (None if twin is None else r["total_s"] - twin["total_s"])
        ok = (enc is not None and enc <= 0.3) or (over is not None and over <= 0.5)
        out.append(
            f"- {arm} {name} (new soundtrack): ref_encode:audio {'-' if enc is None else f'{enc:.3f}'} s, clip minus twin "
            f"{'-' if over is None else f'{over:+.3f}'} s: {'PASS' if ok else 'MISS'} (line: encode <= 0.3 s or within 0.5 s of the twin)"
        )
both = [n for n in cb if n in ch]
eq = all(cb[n].get(k) == ch[n].get(k) for n in both for k in ("frames_sha256", "audio_sha256"))
out.append(f"- bytes {BASE} against {HEAD}, {len(both)} clips, picture and sound: {'ALL EQUAL' if both and eq else 'DIFFER or missing'}")
text = "\n".join(out) + "\n"
(O / f"rows1725-{HEAD}.md").write_text(text)
print(text)
