# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t933: one frame sheet per served clip of each plan, and for plan default10 the default (Sol) beside dense.

CPU only; reads /home/smarton/fasth3/data/t933/out/<plan>/ and writes /home/smarton/fasth3/private/sol-one-worker/.
- every plan: the per-request table (table933.py) and a sheet of 8 frames per clip;
- default10: each clip's raw track through sulphur's served export, measured as task 863 did
  (tt-project/t863/export863.py, -15 dB), the default against dense of the same job, kind and seed; per-frame PSNR
  against dense; the worst and the middle frame full size, dense over the default; task 821's grid check.

Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t933/sheet933.py <plan> [<plan> ...]
"""
from __future__ import annotations

import html
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "t863"), str(HERE.parent / "t821"), str(HERE)]
import export863  # noqa: E402
import table933  # noqa: E402
from sheet821 import grid, luma, rgb  # noqa: E402

DATA = Path("/home/smarton/fasth3/data/t933")
PUB = Path("/home/smarton/fasth3/private/sol-one-worker")
FF = ["ffmpeg", "-y", "-loglevel", "error", "-threads", "2"]
PAIRS = [("10t", "10 s text"), ("10i", "10 s image")]
SEEDS = (0, 1)


def recs(plan):
    lines = (DATA / "out" / plan / "results.jsonl").read_text().splitlines()
    return [table933.row(json.loads(line)) for line in lines if line.strip()]


def sheets(plan, rows):
    out = []
    (PUB / plan).mkdir(parents=True, exist_ok=True)
    for r in rows:
        clip = r.get("clip")
        if not clip or not Path(clip).exists():
            continue
        jpg = PUB / plan / (Path(clip).stem + ".jpg")
        every = max(1, -(-r["frames"] // 8))
        subprocess.run(FF + ["-i", clip, "-vf", f"select=not(mod(n\\,{every})),scale=448:-1,tile=4x2", "-frames:v", "1",
                             "-q:v", "3", str(jpg)], check=True)
        out.append((r, jpg.name))
    return out


def default10(rows):
    by = {r["tag"]: r for r in rows if r.get("clip")}
    export863.OUT, export863.SHEET = DATA / "audio", PUB / "default10"
    (export863.OUT / "export").mkdir(parents=True, exist_ok=True)
    (export863.SHEET / "mp4").mkdir(parents=True, exist_ok=True)
    mod, source = export863.served_module()
    out = dict(source=source, pairs=[])
    for key, name in PAIRS:
        for seed in SEEDS:
            a, b = by.get(f"dense.{key}.s{seed}"), by.get(f"def.{key}.s{seed}")
            if not (a and b):
                continue
            ex = {arm: export863.export(f"{arm}_{key}_s{seed}", r["clip"][:-4], mod) for arm, r in (("dense", a), ("def", b))}
            v = {arm: luma(r["clip"]) for arm, r in (("dense", a), ("def", b))}
            k = min(len(x) for x in v.values())
            mse = ((v["dense"][:k].astype(np.float32) - v["def"][:k]) ** 2).mean(axis=(1, 2))
            psnr = 10 * np.log10(255.0**2 / np.maximum(mse, 1e-9))
            look = {}
            for tag, idx in (("worst", int(psnr.argmin())), ("mid", k // 2)):
                both = np.concatenate([rgb(r["clip"], idx) for r in (a, b)], axis=0)  # dense over the default
                look[tag] = dict(frame=idx, jpg=f"default10/{key}_s{seed}_{tag}.jpg")
                Image.fromarray(both).save(PUB / look[tag]["jpg"], quality=92)
            out["pairs"].append(dict(
                key=key, name=name, seed=seed, dense_s=a["wall_s"], def_s=b["wall_s"],
                audio={arm: {q: ex[arm][q] for q in ("lufs", "lra", "crest_db", "peak", "clipped", "lift_db", "events")} for arm in ex},
                psnr_mean=float(psnr.mean()), psnr_min=float(psnr.min()), look=look,
                grid={arm: grid(v[arm][:k:6].astype(np.float32)) for arm in v},
                grid_diff=grid(v["def"][:k:6].astype(np.float32) - v["dense"][:k:6].astype(np.float32))))
    (DATA / "default10.json").write_text(json.dumps(out, indent=1))
    return out


def page(plans):
    e = html.escape
    tr = lambda cells, tag="td": "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"
    g = lambda x: " / ".join(f"{x[k]:.2f}" for k in ("x8", "x16", "x32", "y8", "y16", "y32"))
    body = []
    for plan in plans:
        rows = recs(plan)
        body.append(f"<h2>plan {e(plan)}, blx04 job {e(str(rows[0].get('job', '?')))}</h2><pre>{e(table933.table(rows))}</pre>")
        if plan == "default10":
            d = default10(rows)
            body.append(f"<h3>The default (Sol preset) beside dense, served export of {e(d['source']['head'])} (-15 dB)</h3><table>")
            body.append(tr(["clip", "render s dense / default", "served LUFS dense / default (default minus dense)",
                            "loudness range LU", "crest dB", "sound events", "PSNR against dense, mean / worst frame dB",
                            "grid dense", "grid default", "grid of the difference"], "th"))
            for p in d["pairs"]:
                a, b = p["audio"]["dense"], p["audio"]["def"]
                body.append(tr([f"{p['name']}, seed {p['seed']}", f"{p['dense_s']} / {p['def_s']}",
                                f"{a['lufs']:.1f} / {b['lufs']:.1f} ({b['lufs'] - a['lufs']:+.1f})", f"{a['lra']:.1f} / {b['lra']:.1f}",
                                f"{a['crest_db']:.1f} / {b['crest_db']:.1f}", f"{a['events']} / {b['events']}",
                                f"{p['psnr_mean']:.1f} / {p['psnr_min']:.1f} (frame {p['look']['worst']['frame']})",
                                g(p["grid"]["dense"]), g(p["grid"]["def"]), g(p["grid_diff"])]))
            body.append("</table><p>Grid: the mean luma step across every 8, 16 and 32 px boundary over the step elsewhere; 1.00 is no grid.</p>")
            for p in d["pairs"]:
                stem = f"{p['key']}_s{p['seed']}"
                body.append(f"<h3>{p['name']}, seed {p['seed']}: with the served audio</h3><div class=r>")
                body += [f"<figure><video controls preload=none src='default10/mp4/{arm}_{stem}.mp4'></video><figcaption>{what}</figcaption></figure>"
                         for arm, what in (("dense", "dense (H3_SOL_ATTN=0)"), ("def", "the default (Sol preset)"))]
                body.append("</div>")
                for tag in ("worst", "mid"):
                    k = p["look"][tag]
                    body.append(f"<p>frame {k['frame']} ({'the worst against dense' if tag == 'worst' else 'the middle one'}): dense over the "
                                f"default</p><a href='{k['jpg']}'><img loading=lazy class=h src='{k['jpg']}'></a>")
        body.append("<h3>One sheet per served clip (8 frames)</h3>")
        for r, jpg in sheets(plan, rows):
            body.append(f"<p>{e(r['tag'])}: {table933.SECONDS.get(r['frames'], r['frames'])} s {e(r['kind'])}, {r['forwards']} forwards, "
                        f"H3_SOL_ATTN {e(str(r['sol']))}, {r['wall_s']} s</p><a href='{plan}/{jpg}'><img loading=lazy src='{plan}/{jpg}'></a>")
    PUB.mkdir(parents=True, exist_ok=True)
    (PUB / "index.html").write_text(f"""<!doctype html><meta charset=utf-8><title>10Eros-Max Sol in one worker</title>
<style>body{{font:14px sans-serif;margin:20px;max-width:1800px}}table{{border-collapse:collapse}}td,th{{border:1px solid #bbb;padding:3px 8px;text-align:right}}
.r{{display:flex;gap:8px}}figure{{margin:0;flex:1}}video,img{{width:100%}}img.h{{width:50%}}pre{{overflow-x:auto;background:#f4f4f4;padding:8px}}</style>
<h1>10Eros-Max, Sol preset (tau 1.13, 3 dense steps, sinks): one worker process, 4 and 8 forwards, shapes switched in place</h1>
<p>Task 933, blx04, 1344x768, fox prompt. Each plan is one broker job and one model load. Warm gens run first, then the
served requests in the order of the table; "programs added" is what a request added to the device's program cache.</p>
{''.join(body)}""")
    print(PUB / "index.html")


if __name__ == "__main__":
    page(sys.argv[1:])
