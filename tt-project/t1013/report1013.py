"""t1013: the per-cell report of the 20-seed check (user msg 1613: "how much softer? try 20 seeds before and after and
make sure the problem is real"): tables, counts, the three pairs to look at, and the sheet.

  tt-project/harness/bin/fasth3-cpu <python> -I tt-project/t1013/report1013.py [--out <sheet folder>] [--no-media]

Cells: text = task 932's 5 pairs (t932) + part t; image A (first+last frame, still prompts) = a932 + part a;
image B (start frame, camera prompts) = part b. Writes into the sheet folder: index.html, numbers.json, tables.txt,
and per group the side-by-side clips (full steps left, step cache right, the full-steps clip's audio) and same-frame
stills of the worst three, the median and the best pair by VBench imaging delta.
The verdict itself (VERDICT.txt) is written after the look at the worst three pairs, not here.
"""
import html
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean, median, stdev

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rows1013 as rw  # noqa: E402

CELLS = {
    "text": ("10 s text jobs, camera prompts", ["t932", "t"]),
    "imageA": ("10 s image jobs, first and last frame given, still prompts (task 932's test)", ["a932", "a"]),
    "imageB": ("10 s image jobs, start frame given, camera prompts", ["b"]),
}
HOLD, MISS = -0.005, -0.010  # the rule on the mean VBench imaging delta, fixed before scoring


def ff(*args):
    return subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-y", "-threads", "4", *args], capture_output=True, text=True)


def psnr(a, b):
    err = ff("-i", str(a), "-i", str(b), "-lavfi", "[0:v][1:v]psnr", "-f", "null", "-").stderr
    for part in err.split():
        if part.startswith("average:"):
            return part[8:]
    return None


def bg_rows(group):
    f = rw.GROUPS[group][0] / "bg.jsonl"
    if group == "a932":
        f = rw.R / "t932/out/bg/nt-10s-image.jsonl"
    res = {}
    if f.exists():
        for line in f.read_text().splitlines():
            r = json.loads(line)
            label = r.get("label", "")
            res[label] = r
    return res


def cell_rows(groups):
    out, seen = [], set()
    for g in groups:
        bg = bg_rows(g)
        for r in rw.rows(g):
            if g in ("a", "t") and (r["case"], r["seed"]) in seen:
                r["again"] = True  # a pair of task 932 rendered again: for the match check, not one of the 20
            seen.add((r["case"], r["seed"]))
            # task 932's image rows are labelled s<seed> alone and hold the common-mask ratio only
            r["bg"] = bg.get(r["base"]) or bg.get(f"s{r['seed']}" if g == "a932" else "")
            out.append(r)
    return out


def stats(rs, key):
    ds = [d for d in (rw.delta(r, key) for r in rs) if d]
    if len(ds) < 2:
        return None
    dv = [d[2] for d in ds]
    sd_off = stdev(d[0] for d in ds)
    return {"n": len(ds), "mean_off": mean(d[0] for d in ds), "mean_on": mean(d[1] for d in ds), "mean_delta": mean(dv),
            "se": stdev(dv) / len(dv) ** 0.5, "median_delta": median(dv), "worst": min(dv), "best": max(dv),
            "lower": sum(v < 0 for v in dv), "sd_off": sd_off, "beyond_sd": sum(v < -sd_off for v in dv),
            "mean_pct": mean(d[3] for d in ds), "median_pct": median(d[3] for d in ds), "worst_pct": min(d[3] for d in ds)}


def bg_cols(r):
    b = r.get("bg") or {}
    arm, dense = b.get("arm") or {}, b.get("dense") or {}
    own = (arm.get("own") or {})
    return {"cam_px": dense.get("cam_px"), "swim_off": dense.get("swim_mean"), "swim_on": own.get("swim_mean", arm.get("swim_mean")),
            "ratio_own": b.get("ratio_own"), "ratio_mean": b.get("ratio_mean"),
            "static_off": dense.get("static_frac"), "static_on": own.get("static_frac", arm.get("static_frac")),
            "stride": dense.get("stride"), "valid": b.get("valid")}


def media(r, name, out):
    off, on = r["off"]["mp4"], r["on"]["mp4"]
    n = (r["off"]["m"] or {}).get("frames") or 243
    f1, f2, f3 = n // 8, n // 2, n * 7 // 8
    ff("-i", off, "-i", on, "-filter_complex", "[0:v]scale=672:384[a];[1:v]scale=672:384[b];[a][b]hstack=inputs=2[o]",
       "-map", "[o]", "-map", "0:a?", "-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p",
       "-c:a", "copy", str(out / f"sbs_{name}.mp4"))
    sel = f"select='eq(n\\,{f1})+eq(n\\,{f2})+eq(n\\,{f3})'"
    ff("-i", off, "-i", on, "-filter_complex", f"[0:v][1:v]hstack=inputs=2,{sel},scale=1344:384,tile=1x3",
       "-vsync", "vfr", "-frames:v", "1", str(out / f"over_{name}.png"))
    ff("-i", off, "-i", on, "-filter_complex",
       f"[0:v]crop=448:448:448:160[a];[1:v]crop=448:448:448:160[b];[a][b]hstack=inputs=2,{sel},tile=1x3",
       "-vsync", "vfr", "-frames:v", "1", str(out / f"det_{name}.png"))
    return (f1, f2, f3)


def fmt(v, f=".4f"):
    return "" if v is None else format(v, f)


def table(rs):
    head = ["seed", "prompt", "imaging full", "imaging cache", "delta", "%", "sharp full", "sharp cache", "delta", "%",
            "subject d", "backgr. d", "swim ratio", "static full", "static cache", "LUFS full", "LUFS cache", "clipped",
            "s full", "s cache", "reused"]
    body = []
    for r in rs:
        im, sh = rw.delta(r, "imaging_quality"), rw.delta(r, "sharp_mean")
        su, bk = rw.delta(r, "subject_consistency"), rw.delta(r, "background_consistency")
        b = bg_cols(r)
        mo, mn = r["off"]["m"] or {}, r["on"]["m"] or {}
        go, gn = r["off"]["gen"] or {}, r["on"]["gen"] or {}
        clipped = max(mo.get("clipped") or 0, mn.get("clipped") or 0)
        body.append([f"{r['seed']}{' (again)' if r.get('again') else ''}{' *' if r['group'].endswith('932') else ''}", r["case"],
                     *(fmt(v) for v in im[:3]), fmt(im[3], "+.1f"),
                     *((fmt(sh[0], ".0f"), fmt(sh[1], ".0f"), fmt(sh[2], "+.0f"), fmt(sh[3], "+.1f")) if sh else ("",) * 4),
                     fmt(su and su[2], "+.4f"), fmt(bk and bk[2], "+.4f"),
                     "not valid" if b["valid"] is False else fmt(b["ratio_own"] or b["ratio_mean"], ".2f"),
                     fmt(b["static_off"], ".2f"), fmt(b["static_on"], ".2f"), fmt(mo.get("lufs"), ".1f"),
                     fmt(mn.get("lufs"), ".1f"), fmt(clipped, ".5f"), fmt(go.get("wall_s"), ".1f"),
                     fmt(gn.get("wall_s"), ".1f"), str(gn.get("reused", ""))])
    return head, body


def main():
    args = sys.argv[1:]
    out = Path(args[args.index("--out") + 1]) if "--out" in args else Path("/home/smarton/fasth3/private/stepcache-nt-20seeds")
    out.mkdir(parents=True, exist_ok=True)
    numbers, text, page = {}, [], []
    for cell, (what, groups) in CELLS.items():
        allrows = cell_rows(groups)
        rs = [r for r in allrows if not r.get("again")]
        if not rs:
            continue
        s_im, s_sh = stats(rs, "imaging_quality"), stats(rs, "sharp_mean")
        order = sorted(rs, key=lambda r: rw.delta(r, "imaging_quality")[2])
        picks = {"worst": order[0], "worst2": order[min(1, len(order) - 1)], "worst3": order[min(2, len(order) - 1)],
                 "median": order[len(order) // 2], "best": order[-1]}
        old = [r for r in rs if r["group"].endswith("932")]
        rank = {r["seed"]: order.index(r) + 1 for r in old}
        s_old, s_new = stats(old, "imaging_quality"), stats([r for r in rs if r not in old], "imaging_quality")
        again = []
        for r in allrows:
            if r.get("again"):
                first = next(o for o in old if (o["case"], o["seed"]) == (r["case"], r["seed"]))
                again.append({"pair": r["base"], "psnr_full_new_vs_932": psnr(r["off"]["mp4"], first["off"]["mp4"]),
                              "psnr_cache_new_vs_932": psnr(r["on"]["mp4"], first["on"]["mp4"]),
                              "imaging_932": rw.delta(first, "imaging_quality")[:3], "imaging_new": rw.delta(r, "imaging_quality")[:3]})
        m = s_im["mean_delta"] if s_im else None
        by_numbers = None if m is None else "holds" if m >= HOLD else "misses" if m <= MISS else "the look decides"
        numbers[cell] = {"what": what, "pairs": len(rs), "imaging": s_im, "sharpness": s_sh,
                         "subject_consistency": stats(rs, "subject_consistency"),
                         "background_consistency": stats(rs, "background_consistency"),
                         "by_numbers": by_numbers, "rank_of_932_seeds_from_worst": rank, "imaging_932_pairs": s_old,
                         "imaging_new_pairs": s_new, "again": again,
                         "picks": {k: v["base"] for k, v in picks.items()},
                         "wall_full_s": median([r["off"]["gen"]["wall_s"] for r in rs if r["off"]["gen"] and not r["off"]["gen"].get("first")] or [0]),
                         "wall_cache_s": median([r["on"]["gen"]["wall_s"] for r in rs if r["on"]["gen"] and not r["on"]["gen"].get("first")] or [0]),
                         "bg": [dict(pair=r["base"], **bg_cols(r)) for r in rs]}
        head, body = table(allrows)
        w = [max(len(str(x)) for x in col) for col in zip(head, *body)]
        text.append(f"== {cell}: {what} ({len(rs)} pairs; * = task 932's pair) ==")
        text += ["  ".join(str(x).ljust(n) for x, n in zip(row, w)) for row in [head, *body]]
        for name, s in (("imaging", s_im), ("sharpness", s_sh)):
            if s:
                text.append(f"{name}: mean {s['mean_off']:.4g} -> {s['mean_on']:.4g}, mean delta {s['mean_delta']:+.4g} "
                            f"+- {s['se']:.2g} (SE), {s['mean_pct']:+.1f}%; lower on {s['lower']} of {s['n']}; median "
                            f"{s['median_delta']:+.4g} ({s['median_pct']:+.1f}%), worst {s['worst']:+.4g} ({s['worst_pct']:+.1f}%); "
                            f"full-steps seed-to-seed SD {s['sd_off']:.4g}, pairs lower by more than that: {s['beyond_sd']}")
        text.append(f"by numbers: {by_numbers}; 932's seeds rank from the worst of {len(rs)}: {rank}; again: {json.dumps(again)}")
        text.append("")
        page.append(f"<h2>{html.escape(cell)}: {html.escape(what)}</h2><p>{'<br>'.join(html.escape(t) for t in text[-5:-1])}</p>")
        page.append("<table><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr>"
                    + "".join("<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in row) + "</tr>" for row in body) + "</table>")
        for k, r in picks.items():
            name = f"{cell}_{k}_{r['base']}"
            d = rw.delta(r, "imaging_quality")
            if "--no-media" not in args:
                frames = media(r, name, out)
                page.append(f"<h3>{k}: {r['base']} (imaging {d[0]:.4f} -> {d[1]:.4f}, {d[2]:+.4f})</h3>"
                            f"<p>left full steps, right step cache; stills at frames {frames}</p>"
                            f"<video controls loop muted width=1344 src='sbs_{name}.mp4'></video><br>"
                            f"<img src='over_{name}.png'><br><img src='det_{name}.png'>")
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1))
    (out / "tables.txt").write_text("\n".join(text) + "\n")
    verdict = (out / "VERDICT.txt").read_text() if (out / "VERDICT.txt").exists() else "(the verdict follows the look at the worst three pairs)"
    (out / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Step cache at 10 s, 10Eros-Max Non-Turbo: 20 seeds</title>"
        "<style>body{font:14px sans-serif;margin:20px}table{border-collapse:collapse}td,th{border:1px solid #999;padding:2px 6px;"
        "text-align:right}img{max-width:100%}</style><h1>Step cache at 10 s on 10Eros-Max Non-Turbo ('Full steps'): 20 seeds a cell</h1>"
        "<p>Full steps (MINIMAX_H3_STEP_CACHE=0) against the step cache (threshold 0.06276), same prompt and seed. Imaging = VBench "
        "imaging quality. Sharpness = variance of the Laplacian of the luma at 672x384, mean over the clip's frames. Swim ratio = "
        "background-stability measure of the cache clip in its own mask over the full-steps clip (1 = the same). * = task 932's pair.</p>"
        f"<pre>{html.escape(verdict)}</pre>"
        + ("<p><a href='look/index.html'>The blind look at the start-frame cell</a>: same-frame crops at native resolution, "
           "which side was which, and the call on each.</p>" if (out / "look" / "index.html").exists() else "")
        + "".join(page))
    print("\n".join(text))


if __name__ == "__main__":
    main()
