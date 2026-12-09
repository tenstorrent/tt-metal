#!/usr/bin/env python3
"""[t1622 copy of tt-project/t1429/steps1429.py: env CANVAS=WxH is the size of the lossless frames and of the pictures' cover crop; with nothing set it computes what the original does]
Task 1429, CPU only. RULE: /home/smarton/fasth3/private/fast-hyperflow/RULE.txt.

steps1429.py rows OUT.json S.yuv ARM.yuv START.png LAST.png|-
    RULE lines 4 and 5 and the first-pass numbers of one clip (lossless 1344x768 yuv420p frames) against arm S of
    the same job: the whole-frame step series at half size (mean abs luma change frame to frame), its max and min
    over its median, the steps of frames 0-1 and of the last two frames, the largest step in frames 112-128, luma
    PSNR of frame 0 against the start picture and of the last frame against the last picture, luma PSNR and PCC
    against S, and from <name>.aud.npy the cosine against S, RMS, clipped samples and the silent share.
steps1429.py table [LABEL...]
    one text table per job folder under /home/smarton/fasth3/data/t1429/out, every arm beside its S, with RULE's
    numeric lines marked hold or MISS (line 1, sharpness, is read on the crop sheets: no number yet).
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

W, H = [int(v) for v in os.environ.get("CANVAS", "1344x768").split("x")]  # t1622
D = Path("/home/smarton/fasth3/data/t1429")
R = D / "post"


def luma(path):
    v = np.memmap(path, np.uint8, "r")
    size = W * H * 3 // 2
    n = v.size // size
    assert n and v.size == n * size, f"{path}: {v.size} bytes is not whole {W}x{H} yuv420p frames"
    return [v[i * size : i * size + W * H].reshape(H, W) for i in range(n)]


def picture(path):
    from PIL import Image

    img = Image.open(path).convert("RGB")
    s = max(W / img.width, H / img.height)
    nw, nh = max(W, round(img.width * s)), max(H, round(img.height * s))
    img = img.resize((nw, nh), Image.LANCZOS).crop(((nw - W) // 2, (nh - H) // 2, (nw - W) // 2 + W, (nh - H) // 2 + H))
    rgb = np.asarray(img, np.float64)
    return 16.0 + 219.0 / 255.0 * (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])  # BT.601, tv range


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else round(10 * np.log10(255.0**2 / mse), 2)


def half(y):
    return y.reshape(H // 2, 2, W // 2, 2).mean((1, 3), dtype=np.float32)


def audio(path):
    a = np.load(path).astype(np.float64).reshape(-1) if Path(path).is_file() else None
    return a


def rows(out, s_yuv, a_yuv, start, last):
    ys, ya = luma(s_yuv), luma(a_yuv)
    hs = [half(y) for y in ya]
    st = np.array([float(np.abs(hs[i] - hs[i - 1]).mean()) for i in range(1, len(hs))])  # st[i - 1]: frame i - 1 to i
    med = float(np.median(st))
    row = {
        "frames": len(ya), "step_median": round(med, 4), "step_max": round(float(st.max()), 4), "step_max_at": int(st.argmax()) + 1,
        "step_min": round(float(st.min()), 4), "step_min_at": int(st.argmin()) + 1,
        "max_over_median": round(float(st.max()) / med, 3), "min_over_median": round(float(st.min()) / med, 3),
        "step_first": round(float(st[0]), 4), "step_last": round(float(st[-1]), 4),
        "step_112_128_max_over_median": round(float(st[111:128].max()) / med, 3) if len(st) >= 128 else None,
        "psnr_first_vs_start_picture": psnr(ya[0], picture(start)) if start != "-" else None,  # "-": a text-alone clip
        "psnr_last_vs_last_picture": psnr(ya[-1], picture(last)) if last != "-" else None,
    }
    def lap(y):  # whole-frame fine detail: variance of the 4-neighbour Laplacian of the luma
        f = y.astype(np.float32)
        return float((f[1:-1, 2:] + f[1:-1, :-2] + f[2:, 1:-1] + f[:-2, 1:-1] - 4 * f[1:-1, 1:-1]).var())
    at = [i for i in (8, 24, 60, 120, 180, 235) if i < min(len(ya), len(ys))]
    da, ds = [lap(ya[i]) for i in at], [lap(ys[i]) for i in at]
    row.update(wf_frames=at, wf_detail=[round(x, 2) for x in da], wf_detail_S=[round(x, 2) for x in ds],
               wf_detail_over_S=[round(x / max(y, 1e-9), 3) for x, y in zip(da, ds)])
    if len(ys) == len(ya):
        per = [psnr(a, s) for a, s in zip(ya, ys)]
        n = len(ya) * W * H
        sa = sum(float(a.sum(dtype=np.float64)) for a in ya) / n
        ss = sum(float(s.sum(dtype=np.float64)) for s in ys) / n
        cov = sum(float(((a.astype(np.float32) - sa) * (s.astype(np.float32) - ss)).sum(dtype=np.float64)) for a, s in zip(ya, ys))
        va = sum(float(((a.astype(np.float32) - sa) ** 2).sum(dtype=np.float64)) for a in ya)
        vs = sum(float(((s.astype(np.float32) - ss) ** 2).sum(dtype=np.float64)) for s in ys)
        row.update(psnr_vs_S_mean=round(float(np.mean(per)), 2), psnr_vs_S_min=round(float(np.min(per)), 2), pcc_vs_S=round(cov / (va * vs) ** 0.5, 4))
    wa, ws = audio(a_yuv[:-4] + ".aud.npy"), audio(s_yuv[:-4] + ".aud.npy")
    if wa is not None:
        row.update(audio_rms=round(float(np.sqrt(np.mean(wa**2))), 4), audio_clipped=int((np.abs(wa) >= 0.999).sum()),
                   audio_silent_share=round(float((np.abs(wa) < 1e-4).mean()), 4), audio_samples=int(wa.size))
        if ws is not None and ws.size == wa.size:
            row["audio_cos_vs_S"] = round(float(wa @ ws / (np.linalg.norm(wa) * np.linalg.norm(ws) + 1e-12)), 4)
    Path(out).write_text(json.dumps(row) + "\n")
    print(json.dumps(row))


def measures(name):
    """The post step's numbers of clip <name> (its -raw.mp4)."""
    row, n = {}, f"{name}-raw"
    m = R / "method" / f"{n}.json"
    if m.is_file():
        v = json.loads(m.read_text())[0]
        row.update(sign=v["static_text"], leaves=v["static_leaves"], d8=v["sharp"].get("8"), d24=v["sharp"].get("24"), d120=v["sharp"].get("120"))
    f = R / "pf-fur" / f"{n}.txt"
    if f.is_file():
        t = f.read_text()
        g = re.search(r"still\s+(\d+)%\s+flicker\s+([\d.]+)", t)
        if g:
            row["fur"] = float(g.group(2))
        fr, de = re.search(r"frame\s*:(.*)", t), re.search(r"detail\s*:(.*)", t)
        if fr and de:
            dv = dict(zip(fr.group(1).split(), map(float, de.group(1).split())))
            row.update({f"f{k}": dv[k] for k in ("8", "24", "120") if k in dv})
    f = R / "dark" / f"{n}.txt"
    if f.is_file():
        g = re.search(r"mean Y / U / V:(.*)", f.read_text())
        dk = dict(re.findall(r"f(\d+)\s+([\d.]+)/", g.group(1))) if g else {}
        if all(k in dk for k in ("0", "8", "24", "120")):
            row["dark"] = [float(dk[k]) for k in ("0", "8", "24", "120")]
    b = R / "bgkept" / f"{n}.json"
    if b.is_file():
        row["kept"] = json.loads(b.read_text())["kept_min"]
    c = R / "cadence" / f"{n}.txt"
    if c.is_file():
        g = re.search(r"pulse\s+([\d.]+)\s+held\s+(\d+)%", c.read_text())
        if g:
            row["cad"], row["held"] = float(g.group(1)), int(g.group(2))
    s = R / "steps" / f"{name}.json"
    if s.is_file():
        row.update(json.loads(s.read_text()))
    return row


def pulses():
    out, p = {}, R / "pulse.jsonl"
    for l in p.read_text().splitlines() if p.is_file() else []:
        v = json.loads(l)
        out[v["name"]] = v.get("still") or {}
    return out


def fmt(v, nd=2):
    return "-" if v is None else f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def lines_of(a, s):
    """RULE's numeric lines of arm row a against S row s: {line: (holds, why)}; None when a number is missing."""
    def have(*ks):
        return all(a.get(k) is not None and s.get(k) is not None for k in ks)
    out = {}
    if have("sign", "leaves", "fur"):
        bad = [k for k in ("sign", "leaves", "fur") if a[k] >= 1.03 * s[k]]
        out[2] = (not bad, " ".join(f"{k} {a[k]:.3f}/{s[k]:.3f}" for k in ("sign", "leaves", "fur")))
    if have("kept", "dark"):
        dl = max(abs(x - y) for x, y in zip(a["dark"], s["dark"]))
        out[3] = (a["kept"] >= s["kept"] - 0.03 and dl <= 2.0, f"kept {a['kept']:.3f}/{s['kept']:.3f} luma off {dl:.1f}")
    if have("max_over_median", "min_over_median", "cad", "held"):
        ok = (a["max_over_median"] <= 1.25 * s["max_over_median"] and a["min_over_median"] >= 0.75 * s["min_over_median"]
              and a["cad"] <= s["cad"] + 0.25 and a["held"] <= s["held"] + 3)
        out[4] = (ok, f"max/med {a['max_over_median']:.2f}/{s['max_over_median']:.2f} min/med {a['min_over_median']:.2f}/{s['min_over_median']:.2f} "
                      f"cadence {a['cad']:.2f}/{s['cad']:.2f} held {a['held']}/{s['held']}%")
    if have("psnr_first_vs_start_picture", "step_first", "step_last"):
        ok = (a["psnr_first_vs_start_picture"] >= s["psnr_first_vs_start_picture"] - 1.0 and a["step_first"] <= 1.25 * s["step_first"]
              and a["step_last"] <= 1.25 * s["step_last"])
        why = f"first {a['psnr_first_vs_start_picture']:.1f}/{s['psnr_first_vs_start_picture']:.1f} dB"
        if a.get("psnr_last_vs_last_picture") is not None and s.get("psnr_last_vs_last_picture") is not None:
            ok = ok and a["psnr_last_vs_last_picture"] >= s["psnr_last_vs_last_picture"] - 1.0
            why += f" last {a['psnr_last_vs_last_picture']:.1f}/{s['psnr_last_vs_last_picture']:.1f} dB"
        out[5] = (ok, why + f" steps {a['step_first']:.2f}/{s['step_first']:.2f} {a['step_last']:.2f}/{s['step_last']:.2f}")
    return out


def table(labels):
    pu = pulses()
    for d in sorted(p for p in (D / "out").iterdir() if p.is_dir() and (not labels or p.name in labels)):
        recs = {}
        for j in sorted(d.glob(f"{d.name}-*s-n*.json")):
            try:
                r = json.loads(j.read_text())
            except ValueError:
                continue
            if isinstance(r, dict) and r.get("arm"):
                recs[j.stem] = r
        if not recs:
            continue
        print(f"== {d.name}: tree {next(iter(recs.values())).get('commit', '?')[:12]}, 10 s 1344x768, scene {next(iter(recs.values())).get('case', '?')} ({next(iter(recs.values())).get('kind', '?')}); arm value / S value on each rule line")
        for name, r in recs.items():
            if r.get("repeat") or r.get("error"):
                if r.get("error"):
                    print(f"{r['arm']:4} {r['mode']} s{r['seed']} r{r.get('repeat') or 0}: NOT RENDERED: {str(r['error'])[:200]}")
                continue
            base = re.sub(r"-n(\d+)-[A-Z]\d*-", r"-n\1-S-", name)
            a, s = measures(name), measures(base)
            warm = [x for x in (recs.get(f"{name}-r{k}") for k in (1, 2, 3)) if x and not x.get("error")]
            t = warm[-1] if warm else r
            st = t.get("step_s") or []
            print(f"{r['arm']:4} {r['mode']} s{r['seed']} pattern {r.get('pattern_ran')} grid {[round(x, 3) for x in r.get('grid_ran') or []]} low {r.get('lowres_latent')}"
                  f" noise {str((r.get('noise_sha256') or [{}])[0].get('video', ''))[:16] if isinstance((r.get('noise_sha256') or [None])[0], dict) else str(r.get('noise_sha256'))[:40]}")
            print(f"     seconds: clip {fmt(t.get('render_s'))} ({'warm repeat' if warm else 'FIRST clip of this arm in the process: not a warm time'})"
                  f" to_denoise {fmt(t.get('to_denoise_s'))} steps {st} sections {t.get('sections_s')}")
            for k, (ok, why) in sorted(lines_of(a, s).items()):
                print(f"     line {k} {'hold' if ok else 'MISS'}: {why}")
            p, ps = pu.get(f"{name}"), pu.get(base)
            if p and ps:
                print(f"     pulse (17-frame, still pixels) amp {fmt(p.get('amp'), 3)} / S {fmt(ps.get('amp'), 3)}  R {fmt(p.get('R'))} / {fmt(ps.get('R'))}  F {fmt(p.get('F'), 3)} / {fmt(ps.get('F'), 3)}"
                      f"  {'RAISED: shimmer miss' if (p.get('amp') or 0) > (ps.get('amp') or 0) * 1.03 + 0.003 else 'not raised'}")
            print(f"     detail(method) f8/24/120 {fmt(a.get('d8'))}/{fmt(a.get('d24'))}/{fmt(a.get('d120'))}  fur detail 'rewards grain' {fmt(a.get('f8'))}/{fmt(a.get('f24'))}/{fmt(a.get('f120'))}"
                  f" (S {fmt(s.get('f8'))}/{fmt(s.get('f24'))}/{fmt(s.get('f120'))}; TT Console LightX2V 2.39/2.45/2.31)")
            print(f"     first pass vs S: PSNR mean {fmt(a.get('psnr_vs_S_mean'))} min {fmt(a.get('psnr_vs_S_min'))} dB, PCC {fmt(a.get('pcc_vs_S'), 4)}, audio cos {fmt(a.get('audio_cos_vs_S'), 4)}"
                  f" rms {fmt(a.get('audio_rms'), 4)} clipped {a.get('audio_clipped')} silent {fmt(a.get('audio_silent_share'), 4)}; blink 112-128 max/med {fmt(a.get('step_112_128_max_over_median'))}")
            print(f"     whole-frame detail arm/S at frames {a.get('wf_frames')}: {a.get('wf_detail_over_S')} (Laplacian variance of the luma; rewards grain)")
            print(f"     sharpness (line 1): crops {R}/crops/{d.name}-{r['mode']}-s{r['seed']}-*.jpg; thin-line number: no number yet")
            print(f"     clip {R}/clips/{name}-raw.mp4  diff {R}/clips/{name}-diff.mp4")


if __name__ == "__main__":
    if sys.argv[1] == "rows":
        rows(*sys.argv[2:7])
    else:
        table(sys.argv[2:])
