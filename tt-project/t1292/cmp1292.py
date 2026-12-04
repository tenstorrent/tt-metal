"""cmp1292.py: task 1292 part A, the per-stage compare of ltx-rt set like main at its DEFAULT matmul pins (a, job A of
this task: job 562's request with MINIMAX_H3_AGMM_MODE unset) against tt-metal main's saved stages (b, blx04 job 563),
by RULE-SIZE.txt (ii) and RULE-BRACKET.txt (A). Beside it, numbers only: a against job 562 (the same request with
MINIMAX_H3_AGMM_MODE=balanced). CPU only; python -I through fasth3-cpu; .npy files are read with allow_pickle off.
  cmp1292.py <folder>      writes stages.json and stages.txt there and prints the text lines
Stage order: start noise; reference encode (the clean encode of the two pictures, and the conditioning rows as they sit
on the device before forward 1); forward 1 to 4 (the video latent on the device after each); the VAE decode (Y plane of
the lossless frames). Start noise parts on any byte. A latent stage is 'parted' when ||a - b|| / ||b|| > 1/128,
'bit-equal' on equal bytes, else 'differs within one rounding step'. The decode is judged only if forward 4 has not
parted: parted when the Y RMS is over 1 grey level. PCC, means and everything under 'beside' are numbers only.
No time figure is read or printed."""
import hashlib
import json
import math
import os
import sys

import numpy as np

A = "/home/smarton/fasth3/data/t1292/out/pin/pin-fp-d-s44"  # job A of task 1292
B = "/home/smarton/fasth3/data/t1288/out/main-fp-d/main-fp-d-s44"  # main, blx04 job 563 (read only)
BAL = "/home/smarton/fasth3/data/t1288/out/twin/twin-fp-d-s44"  # ltx-rt set like main with the balanced pins, blx04 job 562 (read only)
WAS = {1: (0.01083, 0.999941), 2: (0.03137, 0.999508), 3: (0.09686, 0.995312), 4: (0.45239, 0.897233)}  # job 562 against job 563
W, H, F = 1344, 768, 158
LIM = 1 / 128
FIVE, SIDE = [0, 40, 79, 120, 157], [0, 8, 24, 120]


def npy(path):
    return np.load(path, allow_pickle=False) if os.path.exists(path) else None


def st(base, key):
    return npy(f"{base}.st-{key}.npy")


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]


def num(a, b):  # a against b
    if a is None or b is None:
        return {"word": "not saved", "saved": [a is not None, b is not None]}
    if a.shape != b.shape:
        return {"word": "shapes differ", "shape": [list(a.shape), list(b.shape)]}
    x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    d = x - y
    nb, nd = float(np.linalg.norm(y)), float(np.linalg.norm(d))
    rel = nd / nb if nb else (0.0 if nd == 0 else float("inf"))
    sx, sy = float(x.std()), float(y.std())
    pcc = float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy)) if sx and sy else None
    eq = a.tobytes() == b.tobytes()
    out = {
        "shape": list(a.shape), "equal_bytes": eq, "rel_l2": rel, "pcc": pcc, "mean_a": float(x.mean()), "mean_b": float(y.mean()),
        "norm_a": float(np.linalg.norm(x)), "norm_b": nb, "max_abs_diff": float(np.abs(d).max()) if d.size else 0.0,
        "sha_a": sha(a), "sha_b": sha(b), "word": "bit-equal" if eq else ("parted" if rel > LIM else "differs within one rounding step"),
    }
    if a.ndim == 2 and nd:  # how much of the difference is one constant per channel (a level shift, not a pattern)
        dc = (a.astype(np.float64) - b.astype(np.float64)).mean(axis=0)
        out["per_channel_constant_share"] = float((dc**2).sum() * a.shape[0] / nd**2)
    return out


def by_frame(a, b, rows_per_frame=1008):  # relative L2 per latent frame
    if a is None or b is None or a.shape != b.shape or a.shape[0] % rows_per_frame:
        return None
    n = a.shape[0] // rows_per_frame
    x, y = a.astype(np.float64).reshape(n, -1), b.astype(np.float64).reshape(n, -1)
    r = np.linalg.norm(x - y, axis=1) / np.maximum(np.linalg.norm(y, axis=1), 1e-30)
    return {"latent_frames": n, "first": float(r[0]), "second": float(r[1]) if n > 1 else None, "middle": float(r[n // 2]),
            "last": float(r[-1]), "highest": [float(r.max()), int(r.argmax())], "lowest": [float(r.min()), int(r.argmin())]}


def fmt(r):
    if "rel_l2" not in r:
        return r["word"] + (f" {r.get('saved') or r.get('shape')}")
    pcc = "n/a" if r["pcc"] is None else f"{r['pcc']:.6f}"
    s = f"{r['word']}: relative L2 {r['rel_l2']:.5f}, PCC {pcc}, mean a {r['mean_a']:+.5f} / b {r['mean_b']:+.5f}, largest difference {r['max_abs_diff']:.4f}"
    if "per_channel_constant_share" in r:
        s += f", per-channel constant share of the difference {r['per_channel_constant_share']:.3f}"
    return s


def yplanes(path):
    n = W * H * 3 // 2
    if not os.path.exists(path) or os.path.getsize(path) != n * F:
        return None
    return np.memmap(path, np.uint8, "r").reshape(F, n)[:, : W * H]


def ycmp(pa, pb):  # Y planes of two lossless clips
    a, b = yplanes(pa), yplanes(pb)
    if a is None or b is None:
        return {"word": "not saved", "saved": [a is not None, b is not None]}
    se = sa = sb = saa = sbb = sab = 0.0
    la, lb, eq = [], [], True
    for i in range(F):
        x, y = a[i].astype(np.float64), b[i].astype(np.float64)
        d = x - y
        se += float((d * d).sum()); sa += float(x.sum()); sb += float(y.sum())
        saa += float((x * x).sum()); sbb += float((y * y).sum()); sab += float((x * y).sum())
        la.append(float(x.mean())); lb.append(float(y.mean())); eq = eq and not d.any()
    n = float(F * W * H)
    rms = math.sqrt(se / n)
    va, vb = saa / n - (sa / n) ** 2, sbb / n - (sb / n) ** 2
    pcc = (sab / n - sa * sb / n / n) / math.sqrt(va * vb) if va > 0 and vb > 0 else None
    return {
        "equal_bytes": eq, "y_rms": rms, "psnr_y": None if rms == 0 else 20 * math.log10(255 / rms), "pcc": pcc,
        "mean_a": sa / n, "mean_b": sb / n, "five_a": [round(la[i], 1) for i in FIVE], "five_b": [round(lb[i], 1) for i in FIVE],
        "side_a": [round(la[i], 1) for i in SIDE], "side_b": [round(lb[i], 1) for i in SIDE],
        "word": "bit-equal" if eq else ("parted" if rms > 1.0 else "differs within one grey level (RMS)"),
    }


def yfmt(r):
    if "y_rms" not in r:
        return r["word"] + f" {r.get('saved')}"
    psnr = "inf" if r["psnr_y"] is None else f"{r['psnr_y']:.1f} dB"
    pcc = "n/a" if r["pcc"] is None else f"{r['pcc']:.4f}"
    return (f"{r['word']}: Y RMS {r['y_rms']:.2f} grey levels, PSNR-Y {psnr}, PCC {pcc}, clip mean luma a {r['mean_a']:.1f} / b {r['mean_b']:.1f}; "
            f"lossless luma at frames 0/40/79/120/157 a {'/'.join(map(str, r['five_a']))}, b {'/'.join(map(str, r['five_b']))}; "
            f"at 0/8/24/120 a {'/'.join(map(str, r['side_a']))}, b {'/'.join(map(str, r['side_b']))}")


def main(out):
    res, T = {"limit": LIM, "a": A, "b": B}, []
    ra = json.load(open(A + ".json")) if os.path.exists(A + ".json") else {}
    rb = json.load(open(B + ".json")) if os.path.exists(B + ".json") else {}
    sa_, sb_ = ra.get("stages") or {}, rb.get("stages") or {}
    res["records"] = {
        "a": {k: ra.get(k) for k in ("job", "commit", "noise_sha256", "latent_sha256", "video_sigmas", "video_shift", "audio_shift", "forwards", "warnings")},
        "b": {k: rb.get(k) for k in ("job", "commit", "tree", "noise", "noise_same_as_ltx_rt", "latent_sha256", "video_sigmas", "frames_sha256")},
        "counts": [sa_.get("counts"), sb_.get("counts")], "errors": [sa_.get("errors"), sb_.get("errors")],
    }
    T.append(f"a = ltx-rt set like main at its default matmul pins, MINIMAX_H3_AGMM_MODE unset (blx04 job {ra.get('job')}, commit {str(ra.get('commit'))[:12]}); b = tt-metal main (blx04 job {rb.get('job')}, commit {str(rb.get('commit') or rb.get('tree'))[:12]}); limit 1/128 = {LIM:.4f}")
    T.append(f"saved counts a {sa_.get('counts')}, b {sb_.get('counts')}; save errors a {sa_.get('errors') or 'none'}, b {sb_.get('errors') or 'none'}")
    ca, cb = (sa_.get("counts") or {}).get("cond"), (sb_.get("counts") or {}).get("cond")
    first, unclear = None, None

    # 1. start noise
    res["noise"] = {k: num(st(A, f"noise-{k}"), st(B, f"noise-{k}")) for k in ("condition", "video", "audio")}
    for k, r in res["noise"].items():
        T.append(f"start noise, {k}: " + (("equal bytes" if r["equal_bytes"] else "BYTES DIFFER, " + fmt(r)) + f" (sha256 a {r['sha_a']}, b {r['sha_b']})" if "rel_l2" in r else fmt(r)))
    saved = [r for r in res["noise"].values() if "rel_l2" in r]
    if any(not r["equal_bytes"] for r in saved):
        first = "start noise"
    elif len(saved) < 3:
        unclear = "start noise (an array was not saved on both sides)"

    # 2. reference encode
    res["enc-video"] = num(st(A, "enc-video"), st(B, "enc-video"))
    res["dev0-cond-video"] = num(st(A, "dev0-cond-video"), st(B, "dev0-cond-video"))
    T.append("reference encode, the clean encode of the two pictures: " + fmt(res["enc-video"]))
    T.append("reference encode, the conditioning rows on the device before forward 1: " + fmt(res["dev0-cond-video"]))
    for k in ("enc-video", "dev0-cond-video"):
        w = res[k]["word"]
        if first is None and unclear is None:
            if w == "parted":
                first = "reference encode"
            elif w in ("not saved", "shapes differ"):
                unclear = f"reference encode ({k}: {w})"

    # beside: the rows as they enter the denoise, and each side's device copy against its own host rows
    ia, ib = st(A, "in-video"), st(B, "in-video")
    res["beside"] = {}
    bs = res["beside"]
    if ia is not None and ib is not None and ca and cb:
        bs["in-cond-video"] = num(ia[:ca], ib[:cb]); bs["in-video-noise"] = num(ia[ca:], ib[cb:])
        T.append("beside, the conditioning rows as they enter the denoise (host, after the noise-aug): " + fmt(bs["in-cond-video"]))
        T.append("beside, the video rows as they enter the denoise (host): " + fmt(bs["in-video-noise"]))
    bs["dev0-video"] = num(st(A, "dev0-video"), st(B, "dev0-video"))
    T.append("beside, the video rows on the device before forward 1: " + fmt(bs["dev0-video"]))
    for side, base, rows, c in (("a", A, ia, ca), ("b", B, ib, cb)):
        if rows is not None and c:
            bs[f"own-cond-{side}"] = num(st(base, "dev0-cond-video"), rows[:c]); bs[f"own-video-{side}"] = num(st(base, "dev0-video"), rows[c:])
            T.append(f"beside, side {side}: its device conditioning rows against its own host rows: {fmt(bs[f'own-cond-{side}'])}; its device video rows against its own host rows: {fmt(bs[f'own-video-{side}'])}")
    pr = st(A, "prompt")  # main's job 563 and job 562 saved no text embeddings: a's save has nothing to be set beside
    if pr is None:
        res["prompt"] = {"saved": False}
        T.append("the text embeddings of a: not saved (see the save errors above)")
    else:
        x = pr.astype(np.float64)
        res["prompt"] = {"saved": True, "shape": list(pr.shape), "dtype": str(pr.dtype), "sha256_16": sha(pr), "mean": float(x.mean()), "std": float(x.std()),
                         "finite": bool(np.isfinite(x).all()), "from_main": os.path.exists(B + ".st-prompt.npy"), "from_job_562": os.path.exists(BAL + ".st-prompt.npy")}
        T.append(f"the text embeddings of a: saved, shape {list(pr.shape)} {pr.dtype}, sha256 {sha(pr)}, mean {x.mean():+.5f}, std {x.std():.5f}, all finite {bool(np.isfinite(x).all())}; "
                 f"main's job 563 saved {'them too' if res['prompt']['from_main'] else 'none'} and job 562 {'did' if res['prompt']['from_job_562'] else 'none'}: "
                 + ("compared below" if res["prompt"]["from_main"] else "nothing to set them beside"))
    for k, label in (("prompt", "the text embeddings"), ("enc-audio", "the clean audio encode of the references"), ("in-audio", "the audio rows as they enter the denoise"),
                     ("dev0-cond-audio", "the audio conditioning rows on the device"), ("dev0-audio", "the audio rows on the device before forward 1")):
        bs[k] = num(st(A, k), st(B, k))
        T.append(f"beside, {label}: " + fmt(bs[k]))

    # 3. forwards
    res["forwards"], prev_a, prev_b = {}, st(A, "dev0-video"), st(B, "dev0-video")
    for k in range(1, 5):
        xa, xb = st(A, f"fwd{k}-video"), st(B, f"fwd{k}-video")
        r = num(xa, xb)
        r["by_latent_frame"] = by_frame(xa, xb)
        if all(v is not None for v in (xa, xb, prev_a, prev_b)) and xa.shape == prev_a.shape and xb.shape == prev_b.shape:
            da, db = xa - prev_a, xb - prev_b
            r["change"] = num(da, db)
            r["change"]["norm_ratio_a_over_b"] = r["change"]["norm_a"] / r["change"]["norm_b"] if r["change"].get("norm_b") else None
            r["change"]["by_latent_frame"] = by_frame(da, db)
        r["audio"] = num(st(A, f"fwd{k}-audio"), st(B, f"fwd{k}-audio"))
        res["forwards"][k] = r
        T.append(f"forward {k}, the video latent on the device after it: " + fmt(r) + f" (job 562 with the balanced pins read {WAS[k][0]:.5f} / {WAS[k][1]:.6f})")
        f = r.get("by_latent_frame")
        if f:
            T.append(f"  by latent frame (of {f['latent_frames']}): first {f['first']:.5f}, second {f['second']:.5f}, middle {f['middle']:.5f}, last {f['last']:.5f}, highest {f['highest'][0]:.5f} at {f['highest'][1]}, lowest {f['lowest'][0]:.5f} at {f['lowest'][1]}")
        c = r.get("change")
        if c and "rel_l2" in c:
            T.append(f"  beside, forward {k}'s own change (after minus before): relative L2 {c['rel_l2']:.4f}, PCC {c['pcc'] if c['pcc'] is None else round(c['pcc'], 5)}, mean a {c['mean_a']:+.6f} / b {c['mean_b']:+.6f}, size a over b {c['norm_ratio_a_over_b']:.4f}, per-channel constant share {c.get('per_channel_constant_share', 0):.3f}")
            f = c.get("by_latent_frame")
            if f:
                T.append(f"    by latent frame: first {f['first']:.4f}, second {f['second']:.4f}, middle {f['middle']:.4f}, last {f['last']:.4f}, highest {f['highest'][0]:.4f} at {f['highest'][1]}")
        T.append(f"  beside, the audio latent after forward {k}: " + fmt(r["audio"]))
        if first is None and unclear is None:
            if r["word"] == "parted":
                first = f"forward {k}"
            elif r["word"] in ("not saved", "shapes differ"):
                unclear = f"forward {k} ({r['word']})"
        prev_a, prev_b = xa, xb

    # 4. decode
    res["decode"] = ycmp(A + ".yuv", B + ".yuv")
    f4 = res["forwards"][4]["word"]
    res["decode_judged"] = f4 in ("bit-equal", "differs within one rounding step")
    dline = yfmt(res["decode"])
    if not res["decode_judged"] and dline.startswith("parted: "):  # the rule judges the decode only if forward 4 has not parted
        dline = "not judged by the rule (forward 4 has parted); numbers only: " + dline[len("parted: "):]
    T.append("VAE decode, Y plane of the lossless frames: " + dline)
    if first is None and unclear is None:
        if res["decode"]["word"] == "parted":
            first = "the VAE decode"
        elif res["decode"]["word"] == "not saved":
            unclear = "the VAE decode (frames not saved)"

    # beside, numbers only: a (default pins) against job 562 (balanced pins), stage by stage
    res["against_562"] = {}
    for k, label in [("dev0-video", "the video rows on the device before forward 1")] + [(f"fwd{n}-video", f"forward {n}") for n in range(1, 5)]:
        res["against_562"][k] = num(st(A, k), st(BAL, k))
        T.append(f"beside, a against job 562 (the balanced pins), {label}: " + fmt(res["against_562"][k]))
    res["against_562"]["frames"] = ycmp(A + ".yuv", BAL + ".yuv")
    T.append("beside, a against job 562, Y plane of the lossless frames: " + yfmt(res["against_562"]["frames"]))
    rn, f4n = npy(A + ".rows.npy"), st(A, "fwd4-video")
    if rn is not None and f4n is not None and rn.shape[0] >= f4n.shape[0]:
        res["fwd4_against_final"] = num(f4n, rn[rn.shape[0] - f4n.shape[0]:])
        T.append("beside, a's saved forward-4 latent against the video rows of its own final latent: " + fmt(res["fwd4_against_final"]))

    if first == "start noise":
        verdict = "the start noise parts: the two jobs are not twins; the compare ends here"
    elif first:
        verdict = f"first stage that parts by the rule: {first}"
    elif unclear:
        verdict = f"unclear by the rule: no stage before it parted, and {unclear}"
    else:
        verdict = "no stage parts by the rule"
    res["first_parted"], res["unclear"], res["verdict"] = first, unclear, verdict
    T.append("VERDICT (RULE-SIZE.txt ii): " + verdict)
    # RULE-BRACKET.txt (A): the stages before forward 1 first, then forward 1's relative L2 against 1/128
    f1 = res["forwards"][1]
    if first in ("start noise", "reference encode") or (unclear and not unclear.startswith("forward") and not unclear.startswith("the VAE")):
        a_word = f"not judged: a stage before forward 1 is not clean ({first or unclear})"
    elif "rel_l2" not in f1:
        a_word = f"not judged: forward 1 {f1['word']}"
    elif f1["rel_l2"] <= LIM:
        a_word = (f"PASS: forward 1 relative L2 {f1['rel_l2']:.5f} (PCC {f1['pcc']:.6f}) is at most {LIM:.4f}: ltx-rt at its default pins matches main at forward 1 "
                  f"by the rule, and the balanced pins are what parted the two (0.01083 / 0.999941 with them)")
    else:
        a_word = (f"MISS: forward 1 relative L2 {f1['rel_l2']:.5f} (PCC {f1['pcc']:.6f}) is above {LIM:.4f}: the balanced pins are dropped as the whole cause "
                  f"(0.01083 / 0.999941 with them)")
    res["rule_bracket_a"] = a_word
    d = res["decode"]
    if "mean_a" in d:
        a_word += f"; lossless clip mean luma {d['mean_a']:.1f} beside 79.7 (job 562) and 80.2 (main)"
    T.append("VERDICT-A (RULE-BRACKET.txt A): " + a_word)
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(f"{out}/stages.json.tmp", "w"), indent=1); os.replace(f"{out}/stages.json.tmp", f"{out}/stages.json")
    open(f"{out}/stages.txt.tmp", "w").write("\n".join(T) + "\n"); os.replace(f"{out}/stages.txt.tmp", f"{out}/stages.txt")
    print("\n".join(t[:600] for t in T))


if __name__ == "__main__":
    main(sys.argv[1])
