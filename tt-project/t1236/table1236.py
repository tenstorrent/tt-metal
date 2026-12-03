#!/usr/bin/env python3
"""table1236.py <label>: the rows of one model's one pass against two-pass pair (task #1236), from this task's own job
records (out/<label>/*.json), the measures post1236.sh wrote (rows/method-, first-, dark-, encode-, pair-<label>) and
the thresholds of RULE-2P.txt. Prints the cost rows (timed renders only), the measure rows and the numbers' verdict.
The look (conditions a and c of the rule) is not in here: it is read from the videos and crops and written by hand."""
import json
import os
import re
import statistics
import sys
from pathlib import Path

X = Path(os.environ.get("T1236_X", "/home/smarton/fasth3/private/two-pass-erosmax"))
O = Path(os.environ.get("T1236_OUT", "/home/smarton/fasth3/data/t1236/out"))


def recs(label):
    out = {}
    for p in sorted((O / label).glob(f"{label}-*.json")):
        r = json.loads(p.read_text())
        out[r["name"]] = r
    return out


def cost(r, enc):
    st = r["step_s"]
    sec = r.get("sections_s") or {}
    dp = r.get("decode_profile") or {}
    c = {"name": r["name"], "render_s": r["render_s"], "before": r["to_denoise_s"], "steps_sum": round(sum(st), 3),
         "encoder": sec.get("encoder"), "vae_encode": sec.get("vae_encode"), "denoising": sec.get("denoising"),
         "audio": sec.get("audio"), "vae": sec.get("vae"), "decode_device": dp.get("device"), "decode_blend": dp.get("blend"),
         "decode_total": dp.get("total"), "export": enc.get(r["name"]), "host": r.get("host"), "warnings": r.get("warnings"),
         "misses": r.get("program_cache_misses")}  # fmt: skip
    if r["arm"] == "2p":
        nl = r.get("lowres_forwards") or (len(st) - r.get("refine_forwards", 3))
        low, ref = st[:nl], st[nl:]
        c["p1_n"], c["p1_fw"] = len(low), round(statistics.median(low[1:]), 3)
        c["p1_setup"] = round(low[0] - c["p1_fw"], 3)
        c["p2_n"] = len(ref)
        c["p2_fw"] = round(statistics.mean(ref[1:]), 3) if len(ref) > 1 else None
        up = None
        for line in r.get("upscale_log") or []:
            m = re.search(r"learned latent upscale to [^:]*: ([0-9.]+) s", line)
            if m:
                up = float(m.group(1))
        c["upscaler"] = up
        c["p2_first_extra"] = round(ref[0] - (c["p2_fw"] or 0), 3) if ref else None  # the upscaler and pass 2's set-up
        c["p2_setup"] = round(c["p2_first_extra"] - (up or 0), 3) if ref else None
        c["lowres_latent"] = r.get("lowres_latent")
    else:
        c["p1_n"], c["p1_fw"] = len(st), round(statistics.median(st[1:]), 3)
        c["p1_setup"] = round(st[0] - c["p1_fw"], 3)
    tail = r["render_s"] - r["to_denoise_s"] - sum(st)
    c["after_steps"] = round(tail, 3)
    c["residue"] = round(tail - (sec.get("audio") or 0) - (sec.get("vae") or 0), 3)
    c["whole"] = round(r["render_s"] + (c["export"] or 0), 3)
    return c


def f(v, nd=2):
    return "-" if v is None else f"{v:.{nd}f}"


def main():
    label = sys.argv[1]
    rs = recs(label)
    enc = {}
    ep = X / "rows" / f"encode-{label}.txt"
    if ep.exists():
        for line in ep.read_text().split("\n"):
            p = line.split()
            if len(p) >= 2:
                enc[p[0]] = float(p[1])
    print(f"== {label}: records {len(rs)}: " + ", ".join(f"{n} ({'timed' if r.get('timed') else 'warm-up'}, {r['render_s']} s)" for n, r in rs.items()))
    errs = sorted(p.name for p in (O / label).glob("*.error"))
    if errs:
        print("refused or failed clips:", ", ".join(errs))
    for n, r in rs.items():
        print(f"  {n}: steps {r['step_s']} | before {r['to_denoise_s']} | sections {r.get('sections_s')} | host {r.get('host')} | "
              f"cache misses {r.get('program_cache_misses')} | noise {r.get('noise_sha256')} | latent {r.get('latent_sha256')} crc {r.get('crc32')}")  # fmt: skip
        if r.get("arm") == "2p":
            print(f"     two-pass log: {r.get('upscale_log')} | first pass {r.get('lowres_forwards')} forwards at latent {r.get('lowres_latent')} | "
                  f"refine sigmas {r.get('refine_video_sigmas')} | sampler {r.get('sampler_log')}")  # fmt: skip
        if r.get("warnings"):
            print(f"     warnings: {r['warnings']}")
    print()
    print("COST (timed render of each arm; seconds)")
    timed = [cost(r, enc) for r in rs.values() if r.get("timed")]
    for c in timed:
        if "p2_n" in c:
            parts = (f"before the first forward {f(c['before'])} (text encode {f(c['encoder'])}, start-picture encode {f(c['vae_encode'])}) + "
                     f"pass 1 at latent {c['lowres_latent']}: {c['p1_n']} x {f(c['p1_fw'], 3)} = {f(c['p1_n'] * c['p1_fw'])}, set-up {f(c['p1_setup'])} + "
                     f"upscaler {f(c['upscaler'], 3)} + pass 2 set-up {f(c['p2_setup'])} + pass 2: {c['p2_n']} x {f(c['p2_fw'], 3)} = {f(c['p2_n'] * (c['p2_fw'] or 0))}")  # fmt: skip
        else:
            parts = (f"before the first forward {f(c['before'])} (text encode {f(c['encoder'])}, start-picture encode {f(c['vae_encode'])}) + "
                     f"{c['p1_n']} x {f(c['p1_fw'], 3)} = {f(c['p1_n'] * c['p1_fw'])}, set-up {f(c['p1_setup'])}")  # fmt: skip
        print(f"  {c['name']}: {parts} + sound decode {f(c['audio'])} + video decode {f(c['vae'])} (device {f(c['decode_device'])}, joining {f(c['decode_blend'])}) "
              f"+ residue {f(c['residue'])} = pipeline call {f(c['render_s'])}; export encode on the host {f(c['export'])}; whole clip {f(c['whole'])} "
              f"| steps sum {f(c['steps_sum'])}, denoise section {f(c['denoising'])} | host {c['host']}")  # fmt: skip
    by = {c["name"]: c for c in timed}
    one, two = by.get(f"{label}-ex4s-10-f8-eu-s44"), by.get(f"{label}-ex4s-10-f8-2p-s44")
    if one and two:
        print(f"  two-pass less one pass: pipeline call {two['render_s'] - one['render_s']:+.2f} s ({two['render_s'] / one['render_s']:.2f} x); "
              f"whole clip with export {two['whole'] - one['whole']:+.2f} s; target 3.7 s for the 10 s clip: one pass {one['render_s'] - 3.7:+.2f} s over, "
              f"two-pass {two['render_s'] - 3.7:+.2f} s over (pipeline call)")  # fmt: skip
    print()
    mp = X / "rows" / f"method-{label}.json"
    if not mp.exists():
        print("no measures yet")
        return
    meth = {m["clip"].removesuffix(".mp4"): m for m in json.loads(mp.read_text())}
    print("MEASURES (on the exports; method.py)")
    for n, m in meth.items():
        lu, sh = m["luma"], m["sharp"]
        last = [k for k in lu if k not in ("0", "8", "24")][0]
        print(f"  {n}: static text {m['static_text']} leaves {m['static_leaves']} still {m['static_still']} (still share {m['still_share']}) | "
              f"sharp f0 {sh['0']} f8 {sh['8']} f24 {sh['24']} f{last} {sh[last]} | "
              "luma mean against the picture " + " ".join(f"f{k} {lu[k]['mean']:+.1f}" for k in lu) + " | fit " +
              " ".join(f"f{k} a {lu[k]['a']} b {lu[k]['b']:+.1f}" for k in lu) + f" | chroma {m['chroma']}")  # fmt: skip
    a, b = meth.get(f"{label}-ex4s-10-f8-eu-s44"), meth.get(f"{label}-ex4s-10-f8-2p-s44")
    aw, bw = meth.get(f"{label}-ex4s-10-f8-eu-s44-w"), meth.get(f"{label}-ex4s-10-f8-2p-s44-w")
    if not (a and b):
        print("the timed pair is not complete: no verdict")
        return
    print()
    print("VERDICT BY THE NUMBERS (RULE-2P.txt; the look decides conditions a and c)")
    floor_t = max(abs(a["static_text"] - aw["static_text"]) if aw else 0.0, abs(b["static_text"] - bw["static_text"]) if bw else 0.0)
    floor_l = max(abs(a["static_leaves"] - aw["static_leaves"]) if aw else 0.0, abs(b["static_leaves"] - bw["static_leaves"]) if bw else 0.0)
    same = {k: (rs[f"{label}-ex4s-10-f8-{k}-s44"].get("latent_sha256") == rs[f"{label}-ex4s-10-f8-{k}-s44-w"].get("latent_sha256"))
            for k in ("eu", "2p") if f"{label}-ex4s-10-f8-{k}-s44-w" in rs and f"{label}-ex4s-10-f8-{k}-s44" in rs}  # fmt: skip
    R = b["static_text"] / a["static_text"]
    word = "removed" if R <= 0.60 else "reduced" if R <= 0.85 else "no change" if R < 1.15 else "worse"
    if abs(b["static_text"] - a["static_text"]) <= floor_t:
        word = "no change (inside the spread of two renders of one arm)"
    print(f"  sign text: one pass {a['static_text']} two-pass {b['static_text']} R {R:.2f} -> {word}; "
          f"render-to-render spread {floor_t:.3f} (warm-up and timed renders the same latent: {same})")
    pp = X / "rows" / f"pair-{label}.json"
    if pp.exists():
        pw = json.loads(pp.read_text())["windows"]
        for wn in ("text", "leaves"):
            o = pw[wn]
            print(f"  {wn} window: Laplacian variance (frames 24 on) one pass {o['one_pass']['lap_mean_24_on']} two-pass {o['two_pass']['lap_mean_24_on']} "
                  f"ratio {o['lap_ratio']}" + (" -> softer lettering (under 0.80)" if wn == "text" and o["lap_ratio"] < 0.80 else "") +
                  f" | picture's window {o['picture_lap_full_range']} (full range) | drift f24 to last {o['one_pass']['drift_24_to_last']} / {o['two_pass']['drift_24_to_last']} "
                  f"| half-size static {o['one_pass']['static_half_size']} / {o['two_pass']['static_half_size']} | median {o['one_pass']['static_median']} / "
                  f"{o['two_pass']['static_median']} | largest steps {o['one_pass']['largest_steps']} / {o['two_pass']['largest_steps']}")  # fmt: skip
    Rl = b["static_leaves"] / a["static_leaves"]
    print(f"  leaves: one pass {a['static_leaves']} two-pass {b['static_leaves']} ratio {Rl:.2f} -> " +
          ("worse" if Rl > 1.15 and abs(b["static_leaves"] - a["static_leaves"]) > floor_l else "not worse") + f" (spread {floor_l:.3f})")
    print(f"  still pixels: one pass {a['static_still']} two-pass {b['static_still']} ratio {b['static_still'] / a['static_still']:.2f}")
    for k in ("0", "8", "24"):
        ra = b["sharp"][k] / a["sharp"][k]
        print(f"  sharpness f{k}: one pass {a['sharp'][k]} two-pass {b['sharp'][k]} ratio {ra:.2f} -> " + ("softer" if ra < 0.90 else "sharper" if ra > 1.10 else "same"))
    for k in a["luma"]:
        da, db = a["luma"][k]["mean"], b["luma"][k]["mean"]
        w = "further from the picture (darker)" if abs(db) - abs(da) > 2 else "nearer the picture" if abs(da) - abs(db) > 2 else "same"
        print(f"  luma f{k}: mean against the picture one pass {da:+.1f} two-pass {db:+.1f} -> {w}")


if __name__ == "__main__":
    main()
