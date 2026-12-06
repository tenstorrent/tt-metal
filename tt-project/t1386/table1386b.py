"""table1386b.py   (task #1386)  ->  stdout, the table of the text-only on the full-file recipe (step 1b)

Tree's start-frame request (arm T, "tree") against the text-only prompt (arm X, "text"), served Mystic
(v1tm025, two passes 8 small + 3 full, LCM), hedgehog ex4, 10 s 1344x768, seeds 42/43/44, same noise: blx04 job 156 of
task 1380. Reads the files post1386.sh wrote under /home/smarton/fasth3/private/blur-textonly/mystic-fullfile and reads the
lines of RULE-MYSTIC-TEXTONLY.txt (B, F, K, Z by numbers; L is a look; M needs dynamic_degree and a look).
The parsers are task 1380's (tt-project/t1380/table1380.py)."""
import datetime
import hashlib
import json
import os
import re
import sys
import zoneinfo

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1380")
import table1380 as T  # noqa: E402

BT = "/home/smarton/fasth3/private/blur-textonly"
R, C = f"{BT}/mystic-fullfile", f"{BT}/t10"
OUT = "/home/smarton/fasth3/data/t1386/links1b"
STEM = "lxf-ex4s-10-f4-2p"
SEEDS = (42, 43, 44)
FR = (0, 8, 24, 120)
LINE_BG = {42: 0.59, 43: 0.57, 44: 0.78}
LINE_FUR = {8: 2.09, 24: 2.15, 120: 2.01}
SERVED_S, LINE_S = 13.96, 14.10


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def f(x, n=2):
    return "-" if x is None else f"{x:.{n}f}"


def noise_key(r):
    return json.dumps([r.get("noise_sha256"), r.get("lowres_noise_sha256"), [h.get("noise") for h in r.get("handoff") or []],
                       [x.get("generator") for x in r.get("lcm_steps") or []], [k.get("rows") for k in r.get("keyframe_encode") or []]], sort_keys=True)


def vb(p):
    if not os.path.exists(p):
        return None
    m = re.search(r'"dynamic_degree":\s*([\d.]+)', open(p).read())
    return float(m.group(1)) if m else None


def main():
    rows4 = {}
    if os.path.exists(f"{R}/rows.jsonl"):
        for line in open(f"{R}/rows.jsonl"):
            d = json.loads(line)
            rows4[d["name"]] = d
    head, mot, snd = T.jload(f"{R}/headdrop.json") or {}, T.jload(f"{R}/motion2.json") or {}, T.jload(f"{R}/sound.json") or {}
    chead = T.jload(f"{C}/headdrop.json") or {}
    G = {}
    for arm in ("tree", "text", "console"):
        for s in SEEDS:
            n, base = (f"ttc-s{s}", C) if arm == "console" else (f"{STEM}-{arm}-s{s}", R)
            x = "" if arm == "console" else "-raw"
            G[arm, s] = {"pf": T.perframe(base, "pf-fur", n + x), "chest": T.perframe(base, "pf-chest", n + x),
                         "first": T.first(base, n + x), "dark": T.dark(base, n + x), "bgj": T.jload(f"{base}/bgkept/{n}{x}.json"),
                         "rec": T.jload(f"{OUT}/{n}.json") if arm != "console" else None,
                         "head": (head if arm != "console" else chead).get(n), "mot": mot.get(n), "r4": rows4.get(n + "-raw"),
                         "dd": vb(f"{base}/vb/{n}.dd.log"), "snd": snd.get(n)}  # fmt: skip
            if arm != "console":
                for k in ("raw-sharp", "as8"):
                    G[arm, s]["pf-" + k] = T.perframe(R, "pf-fur", f"{n}-{k}")
                    G[arm, s]["chest-" + k] = T.perframe(R, "pf-chest", f"{n}-{k}")
    L = []
    P = L.append
    now = datetime.datetime.now(zoneinfo.ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M PST")
    P(f"TABLE of task 1386, text-only on the full-file recipe (step 1b), written {now}")
    P("recipe = Mystic 0.25 on the full ErosMax file (task 1372's v1nm025 loader folder) + the LightX2V adapter, start picture, two passes 4 small + 3 full, LCM in both, the switches of task 1372's arm lx4x2;")
    P("hedgehog ex4, 10 s (243 frames) 1344x768, seeds 42/43/44. tree = the tree's start-frame request (picture in the prompt and as VAE keyframe);")
    P("text = text-only prompt (picture as VAE keyframe only), everything else equal. Clips: blx04 job 175 of task 1386 (/home/smarton/fasth3/data/t1386/out/v1nm025lx), one model load; the tree arm's latents equal task 1372's clips by sha256.")
    P("raw export = x264 veryfast crf 17 mbtree=0 from lossless frames (measure1345.py export --arms raw). Tools: /home/smarton/chat-run bgkept.py, perframe.py, first.py, dark.py (python -I).")
    rule = f"{R}/RULE-MYSTIC-TEXTONLY.txt"
    if os.path.exists(rule):
        P(f"rule: {rule} sha256 {hashlib.sha256(open(rule, 'rb').read()).hexdigest()} (written before any clip was opened)")
    ok = all(G[a, s]["rec"] for a in ("tree", "text") for s in SEEDS)
    eq = {s: bool(G["tree", s]["rec"] and G["text", s]["rec"]) and noise_key(G["tree", s]["rec"]) == noise_key(G["text", s]["rec"]) for s in SEEDS}
    lat = {s: bool(G["tree", s]["rec"] and G["text", s]["rec"]) and G["tree", s]["rec"].get("latent_sha256") != G["text", s]["rec"].get("latent_sha256") for s in SEEDS}
    P("equal noise (every draw's sha256, low-res draws, hand-off noise, LCM generator states, keyframe rows): "
      + " ".join(f"s{s} {'yes' if eq[s] else 'NO'}" for s in SEEDS) + "; latents differ: " + " ".join(f"s{s} {'yes' if lat[s] else 'NO'}" for s in SEEDS))
    for s in SEEDS:
        r = G["tree", s]["rec"] or {}
        d = (r.get("noise_sha256") or [{}])[0]
        P(f"  s{s} first draw video noise sha256 {str(d.get('video'))[:16]} keyframe rows {str(((r.get('keyframe_encode') or [{}])[0]).get('rows'))[:16]} (both arms the same when 'yes')")
    for arm in ("tree", "text"):
        r = G[arm, 42]["rec"] or {}
        p = (r.get("prompt") or [{}])[0]
        w = {s: (G[arm, s]["rec"] or {}).get("warnings") for s in SEEDS}
        P(f"  {arm}: model {r.get('model')} sampler {r.get('sampler')}; prompt encode asked {p.get('asked')} ran {p.get('ran')}, pictures in prompt {p.get('pictures_in_prompt')}, rows {p.get('rows')}, "
          f"pictures sent {r.get('pictures')}; forwards {r.get('ran_forwards')} (low-res {r.get('lowres_forwards')}, refine {r.get('refine_forwards')}); warnings "
          + " ".join(f"s{s} {'none' if w[s] == [] else w[s]}" for s in SEEDS))
        P(f"    request_env {json.dumps(r.get('request_env'), sort_keys=True)}")

    def row(label, fn, n=2, arms=("tree", "text", "console")):
        cells = {}
        for arm in arms:
            v = []
            for s in SEEDS:
                try:
                    v.append(fn(G[arm, s]))
                except (TypeError, KeyError, AttributeError, IndexError):
                    v.append(None)
            m = mean(v) if all(x is not None for x in v) else None
            cells[arm] = (v, m)
            L.append(f"  {label:26s} {arm:8s} " + " ".join(f"{f(x, n):>7s}" for x in v) + f"  mean {f(m, n):>7s}")
        return cells

    P("")
    P(f"  {'row':26s} {'arm':8s} " + " ".join(f"{'s' + str(s):>7s}" for s in SEEDS) + "  (console = TT Console's start-picture clips, task 1380's files)")
    bgk = row("bg kept_min", lambda g: g["bgj"]["kept_min"], 3)
    for k in (25, 50, 75, 100):
        row(f"bg kept at {k}%", lambda g, k=k: g["bgj"][f"kept_{k}"], 3)
    det = {fr: row(f"head detail f{fr}", lambda g, fr=fr: g["pf"]["detail"].get(fr)) for fr in FR}
    che = {fr: row(f"chest detail f{fr}", lambda g, fr=fr: g["chest"]["detail"].get(fr)) for fr in (8, 24, 120)}
    flf = row("fur flicker", lambda g: g["pf"]["flicker"])
    flt = row("sign-text flicker", lambda g: g["first"]["text"])
    fll = row("leaves flicker", lambda g: g["first"]["leaves"])
    ds = row("frame 0 fit slope", lambda g: g["dark"][0][0], 3)
    do = row("frame 0 fit offset", lambda g: g["dark"][0][1], 1)
    for fr in (8, 24, 120):
        row(f"head luma f{fr}", lambda g, fr=fr: g["pf"]["luma"].get(fr), 1)
    row("head drop D px (export)", lambda g: float(g["head"]["D"]), 0)
    row("ducks (D >= 3 px)", lambda g: float(bool(g["head"]["ducks"])), 0)
    for k, lab in (("corr", "whole"), ("corr_head", "head")):
        for fr in ("120", "239"):
            row(f"corr {lab} f{fr}", lambda g, k=k, fr=fr: g["mot"][k][fr], 3, ("tree", "text"))
    row("frame-to-frame change", lambda g: g["mot"]["mean_abs_diff"], 2, ("tree", "text"))
    dd = row("dynamic_degree", lambda g: g["dd"], 2, ("tree", "text"))
    row("last frame psnr", lambda g: g["r4"]["last_psnr"], 2, ("tree", "text"))
    row("last frame luma", lambda g: g["r4"]["last_luma"], 1, ("tree", "text"))
    P("  (corr = correlation of a frame with the start picture; last frame rows are against the last picture, which this start-picture job does not send)")

    P("")
    P("EXPORT ROWS: head-window | chest detail at frames 8 / 24 / 120, three-seed mean, on the raw export | the sharpened export (unsharp=5:5:0.5:5:5:0) | the as-served export (measure1345.py as8)")
    for arm in ("tree", "text"):
        cells = []
        for key in ("pf", "chest"):
            for k in ("", "-raw-sharp", "-as8"):
                kk = key + k
                cells.append(" ".join(f(mean([(G[arm, s].get(kk) or {}).get("detail", {}).get(fr) for s in SEEDS]) if all(G[arm, s].get(kk) for s in SEEDS) else None) for fr in (8, 24, 120)))
        P(f"  {arm:5s} head {cells[0]} | {cells[1]} | {cells[2]}   chest {cells[3]} | {cells[4]} | {cells[5]}")
    P("  the sharpened and as-served exports stand beside the raw rows and enter no line of the rule")

    P("")
    P("SOUND (the job's own wave, 32 kHz stereo; both arms alike, its own quality): integrated LUFS / true peak dBFS / clipped samples / silent share of 50 ms windows / loudness range LU")
    for arm in ("tree", "text"):
        P(f"  {arm:5s} " + "  ".join(
            f"s{s} {f((G[arm, s]['snd'] or {}).get('integrated_lufs'), 1)} / {f((G[arm, s]['snd'] or {}).get('true_peak_dbfs'), 1)} / {(G[arm, s]['snd'] or {}).get('clipped_samples', '-')} / "
            f"{f((G[arm, s]['snd'] or {}).get('silent_share'), 3)} / {f((G[arm, s]['snd'] or {}).get('lra_lu'), 1)}" for s in SEEDS))

    P("")
    P("SECONDS a clip (the pipeline call on blx04; a recipe's first clip of an arm is not timed, so seeds 43 and 44 count)")
    sec = {}
    for arm in ("tree", "text"):
        recs = [G[arm, s]["rec"] for s in SEEDS if G[arm, s]["rec"]]
        t = [r["render_s"] for r in recs if r.get("timed")]
        sec[arm] = mean(t)
        P(f"  {arm:5s} " + " ".join(f"s{r['name'][-2:]} {r['render_s']:.2f}{'' if r.get('timed') else ' (not timed)'}" for r in recs) + f"  timed mean {f(sec[arm])}")
        for r in recs:
            if not r.get("timed"):
                continue
            st, se = r.get("step_s") or [], r.get("sections_s") or {}
            lo = r.get("lowres_forwards") or 0
            a, b = st[:lo], st[lo:]
            others = sum(v for k, v in se.items() if k != "denoising")
            P(f"    {r['name'][-8:]}: small forwards {len(a)} x {f(mean(a[1:]) if len(a) > 1 else None, 3)} steady (first {f(a[0] if a else None, 3)}), full forwards {len(b)} x {f(mean(b[1:]) if len(b) > 1 else None, 3)} steady "
              f"(first {f(b[0] if b else None, 3)}); steps sum {sum(st):.2f} of denoising {f(se.get('denoising'))} (rest {se.get('denoising', 0) - sum(st):.2f} = upscale and set-up between forwards); "
              f"stages " + " ".join(f"{k} {v:.2f}" for k, v in se.items()) + f"; stages sum {sum(se.values()):.2f} of whole clip {r['render_s']:.2f}, residue {r['render_s'] - sum(se.values()):.2f} (outside the named stages); "
              f"non-denoise stages {others:.2f}; host load1 {(r.get('host') or {}).get('load1')} MemAvailable {(r.get('host') or {}).get('MemAvailable')} G")
    P(f"  beside: served Mystic's {SERVED_S:.2f} s (task 1372's table) and the {LINE_S:.2f} s line of RULE-MYSTIC-ADD-1; no stream target applies to this web shape.")
    P("  The host was loaded while the job ran (load1 in each row): read the seconds as a pair from one job, not as a serving figure.")

    P("")
    P("BESIDE (figures copied from /home/smarton/fasth3/private/bg-kept/t1372/mystic/TABLE.txt, task 1372; seeds 42 / 43 / 44, its own tree-request clips of served Mystic, task 1361's renders):")
    P("  served Mystic there: kept_min 0.204 / 0.248 / 0.200 (mean 0.217); head detail f8/24/120 mean 1.06 / 1.46 / 2.06; chest 0.98 / 0.85 / 1.39; fur flicker mean 5.01; sign text 4.17 (first.py T1352 window); 13.96 s")
    P("  TT Console LightX2V (the order's row): head 2.39 / 2.45 / 2.31, chest 1.91 / 2.64 / 1.60, kept_min 0.64 / 0.62 / 0.84 at seeds 42 / 43 / 44")

    if os.path.exists(f"{R}/pairs.jsonl"):
        P("")
        P("FIRST PASS of the same-noise pairs (text against tree, pairs1361.py stats; a first pass only, the arms are meant to differ)")
        for line in open(f"{R}/pairs.jsonl"):
            d = json.loads(line)
            P(f"  {d.get('label')}: psnr {d.get('psnr')} pcc {d.get('pcc')} frames {d.get('frames')}")

    P("")
    P("READING by RULE-MYSTIC-TEXTONLY.txt (numbers only; line L and M(b) are looks, in LOOK-MYSTIC.txt)")
    res = {}
    if not ok or not all(eq.values()):
        P("  CANNOT BE DECIDED: " + ("a clip record is missing" if not ok else "a pair's noise hashes differ"))
    try:
        xv, xm = bgk["text"]
        tv, tm = bgk["tree"]
        hit = [x is not None and x >= LINE_BG[s] for x, s in zip(xv, SEEDS)]
        res["B"] = all(hit) and xm is not None and tm is not None and xm >= tm - 0.005
        P(f"  B background (numbers): text kept_min {' / '.join(f(x, 3) for x in xv)} against the line 0.59 / 0.57 / 0.78: at or above on {sum(hit)} of 3 seeds; "
          f"mean {f(xm, 3)} against tree's {f(tm, 3)} ({' / '.join(f(x, 3) for x in tv)}): {'not lower' if xm >= tm - 0.005 else 'LOWER'} -> {'holds, pending the strip look (no REPAINTED clip)' if res['B'] else 'MISSES'}")
    except (TypeError, KeyError):
        P("  B background: rows missing")
    try:
        parts, good = [], True
        for fr in (8, 24, 120):
            x, t = det[fr]["text"][1], det[fr]["tree"][1]
            rel = x / t - 1
            good = good and x >= 0.97 * t
            parts.append(f"f{fr} {f(x)} against {f(t)} ({rel:+.1%}{', WORSE' if x < 0.97 * t else ''})")
        res["F"] = good
        P(f"  F fur (head window, three-seed mean, raw): {'; '.join(parts)} -> {'holds' if good else 'MISSES'}")
        P("    beside: text against the 2.09 / 2.15 / 2.01 line (TT Console less 0.3): " + " ".join(
            f"f{fr} {f(det[fr]['text'][1])} {'reaches' if det[fr]['text'][1] >= LINE_FUR[fr] else 'under'}" for fr in (8, 24, 120))
          + "; gain over tree " + " ".join(f"f{fr} {det[fr]['text'][1] - det[fr]['tree'][1]:+.2f}" for fr in (8, 24, 120)) + " (the +0.3 gain enters no line)")
        P("    beside: chest fur text against tree " + " ".join(
            f"f{fr} {f(che[fr]['text'][1])} / {f(che[fr]['tree'][1])} ({che[fr]['text'][1] / che[fr]['tree'][1] - 1:+.1%}{', a fall of 3% or more' if che[fr]['text'][1] < 0.97 * che[fr]['tree'][1] else ''})" for fr in (8, 24, 120)))
    except (TypeError, KeyError, ZeroDivisionError):
        P("  F fur: rows missing")
    try:
        parts, good = [], True
        for lab, c in (("fur", flf), ("sign text", flt), ("leaves", fll)):
            x, t = c["text"][1], c["tree"][1]
            bad = x >= 1.03 * t
            good = good and not bad
            parts.append(f"{lab} {f(x)} against {f(t)} ({x / t - 1:+.1%}{', WORSE' if bad else ''})")
        res["K"] = good
        P(f"  K flicker (three-seed mean): {'; '.join(parts)} -> {'holds' if good else 'MISSES'}")
    except (TypeError, KeyError, ZeroDivisionError):
        P("  K flicker: rows missing")
    try:
        d0 = det[0]["text"][1] - det[0]["tree"][1]
        s0 = ds["text"][1] - ds["tree"][1]
        o0 = do["text"][1] - do["tree"][1]
        res["Z"] = abs(d0) <= 0.1 and abs(s0) <= 0.02 and abs(o0) <= 2
        P(f"  Z frame 0: head detail text {f(det[0]['text'][1])} tree {f(det[0]['tree'][1])} (difference {d0:+.2f}, limit 0.1); fit slope {f(ds['text'][1], 3)} against {f(ds['tree'][1], 3)} ({s0:+.3f}, limit 0.02), "
          f"offset {f(do['text'][1], 1)} against {f(do['tree'][1], 1)} ({o0:+.1f}, limit 2) -> {'holds' if res['Z'] else 'MISSES'}")
    except (TypeError, KeyError):
        P("  Z frame 0: rows missing")
    try:
        x, t = dd["text"][1], dd["tree"][1]
        if x is None or t is None:
            raise TypeError
        res["Ma"] = x >= t - 0.10
        P(f"  M(a) motion: dynamic_degree text {f(x)} ({' / '.join(f(v) for v in dd['text'][0])}) against tree {f(t)} ({' / '.join(f(v) for v in dd['tree'][0])}): {x - t:+.2f}, limit -0.10 -> {'holds' if res['Ma'] else 'MISSES'}")
    except (TypeError, KeyError):
        got = sum(G[a, s]["dd"] is not None for a in ("tree", "text") for s in SEEDS)
        P(f"  M(a) motion: dynamic_degree in for {got} of 6 clips -> M pending")
    P("  numbers so far: " + " ".join(f"{k} {'holds' if v else 'MISSES'}" for k, v in res.items()) + "; L and M(b) by the looks; no HOLDS while M is pending")
    print("\n".join(L))


main()
