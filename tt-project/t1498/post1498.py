#!/usr/bin/env python3
"""post1498.py time | pic      (called by post1498.sh; python -I; reads files only, model-free)

Task 1498: base (flashun1, flashun2: MINIMAX_H3_TO_OUT_ROW_PARALLEL unset) against arm (flashrp1: key = 1).
Rules: /home/smarton/fasth3/private/flash/RULE-add-1498.txt and RULE-add-1498-2.txt.
  time  TIMING by RULE-add-1498-2.txt (seconds a forward = step end to step end, forwards 2-6; block medians; the two
        pairs' gains; place by place; stage split and reconcile; host load; the verdict word on the gain) and SAME
        (base byte-identical to REF's clip, repeats equal, noise equal). From results.jsonl, load.txt, uptime.txt and
        the audio npy files. Method as tt-project/t1491/post1491.py, t1488/post1488.py and harness/bin/fasth3_ab.py split.
  pic   FIRST PASS and PICTURE LINES 1-9 from the tool outputs post1498.sh wrote under POST_DIR/pic (as qual1491.sh),
        each line with the dense arm-to-arm spread of RULE-port-add-1488.txt beside it.
Env: OUT_ROOT, POST_DIR, BASE1, ARM, BASE2, REF. A part that cannot be read prints "owed: <part>: <why>".
"""
import hashlib
import json
import os
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

OUT = Path(os.environ.get("OUT_ROOT", "/home/smarton/fasth3/data/t1498/out"))
POST = Path(os.environ.get("POST_DIR", "/home/smarton/fasth3/data/t1498/post"))
B1, ARM, B2 = (os.environ.get(k, d) for k, d in (("BASE1", "flashun1"), ("ARM", "flashrp1"), ("BASE2", "flashun2")))
REF = Path(os.environ.get("REF", "/home/smarton/fasth3/data/t1488/out/flashon1"))
RECONCILE = Path(__file__).resolve().parents[1] / "harness/bin/fasth3-reconcile"
STAGES = ("encoder", "vae_encode", "audio", "vae")
N_FWD = 6
LINE = 0.1  # s a clip: the gain line


def load(d):
    """records of one block in file order; the last record of a clip wins; a half-written last line is skipped"""
    recs = {}
    f = d / "results.jsonl"
    for line in f.read_text().splitlines() if f.exists() else []:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        recs[r["clip"]] = r
    return list(recs.values())


def dur(m, k):
    return m[f"{k}:end"] - m[f"{k}:start"] if f"{k}:end" in m and f"{k}:start" in m else 0.0


def places(recs):
    """{place: record}: 0 = the warm clip, timed clips by their -r<k> suffix (no suffix: the next free place in file order)"""
    out, free = {}, 1
    for r in recs:
        if r.get("warm_up_clip"):
            out[0] = r
            continue
        m = re.search(r"-r(\d+)$", r["clip"])
        if m:
            out[int(m.group(1))] = r
        else:
            while free in out:
                free += 1
            out[free] = r
    return dict(sorted(out.items()))


def fwd(r):
    t = r.get("step_t") or []
    return [b - a for a, b in zip(t, t[1:])]


class Block:
    def __init__(self, d, role):
        self.dir, self.label, self.role = d, d.name, role
        self.recs = load(d)
        self.pl = {k: r for k, r in places(self.recs).items() if len(fwd(r)) >= 2}
        self.timed = {k: r for k, r in self.pl.items() if k > 0}
        pool = [x for r in self.timed.values() for x in fwd(r)]
        self.med = st.median(pool) if pool else None
        self.n = len(pool)

    def pmed(self, k):
        return st.median(fwd(self.pl[k])) if k in self.pl else None

    def pmed_of(self, ks):
        pool = [x for k in ks if k in self.timed for x in fwd(self.timed[k])]
        return st.median(pool) if pool else None

    def split(self):
        """mean stage seconds over the timed clips; sums exactly to the mean call (fasth3_ab.split's set-up: the first
        step's end minus one steady forward, here the block median, plus the picture encode)"""
        rows = []
        for r in self.timed.values():
            m, t = r["marks"], r["step_t"]
            gaps = r["call_s"] - sum(dur(m, k) for k in STAGES + ("denoising",))
            rows.append({"text encode": dur(m, "encoder"), "picture encode": dur(m, "vae_encode"),
                         "first-forward excess": t[0] - m["denoising:start"] - self.med, "forwards": N_FWD * self.med,
                         "audio": dur(m, "audio"), "VAE decode": dur(m, "vae"),
                         "forwards off the median": (t[-1] - t[0]) - (N_FWD - 1) * self.med,
                         "denoise tail": m["denoising:end"] - t[-1], "gaps": gaps,
                         "export": r.get("export_s") or 0.0, "clip": r["call_s"]})
        s = {k: st.mean(x[k] for x in rows) for k in rows[0]}
        s["set-up"] = s["picture encode"] + s["first-forward excess"]
        s["residue"] = s["forwards off the median"] + s["denoise tail"] + s["gaps"]
        return s


def verdict(g1, g2):
    """RULE-add-1498-2.txt, VERDICT ON THE GAIN"""
    if g2 is None:
        return "NOT RESOLVED AT THIS HOST LOAD (one pair is all there is)"
    sp = abs(g1 - g2)
    if g1 >= LINE and g2 >= LINE and sp < min(g1, g2):
        return "TAKEN (as far as the gain goes)"
    if g1 < LINE and g2 < LINE and sp < LINE - max(g1, g2):
        return "NOT TAKEN"
    return "NOT RESOLVED AT THIS HOST LOAD"


def sha_audio(d, clip):
    import numpy as np
    f = d / "frames" / f"{clip}.audio.npy"
    return hashlib.sha256(np.ascontiguousarray(np.load(f)).tobytes()).hexdigest() if f.exists() else None


def part_time():
    blocks = [Block(OUT / B1, "base1"), Block(OUT / ARM, "arm"), Block(OUT / B2, "base2")]
    b1, arm, b2 = blocks
    ref = Block(REF, "ref")
    P = print
    P(f"TIMING (RULE-add-1498-2.txt). Seconds a forward = step end to step end, forwards 2-{N_FWD}. Place 0 = warm clip, 1-3 = timed clips.")
    P(f"out {OUT}; base1 {B1}, arm {ARM}, base2 {B2}; reference {REF}")
    P(f"{'block':<10}{'role':<6}{'pl':>2}  {'job':<5}" + "".join(f"{'fwd' + str(i):>7}" for i in range(2, N_FWD + 1)) + f"{'median':>8}{'call_s':>8}{'load1':>7}  clip")
    for b in blocks + ([ref] if ref.dir.resolve() not in [x.dir.resolve() for x in blocks] else []):
        if not b.pl:
            P(f"{b.label:<10}{b.role:<6} no clip with step times" + ("" if b.dir.exists() else " (no such folder)"))
        for k, r in b.pl.items():
            P(f"{b.label:<10}{b.role:<6}{k:>2}  {str(r.get('job')):<5}" + "".join(f"{x:7.3f}" for x in fwd(r)) + f"{b.pmed(k):8.3f}{r['call_s']:8.2f}"
              f"{r['host']['load1']:7.1f}  {r['clip']}")
        jobs, warm = {str(r.get("job")) for r in b.recs}, sum(1 for r in b.recs if r.get("warm_up_clip"))
        if len(jobs) > 1 or (b.timed and 0 not in b.pl):
            P(f"  note {b.label}: records of jobs {sorted(jobs)}, {warm} warm clip(s): a place may not be the clip's place in its process")
    if ref in blocks or ref.dir.resolve() in [x.dir.resolve() for x in blocks]:
        P(f"(the reference {REF.name} is one of the blocks above)")
    if not b1.timed or not arm.timed:
        P(f"owed: timing gain: no timed clip in {' and '.join(b.label for b in (b1, arm) if not b.timed)}")
        return
    P("block medians over forwards 2-6 of the timed clips: " + "; ".join(f"{b.label} {b.med:.3f} s ({len(b.timed)} clips, {b.n} forwards)" for b in blocks if b.timed))
    g1 = (b1.med - arm.med) * N_FWD
    g2 = (b2.med - arm.med) * N_FWD if b2.timed else None
    P(f"GAIN pair 1 = ({b1.label} - {arm.label}) x {N_FWD} = {g1:+.3f} s a clip")
    if g2 is None:
        P(f"GAIN pair 2: owed: {b2.label} has no timed clip" + ("" if b2.dir.exists() else " (the block did not run)"))
    else:
        P(f"GAIN pair 2 = ({b2.label} - {arm.label}) x {N_FWD} = {g2:+.3f} s a clip" + ("" if len(b2.timed) == 3 else f"   [{b2.label} PARTIAL: {len(b2.timed)} of 3 timed clips]"))
        P(f"spread between the pairs |g1 - g2| = {abs(g1 - g2):.3f} s a clip (= the two base blocks apart: {abs(b1.med - b2.med):.4f} s a forward)")
    row = []
    for k in sorted(set(b1.pl) | set(arm.pl) | set(b2.pl)):
        c = [f"{(b.pmed(k) - arm.pmed(k)) * N_FWD:+.3f}" if k in b.pl and k in arm.pl else "n/a" for b in (b1, b2)]
        row.append(f"place {k}: {c[0]} / {c[1]}")
    P(f"place by place, (base - arm) x {N_FWD}, pair 1 / pair 2, s a clip: " + "; ".join(row))
    for b in blocks:
        if b.timed:
            c = [r["call_s"] for r in b.timed.values()]
            P(f"whole clip call_s {b.label}: " + " ".join(f"{x:.2f}" for x in c) + f"  mean {st.mean(c):.3f}" + (f"  warm {b.pl[0]['call_s']:.2f}" if 0 in b.pl else ""))
    c1, ca = (st.mean(r["call_s"] for r in b.timed.values()) for b in (b1, arm))
    P(f"whole clip, not deciding: base1 - arm = {c1 - ca:+.3f} s" + (f", base2 - arm = {st.mean(r['call_s'] for r in b2.timed.values()) - ca:+.3f} s" if b2.timed else "")
      + "; beside the author's table 15.22 s dense and beside 8.0 s")
    P("STAGE SPLIT, mean of the timed clips, s (set-up = picture encode + first forward over the block median; forwards = block median x 6;")
    P("  residue = forwards off the median + denoise tail after the last step + gaps between stages; export is outside the call):")
    P(f"  {'block':<10}{'text enc':>9}{'set-up':>8}{'forwards':>9}{'audio':>7}{'decode':>8}{'residue':>9}{'= call':>8}   {'(pic enc':>9}{'fwd1 exc':>9}{'off med':>8}{'tail':>6}{'gaps)':>7}{'export':>8}")
    sp = {}
    for b in blocks:
        if not b.timed:
            continue
        s = sp[b.label] = b.split()
        tot = s["text encode"] + s["set-up"] + s["forwards"] + s["audio"] + s["VAE decode"] + s["residue"]
        P(f"  {b.label:<10}{s['text encode']:9.3f}{s['set-up']:8.3f}{s['forwards']:9.3f}{s['audio']:7.3f}{s['VAE decode']:8.3f}{s['residue']:9.3f}{tot:8.3f}   "
          f"{s['picture encode']:9.3f}{s['first-forward excess']:9.3f}{s['forwards off the median']:8.3f}{s['denoise tail']:6.3f}{s['gaps']:7.3f}{s['export']:8.3f}")
        P(f"  reconcile {b.label}: {b.med:.3f} x {N_FWD} = {s['forwards']:.3f} + stages {tot - s['forwards'] - s['residue']:.3f} = {tot - s['residue']:.3f}; whole clip {s['clip']:.3f}; "
          f"residue {s['clip'] - (tot - s['residue']):+.3f} s (off median {s['forwards off the median']:+.3f}, tail {s['denoise tail']:+.3f}, gaps {s['gaps']:+.3f})")
    keys = ("text encode", "set-up", "forwards", "audio", "VAE decode", "residue", "clip")
    for b in (b1, b2):
        if b.label not in sp or b is arm:
            continue
        q = {"base": {k: sp[b.label][k] for k in keys}, "arm": {k: sp[arm.label][k] for k in keys}, "changed": ["forwards"], "tol": 0.1, "effects": ["set-up"]}
        try:
            r = subprocess.run([sys.executable, "-I", str(RECONCILE)], input=json.dumps(q), capture_output=True, text=True, timeout=30)
            msg = r.stdout.strip() or ("the forwards' change explains the whole-clip change within 0.1 s" if r.returncode == 0 else f"rc {r.returncode}: {r.stderr.strip()[:120]}")
        except Exception as e:  # noqa: BLE001
            msg = f"owed: {type(e).__name__}: {e}"[:160]
        P(f"  fasth3-reconcile {b.label} -> {arm.label} (changed: forwards; forwards {sp[arm.label]['forwards'] - sp[b.label]['forwards']:+.3f}, clip {sp[arm.label]['clip'] - sp[b.label]['clip']:+.3f}): {msg}")
    up = OUT / "uptime.txt"
    P("HOST LOAD. uptime.txt (job, start|end, epoch, 1/5/15 min): " + ("; ".join(up.read_text().splitlines()) if up.exists() else f"owed: no {up}"))
    for b in blocks:
        f = b.dir / "load.txt"
        if f.exists():
            P(f"  {b.label} load.txt: " + "; ".join(f.read_text().splitlines()) + "; load1 at its clips' ends: " + " ".join(f"{r['host']['load1']:.1f}" for r in b.pl.values()))
    v = verdict(g1, g2)
    P(f"VERDICT ON THE GAIN: {v}.  g1 {g1:+.3f}" + (f", g2 {g2:+.3f}, spread {abs(g1 - g2):.3f}" if g2 is not None else ", no pair 2") + f"; line {LINE} s a clip. A picture line that misses makes the arm NOT TAKEN whatever the gain.")
    if g2 is not None and len(b2.timed) < 3:
        ks = sorted(b2.timed)
        g1s, g2s = ((b.pmed_of(ks) - arm.pmed_of(ks)) * N_FWD for b in (b1, b2))
        P(f"  {b2.label} is partial: on places {ks} alone in all three blocks g1 {g1s:+.3f}, g2 {g2s:+.3f}, spread {abs(g1s - g2s):.3f} -> {verdict(g1s, g2s)}")
    if g2 is None:
        P(f"  beside it, a base of another job ({ref.label}: task 1488, job {'/'.join(sorted({str(r.get('job')) for r in ref.recs})) or '?'}, same tree but for the port, key unset), place by place:")
        if not ref.pl:
            P(f"  owed: rows of another job: no step times under {REF}")
        for k in sorted(ref.pl):
            a = arm.pmed(k)
            P(f"    place {k}: {ref.label} {ref.pmed(k):.3f}  {arm.label} " + (f"{a:.3f}  ({ref.label} - {arm.label}) x {N_FWD} = {(ref.pmed(k) - a) * N_FWD:+.3f} s a clip" if a is not None else "n/a")
              + (f"  {b1.label} {b1.pmed(k):.3f}" if k in b1.pl else ""))
        if ref.timed:
            P(f"    block median {ref.label} {ref.med:.3f}: ({ref.label} - {arm.label}) x {N_FWD} = {(ref.med - arm.med) * N_FWD:+.3f} s a clip (rows of another job: not a pair of this job)")
    (POST / "TIME-1498.json").write_text(json.dumps({
        "blocks": {b.label: {"role": b.role, "median": b.med, "forwards": {str(k): fwd(r) for k, r in b.pl.items()},
                             "call_s": {str(k): r["call_s"] for k, r in b.pl.items()}, "split": sp.get(b.label)} for b in blocks + [ref]},
        "g1": g1, "g2": g2, "verdict": v}, indent=1) + "\n")


def part_same():
    P = print
    P()
    P("SAME (sha256: frames = the record's frames_sha256 of the yuv bytes; audio = the samples of frames/<clip>.audio.npy)")
    rl = REF.name
    refs = {r["clip"]: r for r in load(REF)}

    def token(label, clip):
        return re.sub(r"-r\d+$", "", clip[len(label) + 1:])

    blocks = [(B1, "base"), (ARM, "arm"), (B2, "base")]
    noise, base_ok, base_n, arm_eq = {}, 0, 0, None   # noise: request token -> the noise sha256 values seen
    for label, role in blocks:
        d = OUT / label
        pl = places(load(d))
        timed = [r for k, r in pl.items() if k > 0]
        if not timed:
            P(f"{label} ({role}): owed: no timed clip" + ("" if d.exists() else " (no such folder)"))
            continue
        try:
            au = [sha_audio(d, r["clip"]) for r in timed]
        except Exception as e:  # noqa: BLE001
            P(f"{label} ({role}): owed: audio bytes: {type(e).__name__}: {e}"[:200])
            au = [None] * len(timed)
        fr = [r.get("frames_sha256") for r in timed]
        for r in pl.values():
            noise.setdefault(token(label, r["clip"]).lstrip("w"), set()).add(json.dumps(r.get("noise_sha256"), sort_keys=True))
        rep = all(x == fr[0] for x in fr) and all(x == au[0] and x for x in au)
        cells = []   # each timed clip against the reference's clip of the same request and seed
        for r, f, a in zip(timed, fr, au):
            tk = token(label, r["clip"])
            ref = refs.get(f"{rl}-{tk}")
            if ref is None:
                cells.append(f"no {rl}-{tk}")
                continue
            ra = sha_audio(REF, ref["clip"])
            cells.append(f"frames {'same' if f == ref.get('frames_sha256') else 'DIFF'} audio {'missing' if a is None or ra is None else 'same' if a == ra else 'DIFF'}")
            noise.setdefault(tk, set()).add(json.dumps(ref.get("noise_sha256"), sort_keys=True))
        n = sum(c == "frames same audio same" for c in cells)
        vs = f"= {rl}'s clip of the same request and seed in {n} of {len(cells)} timed clips (" + "; ".join(cells) + ")"
        if role == "base":
            base_ok += n
            base_n += len(cells)
        warm = pl.get(0)
        P(f"{label} ({role}): {len(timed)} timed clips, frames {fr[0][:12] if fr[0] else None} audio {au[0][:12] if au[0] else None}; repeats equal to clip 1: {'yes' if rep else 'NO'}"
          + (f"; warm clip frames {'same as clip 1' if warm.get('frames_sha256') == fr[0] else 'DIFF from clip 1'}" if warm else "") + f"; {vs}")
        if role == "arm":
            arm_eq = rep
    bad = sorted(k for k, v in noise.items() if len(v) > 1)
    P(f"noise sha256 (video and audio) over every clip of the blocks (warm too) and the reference clip, per request and seed ({', '.join(sorted(noise))}): "
      + ("equal" if not bad else f"DIFFERS in {', '.join(bad)}"))
    if base_n:
        P(f"SAME VERDICT: base byte-identical to the reference in {base_ok} of {base_n} timed base clips: {'HOLDS' if base_ok == base_n else 'MISS (the arm is then NOT TAKEN by RULE-add-1498.txt)'}; "
          f"arm repeats equal to each other: {'n/a' if arm_eq is None else 'yes' if arm_eq else 'NO'}")
    else:
        P("owed: same verdict: no base clip compared")


# ---- picture lines (the reader of qual1491.sh's table, for one pair and one seed)
SPREAD = "RULE-port-add-1488.txt"
ROWS = [  # name, key, digits, kind, x, threshold, dense arm-to-arm spread
    ("1 FLICKER static_text (method)", "text", 3, "ratio", 1.03, "arm <= 1.03 x base", 0.001),
    ("1 FLICKER static_leaves (method)", "leaves", 3, "ratio", 1.03, "arm <= 1.03 x base", 0.004),
    ("2 PULSE still amp (pulse1432)", "pulse", 4, "le", None, "arm not higher than base", 0.0003),
    ("3 HELD FRAMES % (cadence)", "held", 1, "le", None, "arm not higher than base", 2.6),
    ("4 FUR DETAIL frame 8 (perframe)", "fur8", 2, "gt", 0.10, "not lower than base by 0.10 or more", 0.09),
    ("4 FUR DETAIL frame 24 (perframe)", "fur24", 2, "gt", 0.10, "not lower than base by 0.10 or more", 0.01),
    ("4 FUR DETAIL frame 120 (perframe)", "fur120", 2, "gt", 0.10, "not lower than base by 0.10 or more", 0.08),
    ("5 THIN LINES eyes (crisp c, all)", "crisp_eyes", 3, "gt", 0.10, "not lower than base by 0.10 or more", 0.011),
    ("6 LUMA mean Y frame 0 (dark)", "Y0", 1, "abs", 1.0, "within 1.0 grey level of base", 0.1),
    ("6 LUMA mean Y frame 8 (dark)", "Y8", 1, "abs", 1.0, "within 1.0 grey level of base", 0.1),
    ("6 LUMA mean Y frame 24 (dark)", "Y24", 1, "abs", 1.0, "within 1.0 grey level of base", 0.1),
    ("6 LUMA mean Y frame 120 (dark)", "Y120", 1, "abs", 1.0, "within 1.0 grey level of base", 0.1),
    ("7 LAST FRAME vs last picture dB", "psnr_last_vs_last_picture", 2, "ge", 1.0, "not over 1.0 dB under base", 0.0),
    ("7 frame 0 vs start picture dB", "psnr_first_vs_start_picture", 2, "ge", 1.0, "not over 1.0 dB under base", 0.0),
    ("8 beside: max step / median (steps)", "max_over_median", 3, None, None, "posted: line 8 is the tracking shot", 0.119),
    ("BACKGROUND kept_min (bgkept)", "kept_min", 3, "ge", 0.02, "not lower than base by more than 0.02", 0.010),
]
BESIDE = [("5 beside: quill (crisp c, all)", "crisp_quill", 3), ("5 beside: head (crisp c, all)", "crisp_head", 3)]


def ok(kind, x, p, d):  # as qual1491.sh
    if kind == "ratio":
        return p <= x * d + 1e-9
    if kind == "le":
        return p <= d + 1e-9
    df = round(p - d, 6)
    return df > -x if kind == "gt" else df >= -x if kind == "ge" else abs(df) <= x


def beyond(kind, x, p, d):
    """how far past the line a miss is, in the measure's units"""
    return p - x * d if kind == "ratio" else p - d if kind == "le" else abs(p - d) - x if kind == "abs" else (d - x) - p


def part_pic():
    R, K = POST / "pic", os.environ.get("K1498", "ex4s-n243-f6-e-s44")
    P = print

    def jload(p):
        try:
            v = json.load(open(p))
            return v[0] if isinstance(v, list) and v else v
        except Exception:  # noqa: BLE001
            return None

    def jlines(p):
        try:
            return [json.loads(x) for x in open(p) if x.strip().startswith("{")]
        except Exception:  # noqa: BLE001
            return []

    def text(p):
        try:
            return open(p).read()
        except Exception:  # noqa: BLE001
            return ""

    def clip(label, who):
        """the measures of one clip from the tools' own outputs (as qual1491.sh reads them)"""
        n, r = f"{label}-{K}", {}
        m = jload(f"{R}/method/{n}-raw.json") or {}
        r["text"], r["leaves"] = m.get("static_text"), m.get("static_leaves")
        pu = jlines(f"{R}/pulse/{n}.jsonl")
        if pu:
            r["pulse"] = (pu[-1].get("still") or {}).get("amp")
        try:
            L = text(f"{R}/pf-fur/{n}-raw.txt").splitlines()
            fr = [x for x in L if x.strip().startswith("frame")][0].split(":", 1)[1].split()
            de = [x for x in L if x.strip().startswith("detail")][0].split(":", 1)[1].split()
            for f, v in zip(fr, de):
                r["fur" + f] = float(v)
        except Exception:  # noqa: BLE001
            pass
        h = re.search(r"held (\d+)%", text(f"{R}/cadence/{n}-raw.txt"))
        if h:
            r["held"] = float(h.group(1))
        b = jlines(f"{R}/bgkept/{n}-raw.json")
        if b:
            r["kept_min"] = b[-1].get("kept_min")
        for line in text(f"{R}/dark/{n}-raw.txt").splitlines():
            if "mean Y" in line:
                for f, y in re.findall(r"f(\d+) ([\d.]+)/", line):
                    r["Y" + f] = float(y)
        s = jload(f"{R}/steps/{n}.json") or {}
        for key in ("max_over_median", "psnr_first_vs_start_picture", "psnr_last_vs_last_picture"):
            r[key] = s.get(key)
        for row in jlines(f"{R}/crisp/{K}.jsonl"):
            if row.get("label") == who:
                for w in ("eyes", "quill", "head"):
                    v = [x for x in row["win"][w]["c"][1:] if x == x]
                    r["crisp_" + w] = sum(v) / len(v) if v else None
        return r

    P()
    P(f"FIRST PASS, arm {ARM}-{K} against base {B1}-{K}, lossless frames (.yuv); posted, decides nothing alone")
    fp = jload(f"{R}/first/{K}.json")
    if not fp:
        P("owed: first pass: no first-pass record (a clip is missing or the tool failed: POST_DIR/pic/log)")
    else:
        if fp.get("psnr_mean") is None:
            P(f"  owed: luma PSNR: {fp.get('psnr_why')}")
        else:
            same = fp["psnr_min"] >= 99.0
            P(f"  luma PSNR mean {'infinite (frames identical)' if same else '%.2f dB' % fp['psnr_mean']}, min frame {'infinite' if same else '%.2f dB at frame %d' % (fp['psnr_min'], fp['psnr_min_at'])}"
              f" over {fp['frames']} frames; RULE-port 5.5 (mean 30 dB or more): {'met' if fp['psnr_mean'] >= 30 else 'MISSED (reported, never dropped)'}")
        P("  latent PCC (.rows.npy): " + (f"{fp['pcc_latent']:.5f}" if fp.get("pcc_latent") is not None else f"owed: {fp.get('pcc_latent_why')}")
          + "; audio cosine (.audio.npy): " + (f"{fp['audio_cos']:.5f}" if fp.get("audio_cos") is not None else f"owed: {fp.get('audio_cos_why')}")
          + f"; start noise sha256: {'equal' if fp.get('noise_equal') else 'DIFFERS: the pair is no row'}")
    P()
    P(f"PICTURE LINES 1-9 (RULE.txt as RULE-add-1498.txt applies them), arm {ARM} against base {B1}, seed 44 only (one job, so one seed).")
    P(f"A line HOLDS as written; a MISS is a MISS also inside the dense arm-to-arm spread of {SPREAD} (then marked 'inside the dense spread').")
    if not fp or not fp.get("noise_equal"):
        P("owed: picture lines: " + ("the pair was not measured" if not fp else "start noise differs: the pair is not a row"))
        return
    a, d = clip(ARM, "P"), clip(B1, "D")
    P(f"{'line (tool)':<38}{'arm':>10}{'base':>10}{'arm-base':>10}  {'threshold':<38}{'spread':>7}  HOLD/MISS")
    miss = owed = 0
    for name, key, nd, kind, x, thr, spr in ROWS:
        p, q = a.get(key), d.get(key)
        if p is None or q is None:
            owed += 1
            P(f"{name:<38}{'n/a':>10}{'n/a':>10}{'':>10}  {thr:<38}{spr:>7}  owed: no tool output for {'arm' if p is None else 'base'} (POST_DIR/pic/log)")
            continue
        if kind is None:
            v = "-"
        elif ok(kind, x, p, q):
            v = "HOLD"
        else:
            miss += 1
            by = beyond(kind, x, p, q)
            v = f"MISS by {by:.{nd + 1}f}" + (" (inside the dense spread)" if by <= spr + 1e-9 else " (beyond the dense spread)")
        P(f"{name:<38}{p:>10.{nd}f}{q:>10.{nd}f}{p - q:>+10.{nd}f}  {thr:<38}{spr:>7}  {v}")
        if key == "kept_min":
            P(f"{'':<38}  beside the 0.01 of {SPREAD}'s background row: arm - base = {p - q:+.3f} ({'within' if p - q >= -0.01 - 1e-9 else 'OVER'} 0.01)")
        if key == "crisp_eyes":
            for bn, bk, bd in BESIDE:
                if a.get(bk) is not None and d.get(bk) is not None:
                    P(f"{bn:<38}{a[bk]:>10.{bd}f}{d[bk]:>10.{bd}f}{a[bk] - d[bk]:>+10.{bd}f}  posted")
    P("8 PAN (tracking shot): n/a, no tracking shot in this job (one request, seed 44); its background measure is the BACKGROUND row above.")
    P("9 NO NEW ARTIFACT BY EYE: not read [the crops, the difference picture and the difference videos under FOR THE EYE; until read, the cut is not called held]")
    P(f"PICTURE LINES, numbers only: {miss} MISS, {owed} owed, of {len([r for r in ROWS if r[3]])} judged rows; line 4 and line 9 wait for the look. VBench: owed (fasth3-score only, never here). Audio listen rows: not here.")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    POST.mkdir(parents=True, exist_ok=True)
    if mode == "time":
        for name, part in (("timing", part_time), ("same", part_same)):
            try:
                part()
            except Exception as e:  # noqa: BLE001
                print(f"owed: {name}: {type(e).__name__}: {e}"[:300])
    elif mode == "pic":
        try:
            part_pic()
        except Exception as e:  # noqa: BLE001
            print(f"owed: picture lines: {type(e).__name__}: {e}"[:300])
    else:
        sys.exit("usage: post1498.py time | pic")
