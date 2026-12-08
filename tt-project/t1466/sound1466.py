#!/usr/bin/env python
"""sound1466.py: the sound rows of task #1466 (Addendum 13 of /home/smarton/fasth3/private/head-dip/RULE.txt). CPU only,
numpy; run by post1466.sh inside its harness/bin/fasth3-cpu hold. No device, no scoring.

Reads the requests the sound job kept under /home/smarton/fasth3/data/t1466/out:
  full-sfed  (a) the picture free-running, the authors' sound fed before every forward (switches-off twin)
  full-vfed  (b) the authors' picture fed before every forward, the sound free-running
  srv-sfed   (a) on the as-served twin, when the job's time allowed it (reported as measured, no verdict)
and beside them job 733's free and fed rows from forwards1466.json, the decoded head shift D of small forward 7 (p1.6)
from look-sound/look1466.json (looksound1466.py) and the exported clips' head dip D from dip/rows1462.json (dip1466.sh).
Applies Addendum 13's two lines as written and writes sound1466.txt and sound1466.json beside this file. A request
whose per-forward files are gone (deleted after their rows were written) keeps its rows from sound1466.json.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cmp1466 as c  # noqa: E402

DATA = Path("/home/smarton/fasth3/data/t1466")
LOOK, DIP = DATA / "look-sound" / "look1466.json", DATA / "dip" / "rows1462.json"
SMALL = [f"p1.{i}" for i in range(8)]
ALL = [f"p{p}.{i}" for p, i in c.FORWARDS]
MOVES, NOT = 0.990, 0.960  # Addendum 13: head-window PCC of latent frame 1, every small forward / after p1.7
REACH, SND = 0.005, 0.90  # Addendum 13's supporting rows of (b)


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def rows(r):
    return {f["fwd"]: f for f in (r or {}).get("forwards", []) if "head" in f}


def request(label, mode, old):
    r = c.request(label, mode)
    if r is not None and rows(r):
        return r
    kept = old.get("requests", {}).get(f"{label}-{mode}")
    if kept:
        kept["from"] = "sound1466.json (the per-forward files are gone)"
    return kept


def verdict(a, look):
    """Addendum 13's lines, as written. Returns (name or None, sentence)."""
    if a is None:
        return None, "no verdict: request (a) (full-sfed) was not kept"
    ra = rows(a)
    gone = [f for f in SMALL if f not in ra]
    if gone:
        return None, f"no verdict: request (a) kept no x0 of {gone}"
    uncounted = [f"{f} {ra[f].get('snd_in_pcc')}" for f in SMALL if ra[f].get("snd_in_pcc", 0.0) < c.IN_LINE]
    lf1 = [ra[f]["lf1"] for f in SMALL]
    said = f"head window of latent frame 1 over p1.0-p1.7: lowest {min(lf1)}, after p1.7 {lf1[-1]}"
    if uncounted:
        return None, f"reported as measured, no verdict: the fed sound does not count (input PCC under {c.IN_LINE}) at {uncounted}; {said}"
    d, d_ref = (look.get("sfed") or {}).get("D"), (look.get("ref") or {}).get("D")
    if d is None or d_ref is None:
        return None, f"no verdict yet: the look of small forward 7 is not decoded; {said}"
    gap = abs(d - d_ref)
    said += f"; decoded head shift D at small forward 7: ours {d} px, the authors' {d_ref} px"
    if min(lf1) >= MOVES and gap <= 1:
        return "the sound moves the head", f"the sound moves the head: {said}"
    if lf1[-1] < NOT and gap >= 2:
        return "it does not", f"the sound does not move the head: {said}"
    return None, f"reported as measured, no verdict (between Addendum 13's lines, or one half without the other): {said}"


def cell(v, n=4):
    return "-" if v is None else f"{v:.{n}f}"


def main():
    old = read(HERE / "sound1466.json")
    base = {r["name"]: r for r in read(HERE / "forwards1466.json").get("requests", [])}
    a, b, s = request("full", "sfed", old), request("full", "vfed", old), request("srv", "sfed", old)
    look, dip = read(LOOK).get("tags", {}), read(DIP)
    name, sentence = verdict(a, look)
    ra, rb, rs = rows(a), rows(b), rows(s)
    free, fed = rows(base.get("full-free")), rows(base.get("full-fed"))
    sfree, sfedr = rows(base.get("srv-free")), rows(base.get("srv-fed"))
    out = ["sound rows of task 1466 (Addendum 13): hedgehog ex4, seed 44, 22 frames, 1344x768; the authors' run: their code, fp32, blx04's CPU",
           "PCC against the authors' x0 of the same forward; head = the head window of latent frame 1; in = this forward's input against theirs",
           f"jobs: (a) {(a or {}).get('job')}, (b) {(b or {}).get('job')}, (a) as served {(s or {}).get('job')}; free and fed rows: job 733 (forwards1466.json)", ""]
    for r, label in ((a, "(a) full-sfed"), (b, "(b) full-vfed"), (s, "(a) as served, srv-sfed")):
        if r is None:
            out.append(f"{label}: not kept")
        elif r.get("warnings"):
            out.append(f"{label}: warnings {r['warnings']}")
    out += ["", "(a) the picture free, the authors' sound fed (switches off)",
            "fwd    head(a)  free733  fed733   snd-in(a)  snd-x0(a)  pic-in(a)"]
    for f in ALL:
        x = ra.get(f, {})
        out.append(f"{f:<6} {cell(x.get('lf1')):<8} {cell(free.get(f, {}).get('lf1')):<8} {cell(fed.get(f, {}).get('lf1')):<8} "
                   f"{cell(x.get('snd_in_pcc'), 6):<10} {cell(x.get('snd_x0_pcc')):<10} {cell(x.get('in_pcc'), 6)}")
    out += ["", "(b) the authors' picture fed, the sound free (switches off)",
            "fwd    head(b)  fed733   under   pic-in(b)  snd-x0(b)  snd-x0 free733  fed733"]
    reach, low_snd, pic_out = [], [], []
    for f in ALL:
        x, y = rb.get(f, {}), fed.get(f, {})
        under = None if x.get("lf1") is None or y.get("lf1") is None else round(y["lf1"] - x["lf1"], 4)
        if under is not None and under >= REACH:
            reach.append(f"{f} {under}")
        if f in SMALL and x.get("snd_x0_pcc") is not None and x["snd_x0_pcc"] < SND:
            low_snd.append(f"{f} {x['snd_x0_pcc']}")
        if x and x.get("in_pcc", 0.0) < c.IN_LINE:
            pic_out.append(f"{f} {x.get('in_pcc')}")
        out.append(f"{f:<6} {cell(x.get('lf1')):<8} {cell(y.get('lf1')):<8} {cell(under):<7} {cell(x.get('in_pcc'), 6):<10} "
                   f"{cell(x.get('snd_x0_pcc')):<10} {cell(free.get(f, {}).get('snd_x0_pcc')):<15} {cell(y.get('snd_x0_pcc'))}")
    if rb:
        out += [f"(b) forwards whose head window is {REACH} or more under job 733's fed row: {reach or 'none'}",
                f"(b) small forwards whose sound x0 PCC is under {SND}: {low_snd or 'none'}",
                f"(b) forwards whose fed picture input does not count (PCC under {c.IN_LINE}): {pic_out or 'none'}"]
    out += ["", "(a) on the as-served twin (reported as measured, no verdict)", "fwd    head     free733  fed733   snd-in"]
    for f in ALL:
        x = rs.get(f, {})
        out.append(f"{f:<6} {cell(x.get('lf1')):<8} {cell(sfree.get(f, {}).get('lf1')):<8} {cell(sfedr.get(f, {}).get('lf1')):<8} {cell(x.get('snd_in_pcc'), 6)}")
    out += ["", "decoded head shift D at small forward 7 (p1.6; the authors' VAE on CPU, measure1324's search; px at 1344x768): "
            + ", ".join(f"{k} {look[k]['D']}" for k in ("ref", "free", "fed", "sfed") if k in look) + ("" if look else "not decoded"),
            "head dip D of the exported clips (row R1, px): "
            + ", ".join(f"{k} {dip[k]['D']}" for k in ("cpu-card", "full-free", "full-fed", "full-sfed", "full-vfed", "srv-free", "srv-fed", "srv-sfed") if k in dip),
            "", "VERDICT " + sentence,
            "not known: other seeds, 10 s clips, the card's 0.54 small size" + ("" if rs else ", the as-served twin with the sound fed")]
    text = "\n".join(out) + "\n"
    doc = {"addendum": 13, "verdict": name, "sentence": sentence, "lines": {"moves_lf1": MOVES, "not_lf1_p17": NOT, "in": c.IN_LINE},
           "requests": {r["name"]: r for r in (a, b, s) if r}, "b_reach": reach, "b_low_sound": low_snd, "b_picture_not_counted": pic_out,
           "look_D_p16": {k: v.get("D") for k, v in look.items()}, "look_dy_p16": {k: v.get("dy_1_12") for k, v in look.items()},
           "clip_D": {k: v.get("D") for k, v in dip.items()}, "clip_dy": {k: v.get("dy_1_12") for k, v in dip.items()}}
    for path, body in ((HERE / "sound1466.txt", text), (HERE / "sound1466.json", json.dumps(doc, indent=1) + "\n")):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(body)
        tmp.replace(path)
    print(text, end="")
    return 0 if a is not None else 4


if __name__ == "__main__":
    sys.exit(main())
