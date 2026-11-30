#!/usr/bin/env python
"""t1029: the last step's drafts from tf3/tf3.json, by the decision table of NOTES.md (written 12:17 PST 11-30, before
forward 3's check was known). Writes nothing in the user's folder.

  finish1029.py [--data D]   -> D/final/TEXT.json (for final1029.py assemble), D/final/PARITY.txt.draft, D/final/notes.draft

The worker who judges reads the drafts, then runs final1029.py assemble --text D/final/TEXT.json, copies the PARITY draft
to the folder as PARITY.txt (last) and sends the notes.
"""
import argparse
import json
from pathlib import Path

LIM = {"departs": (0.97, 0.25, None, 0.15, 0.85, 1.15), "drifts": (0.99, 0.15, 0.99, 0.05, 0.95, 1.05)}
FOLDER = "/home/smarton/fasth3/private/dense-parity-v1t"


def why(r):
    """The measures that put a part at its word, in plain words (the limits of cmp1029.verdict)."""
    if r["verdict"] not in LIM:
        return ""
    pcc, rel, x0, gap, lo, hi = LIM[r["verdict"]]
    v, x, c = r["velocity"], r["x0"], r["channels"]
    hits = []
    if v["pcc"] < pcc:
        hits.append(f"velocity PCC {v['pcc']:.4f} under {pcc}")
    if v["rel_err"] > rel:
        hits.append(f"relative error {v['rel_err']:.3f} over {rel}")
    if x0 is not None and x["pcc"] < x0:
        hits.append(f"x0 PCC {x['pcc']:.4f} under {x0}")
    if c["mean_gap_max"] > gap:
        hits.append(f"a channel's mean off by {c['mean_gap_max']:.3f} std against {gap}")
    if c["std_ratio_min"] < lo or c["std_ratio_max"] > hi:
        hits.append(f"a channel's std ratio {c['std_ratio_min']}-{c['std_ratio_max']} outside {lo}-{hi}")
    return "; ".join(hits)


def part(name, r):
    v = r["velocity"]
    s = f"{name} {r['verdict']} (velocity PCC {v['pcc']:.4f}, relative error {v['rel_err']:.3f}"
    return s + (f"; {why(r)})" if why(r) else ")")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/home/smarton/fasth3/data/t1029")
    a = p.parse_args()
    data, here = Path(a.data), Path(__file__).resolve().parent
    j = json.loads((data / "tf3/tf3.json").read_text())
    assert j["forward"] == 3 and j["kind"] == "teacher-forced", (j["forward"], j["kind"])
    vd, au = j["video"], j["audio"]
    departs = "departs" in (vd["verdict"], au["verdict"])
    f3 = part("video", vd) + ", " + part("audio", au)
    misses = ["forward 2's audio (a channel's mean off by 0.057 std against 0.05)"]
    misses += [f"forward 3's {n} ({why(r)})" for n, r in (("video", vd), ("audio", au)) if r["verdict"] == "drifts"]
    misses.append("the shimmer (15.3% above the reference's against 15%)")
    misses = "; ".join(misses)
    text = json.loads((here / "text" / ("text-no-fwd3.json" if departs else "text-yes.json")).read_text())

    def fill(s):
        return s.replace("{F3}", f3).replace("{MISSES}", misses)

    text = {k: [fill(x) for x in v] if isinstance(v, list) else fill(v) for k, v in text.items()}
    out = data / "final"
    out.mkdir(exist_ok=True)
    (out / "TEXT.json").write_text(json.dumps(text, indent=1) + "\n")
    length = "length and seed: 4 s (107 frames at 24 fps, 1344x768, 4 forwards), seed 6"
    if departs:
        bad = "; ".join(f"{n}: {why(r)}" for n, r in (("video", vd), ("audio", au)) if r["verdict"] == "departs")
        par = ["match: no", length,
               f"first departing stage: DiT forward 3 (sigma 0.92308), run against torch from the device's own input ({bad})",
               "cause: unknown (forwards 1, 2 and 4 run the same device code and do not depart; the fp32 torch reference shows the "
               "same broken face, so this departure is not what breaks the face)"]
        word = "no: device forward 3 departs from the torch forward run from the same input (" + bad + ")"
    else:
        par = ["match: yes", length,
               f"first departing stage: none (short of the 'matches' limits, not departing: {misses})",
               "cause: in the model at these settings (10Eros-Max v1.0 Turbo, 4 forwards), not in a device path other models share: "
               "its fp32 torch reference with the same prompt and noise shows the same broken face and shimmer spikes; other models "
               "were not run here"]
        word = ("yes: the device dense clip matches the torch reference, which shows the same broken face and shimmer spikes "
                "(the look comes from the model at 4 forwards, not the device path); the device carries 10-15% more shimmer; "
                "no stage departs; short of the 'matches' limits: " + misses)
    (out / "PARITY.txt.draft").write_text("\n".join(par) + "\n")
    notes = [f"result: parity {word}. 4 s, seed 6, 10Eros-Max v1.0 Turbo dense on blx04 against fp32 torch. Forward 3 from the "
             f"device's input: {f3}. Folder: {FOLDER} (index.html, PARITY.txt), written <HH:MM> PST 11-30.",
             f"FastH3 task #1029 (ttp://task/FastH3/1029), dense parity of 10Eros-Max v1.0 Turbo seed 6: {word}. "
             f"Folder on blx04: {FOLDER} (index.html, PARITY.txt). [Authored by AI]"]
    (out / "notes.draft").write_text("\n\n".join(notes) + "\n")
    print(json.dumps({"variant": "no-fwd3" if departs else "yes", "video": vd["verdict"], "audio": au["verdict"], "f3": f3,
                      "out": str(out)}))


if __name__ == "__main__":
    main()
