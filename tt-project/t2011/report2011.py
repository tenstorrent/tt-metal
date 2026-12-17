"""report2011.py: writes sound.txt and vbench.txt in task 2011's private folder and prints both.

sound.txt   per arm and seed: recognised words, words wrong against the line, likeness to the voice reference (sA),
            loudness, loudness per second, and the cosine of the track against the dense track of the same seed.
vbench.txt  per arm and seed: the VBench rows of the encode (`VB {json}` lines of vb/<arm>-s<seed>.{fast,ms}.log) and
            arm minus dense.
"""
import json
import re
from pathlib import Path

import numpy as np

Q = Path("/home/smarton/fasth3/data/t2011")
P = Path("/home/smarton/fasth3/private/flash-sparse-schedule")
ARMS = ("D", "M234", "N", "NE")


def sound():
    rows, lufs = {}, {}
    for d in sorted((Q / "snd").glob("t2011-*")):
        for x in (d / "measures.jsonl").read_text().splitlines() if (d / "measures.jsonl").exists() else []:
            r = json.loads(x)
            rows[r["name"]] = r
        for x in (d / "lufs.jsonl").read_text().splitlines() if (d / "lufs.jsonl").exists() else []:
            r = json.loads(x)
            if "name" in r:
                lufs[r["name"]] = r
    out = ["Sound per arm and seed. sA: ECAPA cosine to the man's voice reference (task 1735's measure; the line for",
           "'held' there is 0.68). Words: Whisper on the pipeline's track, wrong words against the prompt's line.",
           "Loudness per second: dB RMS of the mono mix, seconds 0-9. Lips: unknown (no measure, not judged).", ""]
    for name in sorted(rows, key=lambda n: (int(n.split("-s")[1]), ARMS.index(n.split("-s")[0]))):
        arm, seed = name.split("-s")
        r, lu = rows[name], lufs.get(name, {})
        x = np.load(Q / "out" / arm / f"s{seed}" / "audio.npy").astype(np.float64)
        m = x.mean(0)
        per = " ".join(f"{20 * np.log10(np.sqrt((m[i * 32000:(i + 1) * 32000] ** 2).mean()) + 1e-9):.1f}" for i in range(10))
        line = f"{arm} seed {seed}: words wrong {r['wer_line']:.2f} of the line ({r['words']} words heard), sA {r['sA']:.3f}, " \
               f"{lu.get('lufs', '?')} LUFS, peak {r['peak']:.3f}"
        if arm != "D" and (Q / "out" / "D" / f"s{seed}" / "audio.npy").exists():
            d = np.load(Q / "out" / "D" / f"s{seed}" / "audio.npy").astype(np.float64).ravel()
            a = x.ravel()
            line += f", wave cosine to dense {float(a @ d / np.sqrt((a @ a) * (d @ d))):.3f} (first pass only)"
        out += [line, f"  per second dB: {per}", f"  heard: {r['text'].strip()[:400]}"]
    (P / "sound.txt").write_text("\n".join(out) + "\n")
    return out


def vbench():
    vb = {}
    for f in sorted((Q / "vb").glob("*.log")):
        m = re.match(r"(\w+)-s(\d+)\.(fast|ms)\.log", f.name)
        if not m:
            continue
        for x in f.read_text().splitlines():
            if x.startswith("VB "):
                r = json.loads(x[3:])
                r = r.get("scores", r)
                for k, v in r.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        vb.setdefault((int(m.group(2)), m.group(1)), {})[k] = float(v)
    out = ["VBench on the encodes (encodes/<arm>-s<seed>.mp4: libx264 crf 17 from the lossless frames), arm and arm minus dense.", ""]
    for (seed, arm) in sorted(vb, key=lambda k: (k[0], ARMS.index(k[1]))):
        d = vb.get((seed, "D"), {})
        cells = [f"{k} {v:.4f}" + (f" ({v - d[k]:+.4f})" if arm != "D" and k in d else "") for k, v in sorted(vb[(seed, arm)].items())]
        out.append(f"{arm} seed {seed}: " + ", ".join(cells))
    (P / "vbench.txt").write_text("\n".join(out) + "\n")
    return out


if __name__ == "__main__":
    print("\n".join(sound()))
    print("\n".join(vbench()))
