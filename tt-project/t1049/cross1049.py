#!/usr/bin/env python3
"""t1049: the cross-check table (RULES.txt section 4 failed: our render of the served file is not the
chat agent's Mystic clips). Reads judge.json and psnr.tsv in the result folder, writes CROSS.txt there.
Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1049/cross1049.py"""
import json
import os
import tempfile
from pathlib import Path

D = Path("/home/smarton/fasth3/private/dense-parity-v1t/mystic-build")
CLIPS = ["c4-s42", "c1-s42", "c4-s43", "c1-s43"]
EXPORT = "export: /v1 path, x264 ultrafast crf 20, no sharpen"


def main():
    j = json.loads((D / "judge.json").read_text())
    rows = j["rows"]
    out = [f"Cross-check of the chat agent's clips (box f302q) against blx04's renders | {EXPORT}",
           "1344x768, 10 s text, 243 frames, 8 forwards, Euler, served math; cases 4 and 1, seeds 42 and 43.", ""]
    for key, name in (("shimmer_p90", "worst tenth"), ("spike_height", "spike height")):
        out.append(f"{name}, clip by clip")
        out.append(f"{'row':<44}" + "".join(f"{c:>9}" for c in CLIPS) + f"{'mean':>9}")
        for r, label in (("turbo8e", "chat agent's Turbo 8 (f302q)"), ("t1048-turbo-dense", "blx04 Turbo dense (#1048)"),
                         ("t1048-turbo-sol", "blx04 Turbo with Sol (#1048)"), ("mystic8e", "chat agent's Mystic 8 (f302q)"),
                         ("s025", "blx04 Mystic 0.25 dense (this task)")):
            pc = rows[r]["per_clip"]
            out.append(f"{label:<44}" + "".join(f"{pc[c][key]:>9.4f}" for c in CLIPS) + f"{rows[r][key]:>9.4f}")
        for a, b, label in (("t1048-turbo-sol", "t1048-turbo-dense", "Sol / dense on Turbo, blx04"),
                            ("turbo8e", "t1048-turbo-dense", "chat agent's Turbo 8 / blx04 Turbo dense"),
                            ("mystic8e", "s025", "chat agent's Mystic 8 / blx04 Mystic dense")):
            pa, pb = rows[a]["per_clip"], rows[b]["per_clip"]
            out.append(f"{label:<44}" + "".join(f"{pa[c][key] / pb[c][key]:>8.2f}x" for c in CLIPS)
                       + f"{rows[a][key] / rows[b][key]:>8.2f}x")
        out.append("")
    out.append("Mean luma PSNR between two clips of the same case and seed, dB (higher = nearer frame by frame)")
    out.append(f"{'pair':<44}" + "".join(f"{c:>9}" for c in CLIPS))
    ps = {}
    for line in (D / "psnr.tsv").read_text().splitlines():
        pair, cs, y = line.split("\t")
        ps.setdefault(pair, {})[cs] = y
    for pair, d in ps.items():
        out.append(f"{pair:<44}" + "".join(f"{float(d[c]):>9.2f}" if c in d and d[c] != "failed" else f"{'-':>9}" for c in CLIPS))
    text = "\n".join(out) + "\n"
    fd, tmp = tempfile.mkstemp(dir=D, prefix="CROSS.txt.")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, D / "CROSS.txt")
    print(text)


if __name__ == "__main__":
    main()
