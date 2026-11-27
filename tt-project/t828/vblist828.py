"""t828: print the VBench lines still to score, most wanted first, as fasth3-score --list takes them:
<clip.mp4> <tag> <dims> <log file>. Only final clips: a cell whose clips are about to be replaced is left out, and
the clips task 807 scores (10Eros-Max 6 s text) are never scored here. Order: the three fast dimensions of dense and
the main Sol arm, then their motion_smoothness, then the second Sol arm. A line that failed twice (vb.failcount) is
left out. Usage: vblist828.py [max lines]
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cells828 import FAST, MAIN, cells, vb_logs  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 10**6
    fc = HERE / "vb.failcount"
    failed = Counter(fc.read_text().split()) if fc.exists() else Counter()
    exa = HERE / "vb-exa.list"  # in flight on exabox (scorex828.sh)
    inflight = {x.split()[3] for x in exa.read_text().splitlines()} if (HERE / "vb-exa.running").exists() else set()
    lines = []
    for c in cells():
        if not c["source"] or c.get("vbtag") or "replaced" in c["note"]:
            continue
        for arm, stem in [("dense", c["dense"])] + [(a["arm"], a["stem"]) for a in c["arms"]]:
            main_arm = arm in ("dense", MAIN[c["model"]])
            for s, dims in (("fast", FAST), ("ms", "motion_smoothness")):
                log = vb_logs(c, arm)[s]
                if failed[str(log)] >= 2 or str(log) in inflight:
                    continue
                if log.exists() and any(line.startswith("VB ") for line in log.read_text(errors="replace").splitlines()):
                    continue
                prio = (0 if main_arm else 2) + (0 if s == "fast" else 1)
                tag = f"{c['id']}_{arm}_{c['source']}".replace("@", "at")
                lines.append((prio, len(lines), f"{stem}.mp4 {tag} {dims} {log}"))
    for _, _, line in sorted(lines)[:limit]:
        print(line)


if __name__ == "__main__":
    main()
