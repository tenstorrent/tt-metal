# t789: #707's VBench summary and verdict rule and its audio check (tt-project/t707, unchanged) on the spike clips.
# hifi2 = the default schedule (k=0), lofi = MINIMAX_H3_LOWRES_STEPS=<k>.
# Usage: post789.py vb|audio <k>
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t707"))
what, k = sys.argv[1], sys.argv[2]
C = Path("/home/smarton/fasth3/data/t789/cmp")
head = (
    f"t789 spike: hifi2 = default schedule (k=0), lofi = MINIMAX_H3_LOWRES_STEPS={k}; "
    "10Eros-Max 6 s dense, fox prompt, seeds 0-4 (5 clips per arm)\n"
)
if what == "vb":
    import vbsum707 as m

    m.MODES, m.CASES = ("t2v",), ("fox",)
    sys.argv = [sys.argv[0], str(C / "vb" / f"k{k}")]
    out = C / "vb" / f"k{k}" / "vbench.txt"
else:
    import audio707 as m

    m.ROOTS, m.OUT, m.MODES, m.CASES = (C / f"k{k}",), C / f"k{k}", ("t2v",), ("fox",)
    out = C / f"k{k}" / "audio.txt"
rc = m.main()
out.write_text(head + out.read_text())
sys.exit(rc)
