# t731: #707's VBench summary and verdict rule (tt-project/t707/vbsum707.py, unchanged) on the ref2v clips.
# Usage: vbsum731.py <dir of <arm>_<tag>.log>
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t707"))
import vbsum707  # noqa: E402

vbsum707.MODES = ("ref2v",)
rc = vbsum707.main()
p = Path(sys.argv[1]) / "vbench.txt"
p.write_text(p.read_text().replace("t707 VBench: lofi against hifi2, 10Eros H3 as served", "t731 VBench: lofi against hifi2, 10Eros H3 ref2v as served", 1))
sys.exit(rc)
