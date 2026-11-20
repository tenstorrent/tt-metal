# t731: #707's audio check (tt-project/t707/audio707.py, unchanged) on the ref2v arms in data/t731.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t707"))
import audio707  # noqa: E402

R = Path("/home/smarton/fasth3/data/t731")
audio707.ROOTS, audio707.OUT, audio707.MODES = (R,), R / "cmp", ("ref2v",)
sys.exit(audio707.main())
