# t832: the audio figures task #789 used (tt-project/t707/audio707.py), one arm against its default.
# Usage: audio832.py <dir> <seeds, e.g. 0,1>
#   <dir>/out_hifi2/t2v_fox_s<seed>.audio.npy  the default's audio
#   <dir>/out_lofi/t2v_fox_s<seed>.audio.npy   the arm's audio
# Writes <dir>/audio.txt and audio.json.
import sys
from pathlib import Path

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t707")
import audio707 as m

d = Path(sys.argv[1])
m.ROOTS, m.OUT, m.MODES, m.CASES = (d,), d, ("t2v",), ("fox",)
m.SEEDS = tuple(int(s) for s in sys.argv[2].split(","))
sys.exit(m.main())
