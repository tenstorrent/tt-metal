"""One-off: the in-tree ChromaRampTrim against ramp1487.py's ramp_trim, byte for byte, on a real served clip."""
import sys, numpy as np

sys.path.insert(0, "tt-project/t1487")
import ramp1487 as ref
from models.tt_dit.pipelines.minimax_h3.chroma_ramp import ChromaRampTrim

h, w = 768, 1344
for path in sys.argv[1:]:
    raw = np.fromfile(path, np.uint8).reshape(-1, h * 3 // 2, w)
    r, s, m = ref.curve(raw, h, w)
    want = ref.ramp_trim(raw, h, w, m) if 0.93 <= 1 / m[-1] < 0.990 else raw
    got, logs = raw.copy(), []
    trim = ChromaRampTrim(h, None, logs.append)
    for a, b in ((0, 17), (17, 81), (81, len(got))):
        v = got[a:b]
        v.flags.writeable = False
        trim(v)
    print(
        path.split("/")[-2:],
        "frames",
        len(raw),
        "g8 %.4f" % (1 / m[-1]),
        "equal",
        np.array_equal(got, want),
        "changed",
        not np.array_equal(got, raw),
        logs,
    )
