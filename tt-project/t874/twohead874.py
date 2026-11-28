"""t874: per mask, the predicted end of the last one-head (chain) core against the last two-head core.
  twohead874.py <percore.json> <profiled mask.npz> <mask.npz> [...]   (run from the project root)"""
import json
import sys

import numpy as np

sys.path.insert(0, "tt-project/t874")
import check874 as C  # noqa: E402
import fit874 as F  # noqa: E402
import replay874 as R  # noqa: E402

meas = C.measured(sys.argv[1], "9600/sparse:sol:s5l24")
f = F.fit(meas, R.replay(R.load_mask(sys.argv[2])))
for path in sys.argv[3:]:
    pred = F.predict(R.replay(R.load_mask(path)), f)
    chain = [float(np.max(d["ends"])) for d in pred]
    two = [float(np.max(d["two"])) for d in pred]
    print(json.dumps(dict(mask=path.split("mask_sol_")[-1][:-4], call=round(max(chain + two), 3), chain_last=round(max(chain), 3), two_head_last=round(max(two), 3),
                          chain_mean=round(float(np.mean([np.mean(d["ends"]) for d in pred])), 3), two_head_mean=round(float(np.mean([np.mean(d["two"]) for d in pred])), 3))), flush=True)  # fmt: skip
