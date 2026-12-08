"""Task 1526, run 5857: the time split of the 15 s text call, OFF (rung 111616) against ON (rung 109568), from the
clips' own records (timed clips only): steady forward x 6 + set-up + encoder + audio + VAE + residue = call_s."""
import json
import sys

import numpy as np

root = sys.argv[1]
SC = {"mo": ("mos", (44, 42, 43)), "sc1": ("sc1s", (43, 44, 45))}
out = []
tot = {}
for sc, (pre, seeds) in SC.items():
    for arm in ("flashoff", "flashon", "flashld"):
        rows = []
        for s in seeds:
            j = json.load(open("%s/out/%s-%s/%s-%s-%s-n362-f6-t-s%d.json" % (root, arm, sc, arm, sc, pre, s)))
            m, st = j["marks"], j["step_t"]
            fw = [st[0] - m["denoising:start"]] + [st[i] - st[i - 1] for i in range(1, 6)]
            steady = float(np.mean(fw[1:]))
            parts = {
                "encoder": m["encoder:end"] - m["encoder:start"],
                "set-up": fw[0] - steady,
                "forwards": 6 * steady,
                "denoise tail": m["denoising:end"] - st[-1],
                "audio": m["audio:end"] - m["audio:start"],
                "vae": m["vae:end"] - m["vae:start"],
            }
            parts["residue"] = j["call_s"] - sum(parts.values())
            parts["call_s"] = j["call_s"]
            parts["steady forward"] = steady
            rows.append(parts)
        mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        tot[(sc, arm)] = mean
        out.append(
            "%-13s bucket %s  " % (arm + "-" + sc, j["bucket"]) + "  ".join("%s %.3f" % (k, v) for k, v in mean.items())
        )
for sc in SC:
    a, b = tot[(sc, "flashoff")], tot[(sc, "flashon")]
    out.append("ON - OFF %-4s " % sc + "  ".join("%s %+.3f" % (k, b[k] - a[k]) for k in a))
print("\n".join(out))
open(root + "/RECON.txt", "w").write(__doc__ + "\n".join(out) + "\n")
