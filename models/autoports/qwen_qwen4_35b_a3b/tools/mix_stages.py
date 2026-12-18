# SPDX-License-Identifier: Apache-2.0
"""HC-mix stage times of a moe_layer run from its timestamp dump (logs/moe_layer_ts_B{B}.npy).
Usage: python tools/mix_stages.py logs/moe_layer_ts_B1.npy"""
import sys

import numpy as np

TICK_US = 1 / 1350.0
HC = list(range(64))
LEAD = [8 * g + 2 for g in range(8)]
MHUB = 109
RED = list(range(99, 108))
NC, BR = 0, 1


def main(path):
    ts = np.load(path).astype(np.float64)
    for c in range(ts.shape[0]):
        a = ts[c]
        st = a[:, :, 0]
        t0 = st[st > 0].min()

        def get(cs, r, s, f):
            v = [a[i, r, s] for i in cs if a[i, r, s] > 0]
            return (f(v) - t0) * TICK_US if v else float("nan")

        rows = [
            ("HC x loaded (NC3)", HC, NC, 3),
            ("HC sumsq done (T1)", HC, BR, 101),
            ("HC ss sent (BR10)", HC, BR, 10),
            ("HC x+xc+consts in (NC1)", HC, NC, 1),
            ("HC mix weights in (BR4)", HC, BR, 4),
            ("leaders ssr in (NC10)", LEAD, NC, 10),
            ("leaders ssl done (T5)", LEAD, BR, 105),
            ("hub ssr in (NC10)", [MHUB], NC, 10),
            ("hub norm done (T7)", [MHUB], BR, 107),
            ("hub const mcast (NC15)", [MHUB], NC, 15),
            ("hub r mcast (BR10)", [MHUB], BR, 10),
            ("HC r in (NC11)", HC, NC, 11),
            ("HC normalize done (T2)", HC, BR, 102),
            ("HC down done (T3)", HC, BR, 103),
            ("HC dp sent (BR11)", HC, BR, 11),
            ("leaders dpr in (NC12)", LEAD, NC, 12),
            ("leaders dl done (T6)", LEAD, BR, 106),
            ("leaders dl sent (BR12)", LEAD, BR, 12),
            ("reducers dp in (NC12)", RED, NC, 12),
            ("reducers silu done (T8)", RED, BR, 108),
            ("reducers h mcast (BR1)", RED, BR, 1),
            ("HC h in (NC13)", HC, NC, 13),
            ("HC up/gate done (T4)", HC, BR, 104),
            ("HC bin sent (BR1)", HC, BR, 1),
            ("hub xm mcast NC half (NC16)", [MHUB], NC, 16),
            ("hub xm mcast BR half (BR3)", [MHUB], BR, 3),
            ("xm ready (NC20)", list(range(99)), NC, 20),
        ]
        print(f"chip{c}: stage (us from program start)       min     max")
        for n, cs, r, s in rows:
            print(f"  {n:34s} {get(cs, r, s, min):7.2f} {get(cs, r, s, max):7.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
