import json
import sys
import time

import numpy as np
import torch

import ttnn

sys.path.insert(0, "/home/ttuser/ssinghal/wt/qwen4_wide_h")
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_wide as MW
from models.demos.blackhole.qwen4_35b_a3b.ttnn import wide_feed as WF
from models.demos.blackhole.qwen4_35b_a3b.ttnn import wide_feed_dev as FD

dev = ttnn.open_device(device_id=0)


def bench(fn, n=400):
    for _ in range(8):
        fn()
    ts = []
    for _ in range(5):
        t = time.perf_counter()
        for _ in range(n // 5):
            fn()
        ts.append((time.perf_counter() - t) / (n // 5) * 1e6)
    return sorted(ts)[2]


rng = np.random.default_rng(0)
out = {}
for W in (4, 5, 6, 8):
    old = MW.PleLaneRingW(dev, 4, W)
    new = FD.PleLaneRingH(dev, 4, W)
    dv = FD.PleLaneRingD(dev, 4, W)
    pos = rng.integers(0, 10**5, size=4)
    adv = rng.integers(1, W + 1, size=4)
    pb = ttnn.from_torch(
        torch.zeros(1, 1, 32, 2048, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev
    )
    rows = rng.integers(-3000, 3000, size=(4, W, 2048)).astype(np.int16)

    def old_rows():
        for c in range(W):
            st = torch.zeros(32, 2048, dtype=torch.int16)
            st[:4] = torch.from_numpy(np.ascontiguousarray(rows[:, c]))
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(
                    st.view(torch.bfloat16).reshape(1, 1, 32, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
                ),
                pb,
            )

    stage = torch.zeros(8, 32, 2048, dtype=torch.int16)

    def host_rows():
        WF.stage_rows(stage, rows)
        for c in range(W):
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(
                    stage[c].view(torch.bfloat16).reshape(1, 1, 32, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
                ),
                pb,
            )

    pk = FD.PleRowsPacked(dev, 4, W, 2048)
    r = dict(
        taps_old=bench(lambda: (old.set_taps(pos, W), old.set_write0(pos))),
        taps_host=bench(lambda: new.set_feed(pos, W)),
        taps_dev=bench(lambda: dv.set_slots(pos)),
        writes_old=bench(lambda: [old.set_write(c, pos, adv) for c in range(1, W)]),
        writes_host=bench(lambda: new.set_write_rows(pos, adv, W)),
        writes_dev=bench(lambda: dv.set_adv32(adv)),
        rows_old=bench(old_rows),
        rows_host=bench(host_rows),
        rows_dev=bench(lambda: pk.upload(rows)),
    )
    out[W] = {k: round(v, 1) for k, v in r.items()}
    print(W, out[W], flush=True)
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "host_feed_micro.json", "w"), indent=1)
ttnn.close_device(dev)
