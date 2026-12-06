# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""ONE-CHIP test of the prefill state gain (RESULT.md "prefill state gain"): the C1 prefill core (ttnn/gdn_prefill.py) over the EXACT layer-0 mixer
input rows of the SP4 run (b6 ``mixer_in_L0_n8192.pt``), one head shard per ``--shard``, against the decode-oracle states of that run
(``state_n{n}_oracle.pt``): per-chip gain <p,o>/<o,o>, norm ratio and cosine at n = 1024 / 2048 / 8192, for each ``--offsets`` entry (g += c).
UNRUN on a device (written during the CPU-only task).

  chips.sh run b2-gdn -- python .../gdn_gain_device.py --label gain0 --shard 1 --offsets 0,1.5e-5,2e-5     (one process per shard, SIGTERM only)
"""

import argparse
import json
import os
import signal
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.gdn_prefill import GdnPrefill  # noqa: E402

B6 = Path("/home/ttuser/ssinghal/qwen4_program/b6/integ/gdn_l0")
ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument(
    "--shard", type=int, default=1, help="head shard (chip index of the weights); shard 1 is the worst at layer 0"
)
ap.add_argument("--offsets", default="0,1.5e-5,2e-5")
ap.add_argument("--ns", default="1024,2048,8192")
ap.add_argument("--chunk", type=int, default=4096)
ap.add_argument("--store", default="/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1")
args = ap.parse_args()
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
NS = [int(x) for x in args.ns.split(",")]
OUT = open(f"/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn/logs/{args.label}.jsonl", "a")


def rec(**k):
    s = json.dumps(k, default=str)
    print(s, flush=True)
    OUT.write(s + "\n")
    OUT.flush()


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
try:
    x_all = torch.load(B6 / "mixer_in_L0_n8192.pt", weights_only=False)["mixer_in_L0"]  # [8192, 2048] bf16
    unit = L.Unit(0, Path(args.store))
    for off in (float(o) for o in args.offsets.split(",")):
        core = GdnPrefill(mesh, unit, args.shard, g_offset=off)
        carry, at, snaps = core.new_carry(), 0, {}
        while at < max(NS):
            nxt = min([n for n in NS if n > at] + [at + args.chunk])  # chunk boundaries also land on every requested n
            n_c = min(nxt - at, args.chunk)
            tp = (n_c + 31) // 32 * 32
            xp = torch.zeros(tp, D.HIDDEN, dtype=torch.bfloat16)
            xp[:n_c] = x_all[at : at + n_c]
            xd = ttnn.from_torch(xp.reshape(1, tp, D.HIDDEN), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            ttnn.deallocate(core.chunk(xd, carry, t_valid=n_c))
            ttnn.deallocate(xd)
            at += n_c
            if at in NS:
                snaps[at] = ttnn.to_torch(carry.state).float().reshape(D.HEADS, D.HEAD_DIM, D.HEAD_DIM)
        for n in NS:
            o = torch.load(B6 / f"state_n{n}_oracle.pt", weights_only=False)[f"gdn_state[0]@{args.shard}"].double()
            p = snaps[n].double()
            rec(ev="gain", shard=args.shard, g_offset=off, n=n, gain=float((p.flatten() @ o.flatten()) / (o.flatten() @ o.flatten())),
                norm_ratio=float(p.norm() / o.norm()), cos=float((p.flatten() @ o.flatten()) / (p.norm() * o.norm())),
                head_gain=[round(float((p[h].flatten() @ o[h].flatten()) / (o[h].flatten() @ o[h].flatten())), 4) for h in range(D.HEADS)])  # fmt: skip
finally:
    ttnn.close_mesh_device(mesh)
