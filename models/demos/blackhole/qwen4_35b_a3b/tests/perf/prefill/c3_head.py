# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""C3 one-chip gate of the last-row head hand-in (``ttnn/prefill/head.py``): the decode ``FinalHead`` on a lane-placed last-token R equals the same
head on the natural 32-row tile (bit-equal expected: rows are independent), real final-mixer + LM-head shard 0 weights, real residuals (acc ``R``).

Run ONLY as  chips.sh run b6-prefill -- env PYTHONPATH=<worktree> python c3_head.py [--lane 3] [--out F.jsonl]
"""

import argparse
import json
import os
import subprocess
import sys
import time

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.checkpoint import FINAL_MIXER_PREFIX, Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.tt.gr import GatedResidualWeights
from models.demos.blackhole.qwen4_35b_a3b.ttnn import embedding_head as eh
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import head as ph

ACC = "/home/ttuser/ssinghal/qwen4_program/b5/b5-model/acc/sw_base_main_28_40.pt"
ap = argparse.ArgumentParser()
ap.add_argument("--lane", type=int, default=3)
ap.add_argument("--user", type=int, default=7)
ap.add_argument("--out", default=None)
a = ap.parse_args()
commit = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"],
    capture_output=True,
    text=True,
    cwd=os.path.dirname(os.path.abspath(__file__)),
).stdout.strip()
fo = open(a.out, "a") if a.out else None


def rec(**k):
    s = json.dumps(
        {"commit": commit, "chips": os.environ.get("TT_VISIBLE_DEVICES"), "argv": " ".join(sys.argv[1:]), **k}
    )
    print(s, flush=True)
    if fo:
        fo.write(s + "\n")
        fo.flush()


ck = Qwen4Checkpoint(SNAPSHOT)
mixer = GatedResidualWeights.load(ck, ck.config, FINAL_MIXER_PREFIX, inject=False)
lm_w = eh.lm_head_shard(ck, 0)
acc = torch.load(ACC, map_location="cpu", mmap=True, weights_only=False)
R32 = acc["R"][63].to(torch.bfloat16)  # [4, 32, 2048]: the 32 users' final residuals of step 63
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
try:
    fh = eh.FinalHead(mesh, mixer, lm_w, mixer_opts=eh.MIXER_P0, lm_dtype="bf8")
    up = lambda t, shape: ttnn.from_torch(
        t.reshape(*shape).to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )  # noqa: E731
    nat = ttnn.to_torch(fh.logits(up(R32, (1, 4, 32, 2048)))).float().reshape(32, -1)[a.user]
    # the prefill form: a chunk residual [1,4,M,2048] whose last token is user `user`'s, placed into lane `lane`
    M = 64
    chunk = torch.zeros(4, M, 2048)
    chunk[:, M - 1] = R32[:, a.user].float()
    r_chunk = up(chunk, (1, 4, M, 2048))
    t0 = time.perf_counter()
    tile = ph.lane_tile(mesh, ph.last_row(r_chunk, M - 1), a.lane)
    got = ttnn.to_torch(fh.logits(tile)).float().reshape(32, -1)
    rec(
        ev="head",
        lane_logits_equal=bool(torch.equal(got[a.lane], nat)),
        pcc=round(es.pcc(got[a.lane], nat), 6),
        top1_equal=bool(got[a.lane].argmax() == nat.argmax()),
        other_lanes_zero_input_absmax=float(got[[i for i in range(32) if i != a.lane]].abs().max()),
        vocab_shard=int(got.shape[1]),
        secs=round(time.perf_counter() - t0, 3),
    )
    rt = ttnn.to_torch(tile).float().reshape(4, 32, 2048)
    rec(
        ev="r_tap",
        lane_equal=bool(torch.equal(rt[:, a.lane], R32[:, a.user].float())),
        others_zero=bool((torch.cat([rt[:, : a.lane], rt[:, a.lane + 1 :]], 1) == 0).all()),
    )
finally:
    ttnn.close_mesh_device(mesh)
