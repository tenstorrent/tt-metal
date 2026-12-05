# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""C3 one-chip gate of the prefill PLE block (``ttnn/prefill/ple.py`` + host rows ``ple_rows.py``) on the REAL PLE layer weights and real tokens.

Run ONLY as  chips.sh run b6-prefill -- env PYTHONPATH=<worktree> python c3_ple.py --n 512 --chunks 2 [--perf] [--out F.jsonl]
Gates: (1) chunked device forward (``--chunks`` chunks, the 9-row conv state carried) == the torch oracle ``tt/ple.py::Ple.forward`` on the same
tokens (PCC of h' and of the final conv state); (2) hand-off: the last 9 rows land in lane ``--lane`` of the 9-slot decode ring phase-aligned, and ONE
decode ``PleDevice(ring=True, lean=True)`` step at t = n on that state equals the oracle's token n (other lanes junk); (3) timing at --perf.
h = the real residual rows of the b5 accuracy file (R_mid layer 30, a statistics stand-in for the post-layer-0 residual), tokens = the real text.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.tt.ple import HostPLEEmbedding, Ple, PleWeights
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ple_device as pd
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT
from models.demos.blackhole.qwen4_35b_a3b.ttnn.ple_host import PleTable
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import ple as pp
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import ple_rows as pr

ACC = "/home/ttuser/ssinghal/qwen4_program/b5/b5-model/acc/sw_base_main_28_40.pt"
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--chunks", type=int, default=2)
ap.add_argument("--lane", type=int, default=5)
ap.add_argument("--perf", action="store_true")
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
        {
            "commit": commit,
            "chips": os.environ.get("TT_VISIBLE_DEVICES"),
            "n": a.n,
            "chunks": a.chunks,
            "argv": " ".join(sys.argv[1:]),
            **k,
        }
    )
    print(s, flush=True)
    if fo:
        fo.write(s + "\n")
        fo.flush()


ck = Qwen4Checkpoint(SNAPSHOT)
cfg = ck.config
w = PleWeights.load(ck, cfg)
emb = HostPLEEmbedding(ck, cfg)
table = PleTable(emb, mode="mmap")
acc = torch.load(ACC, map_location="cpu", mmap=True, weights_only=False)
n1 = a.n + 1  # token n is the decode token of the hand-off gate
toks = np.tile(acc["tokens"].t().reshape(-1).numpy().astype(np.int64), 2)[:n1]
R = acc["R_mid"][30].permute(1, 0, 2, 3).reshape(4, -1, 2048)
h_host = R.repeat(1, -(-n1 // R.shape[1]), 1)[:, :n1].to(torch.bfloat16)  # [4, n1, 2048]
t0 = time.time()
import dataclasses

wf = dataclasses.replace(
    w,
    **{
        f.name: getattr(w, f.name).float()
        for f in dataclasses.fields(w)
        if isinstance(getattr(w, f.name), torch.Tensor)
    },
)
oracle = Ple(emb, wf)
term, ostate = oracle.forward(
    h_host.permute(1, 0, 2).reshape(1, n1, 8192).float(), torch.from_numpy(toks).reshape(1, n1)
)
term = term.reshape(n1, 4, 2048).permute(1, 0, 2)  # [4, n1, 2048]
ostate_n = Ple(emb, wf).forward(
    h_host[:, : a.n].permute(1, 0, 2).reshape(1, a.n, 8192).float(), torch.from_numpy(toks[: a.n]).reshape(1, a.n)
)[1]
rec(ev="oracle", secs=round(time.time() - t0, 1))

mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=256 << 20)
try:
    up = lambda t, shape, lay=ttnn.TILE_LAYOUT: ttnn.from_torch(
        t.reshape(*shape).to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=lay,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )  # noqa: E731
    dev = pp.PlePrefill(mesh, w)
    bounds = np.linspace(0, a.n, a.chunks + 1).astype(int)
    assert all((b - a_) % 32 == 0 for a_, b in zip(bounds[:-1], bounds[1:])), "chunks must be tile multiples"
    pool = ThreadPoolExecutor(max_workers=4)
    tail_tok = pr.initial_tail(table)
    state = dev.zero_state()
    hs = []
    for c in range(a.chunks):
        lo, hi = int(bounds[c]), int(bounds[c + 1])
        rows, tail_tok = pr.lookup_rows(table, toks[lo:hi], tail_tok, pool, 4)
        rows_t = up(torch.from_numpy(rows).view(torch.bfloat16), (1, 1, hi - lo, 2048))
        h_t = up(h_host[:, lo:hi], (1, 4, hi - lo, 2048))
        h_new, state_new = dev.forward(rows_t, h_t, state)
        hs.append(ttnn.to_torch(h_new).float().reshape(4, hi - lo, 2048))
        ttnn.deallocate(state)
        state = state_new
    got = torch.cat(hs, dim=1)
    ref = h_host[:, : a.n].float() + term[:, : a.n]
    rec(
        ev="forward",
        h_pcc=round(es.pcc(got, ref), 5),
        delta_pcc=round(es.pcc(got - h_host[:, : a.n].float(), term[:, : a.n]), 5),
    )
    tail = ttnn.to_torch(state).float().reshape(4, 9, 2048)
    ost = ostate_n.conv.reshape(4, 2048, 9).permute(0, 2, 1).float()  # [4, 9, 2048]
    rec(
        ev="conv_state",
        pcc=round(es.pcc(tail, ost), 5),
        tail_ctx_equal=bool((tail_tok == ostate_n.token_context.reshape(-1).numpy()).all()),
    )
    # hand-off into the decode ring, then ONE decode step at t = n
    dd = pd.PleDevice(mesh, w, wdtype="bf16", readers=3, mid=ttnn.DRAM_MEMORY_CONFIG, ring=True, lean=True)
    pp.handoff_lane(dd.slots, state, a.lane, a.n, mesh)
    placed = []
    for s in range(9):
        sl = ttnn.to_torch(dd.slots[(a.n - 9 + s) % 9]).float().reshape(4, 32, 2048)
        other = torch.cat([sl[:, : a.lane], sl[:, a.lane + 1 :]], dim=1)
        placed.append((es.pcc(sl[:, a.lane], tail[:, s]), float(other.abs().max())))
    rec(
        ev="handoff_placement",
        min_pcc=round(min(p for p, _ in placed), 5),
        other_lanes_absmax=max(o for _, o in placed),
    )
    rows_n, _ = pr.lookup_rows(table, toks[a.n : a.n + 1], tail_tok)
    rows32 = torch.zeros(32, 2048, dtype=torch.bfloat16)
    rows32[a.lane] = torch.from_numpy(rows_n).view(torch.bfloat16)[0]
    h32 = torch.randn(4, 32, 2048).to(torch.bfloat16)
    h32[:, a.lane] = h_host[:, a.n]
    r_t = up(rows32, (1, 1, 32, 2048))
    h_n, delta = dd.step(r_t, up(h32, (1, 4, 32, 2048)), phase=a.n % 9)
    got_d = ttnn.to_torch(delta).float().reshape(4, 32, 2048)[:, a.lane]
    rec(
        ev="decode_continuation",
        delta_pcc=round(es.pcc(got_d, term[:, a.n]), 5),
        h_pcc=round(
            es.pcc(ttnn.to_torch(h_n).float().reshape(4, 32, 2048)[:, a.lane], h_host[:, a.n].float() + term[:, a.n]), 5
        ),
    )
    if a.perf:
        mm = a.n // a.chunks
        rows_t = up(torch.from_numpy(rows[:mm]).view(torch.bfloat16), (1, 1, mm, 2048))
        h_t = up(h_host[:, :mm], (1, 4, mm, 2048))
        st0 = dev.zero_state()

        def f():
            hh, tt = dev.forward(rows_t, h_t, st0)
            ttnn.deallocate(tt)
            return hh

        first_ms, med, mn, mx = es.time_trace(mesh, f, reps=3, windows=4)
        rec(
            ev="perf",
            part="ple_forward",
            M=mm,
            first_ms=round(first_ms, 1),
            median_us=round(med, 1),
            us_per_token=round(med / mm, 3),
        )
finally:
    ttnn.close_mesh_device(mesh)
