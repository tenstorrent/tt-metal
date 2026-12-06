# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-QSA default-OFF bit-identity check (D-93 ask): the PLAIN decode of the one-chip slice with every QSA flag unset, run from ANY checkout (``--repo``): prints the sha of the
greedy tokens AND of the candidate scores of ``--steps`` steps, eager and traced.  Run it from the base commit's worktree and from the branch HEAD with the SAME arguments: the two
lines must be identical (flag off = unchanged tokens / trace).  It imports nothing of the K-split, so it also runs on the base commit.

    chips.sh run b2-qsa -- timeout -s TERM 900 python plain_sha.py --repo /home/ttuser/ssinghal/wt/qwen4_qsa --live 4 --steps 8
"""

import argparse
import gc
import hashlib
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--live", type=int, default=4)
ap.add_argument("--layers", type=int, default=40)
ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--chip", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--root", default="/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1")
ap.add_argument(
    "--tailfuse",
    type=int,
    default=0,
    help="D-116 (c): QWEN4_QSA_TAILFUSE=1 (the tokens / candidates must equal the flag-off line)",
)
a = ap.parse_args()
for k in (
    "QWEN4_QSA_KSPLIT",
    "QWEN4_QSA_KSPLIT_K",
    "QWEN4_QSA_KSPLIT_X",
    "QWEN4_QSA_LIVE_LANES",
    "QWEN4_QSA_MARGIN_PROBE",
    "QWEN4_QSA_ROWS34",
    "QWEN4_QSA_DRAFT_SCRATCH",
    "QWEN4_QSA_TAILFUSE",
):
    os.environ.pop(k, None)  # the check is of the DEFAULT path
if a.tailfuse:
    os.environ["QWEN4_QSA_TAILFUSE"] = "1"
os.environ["QWEN4_B"] = str(a.live)
os.chdir(a.repo)
sys.path.insert(0, a.repo)

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG  # noqa: E402

mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=512 << 20)
try:
    out = {}
    for traced in (False, True):
        m = M.Qwen4Model(
            mesh, CFG, a.root, chip=a.chip, layer_ids=list(range(a.layers)),
            options=M.ModelOptions(split_trace=True, warm_calls=1, use_trace=traced, context=8192),
        )  # fmt: skip
        toks = torch.randint(0, CFG.vocab_size, (32, a.steps + 2), generator=torch.Generator().manual_seed(a.seed))
        toks[a.live :] = 0
        m.reset_state()
        tk, cand = [], []
        for pos in range(a.steps):
            r = m.step(toks[:, pos], pos)
            tk.append(r.tokens[: a.live].tolist())
            cand.append(ttnn.to_torch(m._cand).float().reshape(32, -1)[: a.live].contiguous())
        m.close()
        del m  # the eager model's persistent L1 stays allocated while the name is bound: the traced model's build then clashed with it at ~13 layers (D-107 clash)
        gc.collect()
        out["traced" if traced else "eager"] = dict(
            tokens=hashlib.sha1(json.dumps(tk).encode()).hexdigest()[:16],
            cand=hashlib.sha1(torch.stack(cand).numpy().tobytes()).hexdigest()[:16],
            first=tk[0],
        )
    print(
        "PLAIN_SHA " + json.dumps(dict(repo=a.repo, live=a.live, steps=a.steps, tailfuse=a.tailfuse, **out)), flush=True
    )
finally:
    ttnn.close_mesh_device(mesh)
