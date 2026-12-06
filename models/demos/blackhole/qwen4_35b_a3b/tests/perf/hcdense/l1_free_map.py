# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-HC R-in-L1: the L1 free map of the real 40-layer slice (1 chip, eager, B = ``--b``), per flag set, on the ttsim simulator or a chip.

Builds the slice model like ``absorb_insitu.py`` (env flags as given: QWEN4_HC_ABSORB, QWEN4_HC_R_L1, QWEN4_GDN_RING_DRAM, ...), runs ``--steps`` eager steps (every program launch runs
the host-side CB-vs-L1-buffer validator, so a clash is a TT_THROW and the message carries the exact numbers) and prints ``lowest_occupied_compute_l1_address`` after the build and after each step
(the persistent stack in B/bank is ``top - lowest``, the free room above the largest static CB region is ``lowest - cb_end``; GDN step cb_end = 866240).
``--require-free N`` is the silicon rung 0 of the R-in-L1 ladder (audit M1): after the build, ``lowest - cb_end`` must be >= N (one R is 6144 B/bank + 2048 B of margin = 8192) or the run stops
(rc 4) before any step; the live ``lowest`` at every ``gdn_step`` launch (R alive) is recorded too (``gdn_launch``: margin = min lowest - cb_end).

    bin/sim.sh run b2-hcdense -- python l1_free_map.py --layers 40 --steps 1 --b 4 [--out X.jsonl]     (env QWEN4_HC_ABSORB=1 QWEN4_HC_R_L1=1 ...)
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense import cb_ends  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG  # noqa: E402

ROOT = "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"
ap = argparse.ArgumentParser()
ap.add_argument("--layers", type=int, default=CFG.num_hidden_layers)
ap.add_argument("--steps", type=int, default=1)
ap.add_argument("--b", type=int, default=32)
ap.add_argument("--out", default=None)
ap.add_argument(
    "--cb-end", type=int, default=866240, help="static CB region end of the GDN step (P3 v1: 112576 + 753664)"
)
ap.add_argument(
    "--require-free",
    type=int,
    default=0,
    help="stop (rc 4) if lowest - cb-end after the build is below this many bytes per bank",
)
ap.add_argument(
    "--pad-bytes",
    type=int,
    default=0,
    help="after the build: one more persistent L1 buffer of this many bytes per bank (a 1-page row-major tensor), to probe the exact spare: pass = it fits",
)
ap.add_argument(
    "--cb-ends",
    action="store_true",
    help="also print the static CB region end of every generic_op program of the run (cb_ends.py), top --cb-top",
)
ap.add_argument("--cb-top", type=int, default=12)
a = ap.parse_args()
if a.b != 32:
    os.environ["QWEN4_B"] = str(a.b)
fo = open(a.out, "a") if a.out else None


def emit(**r):
    s = json.dumps({"env": {k: v for k, v in os.environ.items() if k.startswith("QWEN4_")}, **r})
    print(s, flush=True)
    if fo:
        fo.write(s + "\n")
        fo.flush()


if a.cb_ends:
    cb_ends.install()
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=4096)
rc = 0
try:
    low = mesh.lowest_occupied_compute_l1_address
    emit(ev="empty", lowest=low())
    m = M.Qwen4Model(
        mesh,
        CFG,
        ROOT,
        chip=0,
        layer_ids=list(range(a.layers)),
        options=M.ModelOptions(split_trace=True, warm_calls=1, use_trace=False),
    )
    emit(ev="built", lowest=low())
    free = low() - a.cb_end
    emit(ev="gate", free_above_cb_end=free, need=a.require_free, ok=free >= a.require_free)
    stop = free < a.require_free
    launches = []
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import (
        gdn_step as gs,  # after the build: the p3 preset is selected by the model, an earlier import raises
    )

    run0 = gs.run

    def run_logged(
        *args, **kw
    ):  # the live lowest L1 address at every GDN step launch (R and every other live L1 buffer included)
        launches.append(low())
        return run0(*args, **kw)

    gs.run = run_logged
    if a.pad_bytes:
        assert a.pad_bytes % 16 == 0
        pad = ttnn.from_torch(  # noqa: F841 (kept alive: the allocation is the probe)
            torch.zeros(1, 1, 1, a.pad_bytes // 2).bfloat16(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        emit(ev="pad", pad_bytes=a.pad_bytes, lowest=low())
    if stop:
        emit(ev="STOP", reason="free room above the GDN step CB end is below --require-free (audit M1); no step run")
        rc = 4
    else:
        toks = torch.randint(0, CFG.vocab_size, (32, 40), generator=torch.Generator().manual_seed(0))
        toks[m.opts.live :] = 0
        m.reset_state()
        for pos in range(a.steps):
            m.step(toks[:, pos], pos)
            emit(ev="step", pos=pos, lowest=low())
        if launches:
            emit(ev="gdn_launch", launches=len(launches), min_lowest=min(launches), margin=min(launches) - a.cb_end)
        if a.cb_ends:
            top = cb_ends.report(a.cb_top)
            emit(ev="cb_ends", max_fused_end=top[0]["end"] if top else None, top=top)
    m.close()
except Exception as e:  # noqa: BLE001
    if a.cb_ends:
        emit(ev="cb_ends_partial", top=cb_ends.report(a.cb_top))
    mm = re.search(r"L1 buffer allocated at (\d+) and static circular buffer region ends at (\d+)", str(e))
    emit(
        ev="EXC",
        clash=bool(mm),
        l1_buffer=mm and int(mm[1]),
        cb_end=mm and int(mm[2]),
        error=str(e).strip().splitlines()[0][:300],
    )
    rc = 3
finally:
    ttnn.close_mesh_device(mesh)
sys.exit(rc)
