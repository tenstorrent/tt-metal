# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Static CB region ends of the MTP V2 round (``MtpV2Model``: round + commit, eager, one chip slice, B live users): ``cb_ends.py`` on the programs of ONE forced-accept round.

    bin/sim.sh run b2-hcdense -- python cb_ends_v2.py --live 4 --layers 40 [--pad-bytes N] --out X.jsonl      (env QWEN4_GDN_COMMIT=1 adds the one-program commit)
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
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.mtp import run_mtp_v2 as R  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--layers", type=int, default=40)
ap.add_argument("--live", type=int, default=4)
ap.add_argument(
    "--pad-bytes",
    type=int,
    default=0,
    help="one persistent L1 buffer of this many bytes per bank after the build (probe: pass = every program fits above it)",
)
ap.add_argument("--out", default=None)
a = ap.parse_args()
a.layer_ids, a.pair_users, a.chip, a.context, a.root = None, 0, 0, 8192, R.ROOT
fo = open(a.out, "a") if a.out else None


def emit(**r):
    s = json.dumps({"env": {k: v for k, v in os.environ.items() if k.startswith("QWEN4_")}, **r})
    print(s, flush=True)
    if fo:
        fo.write(s + "\n")
        fo.flush()


cb_ends.install()
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=4096)
rc = 0
try:
    m = R.build(mesh, a, lanes=True, use_trace=False)
    emit(ev="built", lowest=mesh.lowest_occupied_compute_l1_address())
    if a.pad_bytes:
        pad = ttnn.from_torch(
            torch.zeros(1, 1, 1, a.pad_bytes // 2).bfloat16(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )  # noqa: F841
        emit(ev="pad", pad_bytes=a.pad_bytes, lowest=mesh.lowest_occupied_compute_l1_address())
    prompts = torch.randint(0, CFG.vocab_size, (a.live, 2), generator=torch.Generator().manual_seed(0)).tolist()
    res = m.generate_mtp(prompts, 1)  # one forced-accept round + its commit
    top = cb_ends.report(14)
    emit(ev="cb_ends", rounds=len(res.rounds), max_fused_end=top[0]["end"] if top else None, top=top)
    m.close()
except Exception as e:  # noqa: BLE001
    mm = re.search(r"L1 buffer allocated at (\d+) and static circular buffer region ends at (\d+)", str(e))
    emit(
        ev="EXC",
        clash=bool(mm),
        l1_buffer=mm and int(mm[1]),
        cb_end=mm and int(mm[2]),
        error=str(e).strip().splitlines()[0][:300],
        top=cb_ends.report(14),
    )
    rc = 3
finally:
    ttnn.close_mesh_device(mesh)
sys.exit(rc)
