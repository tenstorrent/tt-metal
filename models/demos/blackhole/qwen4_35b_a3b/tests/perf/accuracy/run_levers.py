# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Replay-only step time of ONE slice model (all layers, identity hooks, traced) under precision-lever env configs, in ONE session.

Every config is a dict of env vars applied while that model is built (levers are read at build time) and removed afterwards; configs are
run round-robin ``--repeat`` times per slice so a drift of the box shows up as a spread between the repeats.

    chips.sh run b5-model -- python run_levers.py --root <converted dir> --slices 0,2 --steps 10 \
        --configs '{"base": {}, "hc_bf8": {"QWEN4_HC_WDTYPE": "bf8"}}'
    ... --configs '{"B4": {"QWEN4_B": "4"}, "B8": {"QWEN4_B": "8"}, "B16": {"QWEN4_B": "16"}, "B32": {}}'   (E-B: live users B)
"""

import argparse
import gc
import json
import os
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))


def _term(*_):
    raise SystemExit(143)


signal.signal(signal.SIGTERM, _term)

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG  # noqa: E402


def measure(mesh, root, chip, layers, steps, seed):
    m = M.Qwen4Model(
        mesh,
        CFG,
        root,
        chip=chip,
        layer_ids=list(range(layers)),
        options=M.ModelOptions(split_trace=True, warm_calls=1),
    )
    toks = torch.randint(0, CFG.vocab_size, (32, 40), generator=torch.Generator().manual_seed(seed))
    toks[m.opts.live :] = 0  # B < 32 (``QWEN4_B``): the dead lanes feed token 0
    m.reset_state()
    pos, out = 0, None
    while True:
        while pos < steps:
            m.step(toks[:, pos], pos)
            pos += 1
        try:
            out = m.replay_only_us(pos - 1)
            break
        except KeyError:  # the variants of the last position are captured on their second visit
            if pos >= 40:
                raise
            steps = pos + 1
    m.close()
    del m
    gc.collect()
    return dict(pos=pos - 1, **out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--slices", default="0")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--layers", type=int, default=CFG.num_hidden_layers)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--configs", required=True, help='JSON {"name": {"ENV": "value"}}, run in this order')
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    configs = json.loads(a.configs)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=256 << 20)
    rows = []
    try:
        for rep in range(a.repeat):
            for chip in map(int, a.slices.split(",")):
                for name, env in configs.items():
                    saved = {k: os.environ.get(k) for k in env}
                    os.environ.update(env)
                    t0 = time.time()
                    try:
                        r = measure(mesh, a.root, chip, a.layers, a.steps, a.seed)
                    finally:
                        for k, v in saved.items():
                            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
                    row = dict(
                        ev="replay", rep=rep, slice=chip, config=name, env=env, secs=round(time.time() - t0, 1), **r
                    )
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    if a.out:
                        with open(a.out, "a") as f:
                            f.write(json.dumps(row) + "\n")
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
