# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Minimal-tap variant of ``accuracy/run_acc_device.py`` for long (S ~ 192) GSM8K chain dumps: same 4 slice models of ONE chip, host-summed
partials (``exact.bfloat16()``, the harness' ``--reduce host``), teacher-forced tokens, chained segments via ``--rin``; but it taps ONLY the
last layer's block output ``R_out[B-1]`` (key ``R``, [S,4,32,2048] bf16) and, on the last segment, the final mixed ``hidden`` ([S,32,2048]).
The full-tap dump is ~2 MB/layer/step (7 GB for 17 layers at S=192); this one is ~100 MB per segment.

    chips.sh run b6-mtp -- env QWEN4_GDN_RING_DRAM=1 python run_acc_device_min.py --seg 0:17 --tokens t.pt --steps 192 --out a.pt
"""

import argparse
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

ROOT = "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True, help="A:B decoder layers")
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--steps", type=int, default=192)
    ap.add_argument("--rin", default=None, help="previous segment's dump (key 'R', [S,4,32,2048])")
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default=ROOT)
    a = ap.parse_args()
    A, B = map(int, a.seg.split(":"))
    ids = list(range(A, B))
    S = a.steps
    tokens = torch.load(a.tokens)[:, :S]
    R_in = torch.load(a.rin)["R"][:S] if A > 0 else None
    rout, hidden = [], []
    t_all = time.time()

    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        shared = {}
        opts = M.ModelOptions(use_trace=False, split_trace=False)
        models = [M.Qwen4Model(mesh, CFG, a.root, chip=k, layer_ids=ids, options=opts, shared=shared) for k in range(4)]
        print(json.dumps(dict(ev="built", seg=a.seg, secs=round(time.time() - t_all, 1))), flush=True)
        is_gdn = any(CFG.layer_types[i] == "linear_attention" for i in ids)
        stage = M.Stage(
            "ALL", tuple(ids), embed=(A == 0), ple=(1 in ids), head=(B == CFG.num_hidden_layers), gdn=is_gdn
        )
        for m in models:
            m.stages = [stage]
            m.reset_state()
        m0 = models[0]

        last = m0.layers[-1]
        orig_write = last.hc_write

        def hc_write(which, reduced, R, coef):
            out = orig_write(which, reduced, R, coef)
            if which != "attn":
                rout.append(ttnn.to_torch(out).reshape(4, 32, -1).bfloat16())
            return out

        last.hc_write = hc_write
        if B == CFG.num_hidden_layers:
            orig_head = m0.parts.head.head

            def head(h):
                hidden.append(ttnn.to_torch(h).reshape(32, -1).bfloat16())
                return orig_head(h)

            m0.parts.head.head = head

        def reduce(payloads, seam):
            red = sum(ttnn.to_torch(p).float().reshape(32, -1) for p in payloads).bfloat16()
            return [
                ttnn.from_torch(
                    red.reshape(1, 1, 32, -1),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=p.device(),
                    memory_config=p.memory_config(),
                )
                for p in payloads
            ]

        t0 = time.time()
        for pos in range(S):
            tok = tokens[:, pos].clone()
            tok[opts.live :] = 0
            ctxs = [M.phases(m.cfg, pos) for m in models]
            for m in models:
                m._feed_tokens(tok)
                m._feed_positions(pos)
                if m.uses_ple:
                    m._feed_ple(tok)
                if A > 0:
                    host_r = ttnn.from_torch(
                        R_in[pos].reshape(1, 4, 32, -1).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
                    )
                    ttnn.copy_host_to_device_tensor(host_r, m.R_buf)
            M.lockstep_stage(models, 0, ctxs, reduce=reduce)
            if pos in (0, S - 1) or pos % 16 == 0:
                print(json.dumps(dict(ev="step", pos=pos, secs=round(time.time() - t0, 1))), flush=True)
        out = dict(seg=(A, B), steps=S, tokens=tokens, R=torch.stack(rout))
        if hidden:
            out["hidden"] = torch.stack(hidden)
        torch.save(out, a.out)
        print(json.dumps(dict(ev="saved", out=a.out, secs=round(time.time() - t_all, 1))), flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
