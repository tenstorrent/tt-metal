# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Device side of the accuracy drill-down: a SEGMENT of decoder layers [A, B) on 4 slice models of ONE chip (host-summed partials, as the
lockstep harness), real-text tokens teacher-forced one position per step, tapping every layer boundary.

The residual input of the segment comes from the previous segment's output (``--rin``: exactly what the full chain would feed, the device
output is bf16 and round-trips the host unchanged), so chaining segments 0:10, 10:20, ... reproduces the full 40-layer device chain although
4 slice models of 40 layers do not fit the DRAM of one chip.

Saves ``--out`` (torch): per layer i: ``R_mid[i]`` (after the attention HC write), ``R_out[i]`` ([S,4,32,2048] bf16), ``attn_sum[i]`` /
``mlp_sum[i]`` ([S,32,2048] fp32, the exact sum of the 4 slice partials = the all-reduce input sum), ``blk_attn[i]`` / ``blk_mlp[i]`` (the HC read
outputs = the block inputs [S,32,2048] bf16), ``route_idx[i]`` / ``route_scores[i]`` ([S,32,8], the device router's top-8 of slice 0), ``R_in0``
(segment 0), ``R_ple`` (after the PLE injection) and ``hidden`` (final mixed hidden [S,32,2048] bf16, last segment).

    chips.sh run b5-model -- env QWEN4_GDN_RING_DRAM=1 python run_acc_device.py --seg 0:10 --out acc/dev_0_10.pt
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
ACC = Path("/home/ttuser/ssinghal/qwen4_program/b5/b5-model/acc")


def _term(*_):
    raise SystemExit(143)


signal.signal(signal.SIGTERM, _term)

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG  # noqa: E402

ROOT = "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"


def ring_bf16_sum(parts):
    """Emulation of a ring all-reduce with bf16 accumulation: chunk c of the width starts on device c and is added hop by hop (bf16 after each add)."""
    n, w = len(parts), parts[0].shape[-1]
    out = torch.empty_like(parts[0])
    for c in range(n):
        sl = slice(c * w // n, (c + 1) * w // n)
        acc = parts[c][..., sl].bfloat16()
        for h in range(1, n):
            acc = (acc.float() + parts[(c + h) % n][..., sl].float()).bfloat16()
        out[..., sl] = acc.float()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True, help="A:B decoder layers")
    ap.add_argument("--tokens", default=str(ACC / "tokens.pt"))
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument(
        "--rin",
        default=None,
        help="torch file with R_out of the previous segment's last layer (key 'R'), [S,4,32,2048]",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--reduce", choices=["host", "ring_bf16"], default="host")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument(
        "--lean",
        action="store_true",
        help="long runs: tap only the attention block input and the attention all-reduce sum",
    )
    a = ap.parse_args()
    A, B = map(int, a.seg.split(":"))
    ids = list(range(A, B))
    S = a.steps
    tokens = torch.load(a.tokens)[:, :S]
    R_in = None
    if A > 0:
        R_in = torch.load(a.rin)["R"][:S]
    rec = {}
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
        taps = {
            k: {}
            for k in (
                "R_mid",
                "R_out",
                "attn_sum",
                "mlp_sum",
                "blk_attn",
                "blk_mlp",
                "route_idx",
                "route_scores",
                "red_err",
            )
        }
        extra = {"R_in0": [], "R_ple": [], "hidden": []}

        def host(t):
            return ttnn.to_torch(t)

        for idx, layer in zip(ids, m0.layers):
            orig_write = layer.hc_write

            def hc_write(which, reduced, R, coef, _o=orig_write, _i=idx):
                out = _o(which, reduced, R, coef)
                if a.lean:
                    return out
                taps["R_mid" if which == "attn" else "R_out"].setdefault(_i, []).append(
                    host(out).reshape(4, 32, -1).bfloat16()
                )
                return out

            layer.hc_write = hc_write
            orig_read = layer.hc_read

            def hc_read(which, R, _o=orig_read, _i=idx):
                block, coef = _o(which, R)
                if a.lean and which != "attn":
                    return block, coef
                taps["blk_attn" if which == "attn" else "blk_mlp"].setdefault(_i, []).append(
                    host(block).reshape(32, -1).bfloat16()
                )
                return block, coef

            layer.hc_read = hc_read
            orig_partial = layer.moe_shard.partial

            def partial(x, keep_routing=False, _o=orig_partial, _l=layer, _i=idx):
                out = _o(x, keep_routing=True)
                if a.lean:
                    return out
                ridx, rsc = _l.moe_shard.blk.last_routing
                taps["route_idx"].setdefault(_i, []).append(ridx.clone())
                taps["route_scores"].setdefault(_i, []).append(rsc.clone())
                return out

            layer.moe_shard.partial = partial
        if A == 0:
            orig_res = m0.parts.residual

            def residual(ids4):
                out = orig_res(ids4)
                extra["R_in0"].append(host(out).reshape(4, 32, -1).bfloat16())
                return out

            m0.parts.residual = residual
        if 1 in ids:
            orig_ple = m0.parts.ple.step

            def ple_step(rows, R, phase):
                out = orig_ple(rows, R, phase=phase)
                extra["R_ple"].append(host(out[0]).reshape(4, 32, -1).bfloat16())
                return out

            m0.parts.ple.step = ple_step
        if B == CFG.num_hidden_layers:
            orig_head = m0.parts.head.head

            def head(hidden):
                extra["hidden"].append(host(hidden).reshape(32, -1).bfloat16())
                return orig_head(hidden)

            m0.parts.head.head = head

        def reduce(payloads, seam):
            parts = [host(p).float().reshape(32, -1) for p in payloads]
            exact = sum(parts)
            if a.lean and seam.block != "attn":
                red = exact.bfloat16().float().reshape(1, 1, 32, -1).bfloat16()
                return [
                    ttnn.from_torch(
                        red,
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=p.device(),
                        memory_config=p.memory_config(),
                    )
                    for p in payloads
                ]
            taps["attn_sum" if seam.block == "attn" else "mlp_sum"].setdefault(seam.layer, []).append(exact.clone())
            red = ring_bf16_sum(parts) if a.reduce == "ring_bf16" else exact
            red = red.bfloat16().float()
            taps["red_err"].setdefault((seam.layer, seam.block), []).append(float((red - exact).norm() / exact.norm()))
            tt = red.reshape(1, 1, 32, -1).bfloat16()
            return [
                ttnn.from_torch(
                    tt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=p.device(), memory_config=p.memory_config()
                )
                for p in payloads
            ]

        t0 = time.time()
        for pos in range(S):
            tok = tokens[:, pos].clone()
            tok[opts.live :] = 0  # B < 32 (``QWEN4_B``): the dead lanes feed token 0; users 0..B-1 are the live ones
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
            if pos in (0, S - 1) or pos % (128 if a.lean else 16) == 0:
                print(json.dumps(dict(ev="step", pos=pos, secs=round(time.time() - t0, 1))), flush=True)
        out = dict(seg=(A, B), steps=S, reduce=a.reduce, tokens=tokens)
        for k, per in taps.items():
            out[k] = {i: (torch.tensor(v) if k == "red_err" else torch.stack(v)) for i, v in per.items()}
        for k, v in extra.items():
            if v:
                out[k] = torch.stack(v)
        if B > A and not a.lean:
            out["R"] = out["R_out"][B - 1]
        torch.save(out, a.out)
        print(json.dumps(dict(ev="saved", out=a.out, secs=round(time.time() - t_all, 1))), flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
