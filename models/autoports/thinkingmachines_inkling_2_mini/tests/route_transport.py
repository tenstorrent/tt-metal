# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Apply the FP32 margin derivatives to independently restored TT layer errors."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

import ttnn

from ..reference.model import rms
from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt.controller.planes import configure as dense
from ..tt.decoder.graph import Backbone, cache_pages
from ..tt.decoder.planes import split_qkv
from ..tt.decoder.variants import VARIANTS, schedule, worker_l1_bytes
from ..tt.hybrid_layout import BUFFER_COUNT, GROUPS
from ..tt.moe.planes import configure as routers
from ..tt.roofline import VISITS
from ..tt.wide.graph import Prompt
from ..tt.wide.routes import allocate_records, read_records
from .agent_drift import load


def influence(dx, grad):
    return float((dx.double() * grad.double()).sum()) * 1e6


def run(mesh, args):
    ids = load(args.root / "ids.pt")
    n = len(ids)
    rows = (n + 31) // 32 * 32
    trace = load(args.gradient)
    target, pos = trace["visit"], trace["position"]
    grad = trace["grad"]
    pair = grad[target]["pair"]
    gap = float(grad[target]["gap"]) * 1e6
    gold = [load(args.layers / f"layer_{v:02d}.pt") for v in range(target + 1)]
    expected = torch.stack([layer["router_ids"].long().sort().values for layer in gold])
    ckpt = Checkpoint(CHECKPOINT)
    embed = rms(ckpt.raw("embed.weight")[ids].float(), ckpt.config["rms_norm_eps"], ckpt.tensor("embed_norm.weight"))
    weight = ckpt.tensor(f"layers.{target}.mlp.gate.weight")
    bias = ckpt.tensor(f"layers.{target}.mlp.gate.bias")
    signs = "INK_TP_SIGNS" in args.variant
    net = Backbone(mesh, ckpt, scaled=True, direct=True, paired=True, signs=signs)
    split_qkv(net, ckpt, 1, full_depth=True, half="INK_HALF_QKV" in args.variant, signs="INK_QKV_SIGNS" in args.variant)
    routers(net, ckpt, 8)
    if "INK_HALF_MLP" in args.variant:
        from ..tt.moe.input_format import configure as configure_half

        configure_half(net, ckpt)
    dense(net, ckpt, 1 if "INK_LOCAL_WO" in args.variant else 8)
    chunks = (n + 127) // 128
    table = (
        torch.randperm(GROUPS * chunks, generator=torch.Generator().manual_seed(1)).int().add_(1).view(GROUPS, chunks)
    )
    banks = [
        cache_pages(mesh, 1 + GROUPS * chunks, variant=args.variant, visit=i * GROUPS) for i in range(BUFFER_COUNT)
    ]
    cache = [banks[v // GROUPS] for v in range(len(VISITS))]
    prompt = Prompt(net, cache, rows, 2048, dynamic=True, hybrid=True, variant=schedule(args.variant, 16))
    prompt.update(ids.int(), 0, table)
    records = allocate_records(mesh, rows)
    ws = prompt.workspace

    def interpret(x, t):
        if "INK_HALF_MLP" in args.variant and (t is ws.router or t is ws.low_x):
            return x.view(torch.half).float() / (64 if t is ws.router else 8192)
        return x.float()

    def host(t):
        x = interpret(ttnn.to_torch(ttnn.get_device_tensors(t)[0])[:n], t).clone()
        assert torch.isfinite(x).all()
        return x

    def upload(x, t):
        y = F.pad(x, (0, 0, 0, rows - n))
        h = ttnn.from_torch(
            y, dtype=t.dtype, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
        )
        ttnn.copy_host_to_device_tensor(h, t)
        torch.testing.assert_close(host(t), interpret(x, t), rtol=0, atol=0)

    if args.details:
        args.details.mkdir(exist_ok=False)

    def save_stage(v, name, *tensors):
        def gather(t):
            copies = [interpret(ttnn.to_torch(r)[:n], t).clone() for r in ttnn.get_device_tensors(t)]
            assert len(copies) == 4 and all(torch.isfinite(a).all() for a in copies)
            if signs and name in ("project", "experts"):
                # Undo the odd-rank sign before the offline TP tree.
                # Only copies on the host are modified.
                for t_rank in copies[1::2]:
                    t_rank.neg_()
            return torch.stack(copies)

        torch.save([gather(t) for t in tensors], args.details / f"{v:02d}_{name}.pt")

    def measure(mode):
        # 0: normal. 1: restore input. 2: also restore attention residual.
        # 3: also restore both router and expert input terms.
        total = [0.0] * (target + 1)
        scores = {}

        def stage(v, name):
            if v < 0:
                scores["embedding"] = influence(host(prompt.states[0]) - embed, trace["embedding"])
                if mode:
                    upload(embed, prompt.states[0])
                return
            if v > target:
                return
            g = gold[v]
            if args.details and mode == 1:
                if name == "front_qkv":
                    save_stage(v, name, ws.qkv)
                if name == "attention":
                    save_stage(v, name, ws.gated, ws.low_wo)
                if name == "project":
                    save_stage(v, name, ws.partial)
                if name == "attn_tp_conv":
                    save_stage(v, name, ws.residual)
                if name == "mlp_mix":
                    save_stage(v, name, ws.router, ws.low_x)
            if args.details and mode == 3 and name == "experts" and v < target:
                save_stage(v, name, ws.partial)
            if name in ("project_tp_conv", "attn_tp_conv"):
                delta = host(ws.residual) - g["residual"]
                if mode == 1:
                    print("residual", v, influence(delta, grad[v]["residual"]), flush=True)
                if mode >= 2:
                    upload(g["residual"], ws.residual)
            elif name == "mlp_mix":
                h = g["mlp_input"]
                if mode == 3:
                    if "INK_HALF_MLP" in args.variant:
                        # Mirror the single six-fraction-bit RNE step in save_projection.
                        bits = h.contiguous().view(torch.int32)
                        hi = ((bits + 65535 + ((bits >> 17) & 1)) & -131072).view(torch.float32)
                        hi = hi.masked_fill(h.abs() < 2**-20, 0)
                        lo = h - hi
                        lo = lo.masked_fill(lo.abs() < 2**-27, 0)
                        upload((hi * 64).half().view(torch.bfloat16), ws.router)
                        upload((lo * 8192).half().view(torch.bfloat16), ws.low_x)
                    else:
                        hi = h.bfloat16()
                        upload(hi, ws.router)
                        upload((h - hi.float()).bfloat16(), ws.low_x)
                if v == target:
                    x = host(ws.router) + host(ws.low_x)
                    total[v] = influence(x - h, grad[v]["mlp_input"])
                    z = F.linear(x, weight).sigmoid()[pos] + bias
                    scores["cpu_gap"] = float(z[pair[0]] - z[pair[1]]) * 1e6
                    scores["input_error"] = float((x[pos] - h[pos]).norm() / h[pos].norm())

        def observe(v, residual, out):
            if v >= target:
                return
            if args.details and mode == 3:
                save_stage(v, "mlp_tp_conv", out)
            total[v] = influence(host(out) - gold[v]["output"], grad[v]["output"])
            if mode:
                upload(gold[v]["output"], out)

        prompt.run(exact=True, project_last=False, on_stage=stage, observe=observe, records=records)
        choices = read_records(records, n).long().sort().values[: target + 1]
        changed = (choices != expected).any(-1)
        scores["changed"] = int(changed.sum())
        scores["prior_changed"] = int(changed[:target].sum())
        scores["retained"] = [bool(i in choices[target, pos]) for i in pair]
        print("mode", mode, scores, "contribution", total, flush=True)
        assert scores["prior_changed"] == 0
        return scores, total, choices, host(prompt.final[-1])

    try:
        print("measuring", target, pos, "margin in millionths", gap, flush=True)
        natural, actual, choices, last = measure(0)
        _, a, _, _ = measure(1)
        _, b, _, _ = measure(2)
        _, c, _, _ = measure(3)
        check, replay, restored, end = measure(0)
        assert natural == check and actual == replay
        torch.testing.assert_close(restored, choices, atol=0, rtol=0)
        torch.testing.assert_close(end, last, atol=0, rtol=0)
        for v in range(target + 1):
            print(
                "parts",
                v,
                "attention",
                a[v] - b[v],
                "mix",
                b[v] - c[v],
                "expert_or_round",
                c[v],
                "total",
                a[v],
                flush=True,
            )
        predicted = gap + natural["embedding"] + sum(a)
        print(
            "margin",
            gap,
            "predicted",
            predicted,
            "linear",
            gap + actual[target],
            "actual_input",
            natural["cpu_gap"],
            "retained",
            natural["retained"],
            flush=True,
        )
    finally:
        prompt.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "layers", "gradient"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--details", type=Path)
    p.add_argument("--variant", nargs="+", choices=VARIANTS, required=True)
    opts = p.parse_args()
    torch.set_num_threads(5)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        worker_l1_size=worker_l1_bytes(opts.variant),
        trace_region_size=128 << 20,
    )
    try:
        run(mesh, opts)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
