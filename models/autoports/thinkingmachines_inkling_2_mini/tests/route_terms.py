# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Use saved router derivatives to localize error within each branch on a fixed FP32 input."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from ..reference.model import Reference, rms, short_conv
from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from .agent_drift import load


def inputs(model, w, v, x, blocks, seed, g):
    # Capture all projections, including the pre-clipping position query
    # and the dynamic convolution weights in the full-attention layers.
    maps = {}
    linear = F.linear
    names = {id(weight): k[5:] for k, weight in w.items() if k.startswith("attn.")}

    def save_linear(t, weight, *args, **kwargs):
        y = linear(t, weight, *args, **kwargs)
        if id(weight) in names:
            name = names[id(weight)]
            assert name not in maps
            maps[name] = y
            if name == "wo_ud.weight":
                maps["gated"] = t
        return y

    with patch.object(F, "linear", save_linear):
        mlp, residual, new = model.prepare_layer(v, w, x.detach().requires_grad_(), blocks)
    torch.testing.assert_close(mlp, g["mlp_input"], atol=0, rtol=0)
    torch.testing.assert_close(residual, g["residual"], atol=0, rtol=0)
    torch.testing.assert_close(maps["wo_ud.weight"], g["attn"], atol=0, rtol=0)
    derivatives = torch.autograd.grad(residual, tuple(maps.values()), grad_outputs=seed)
    return (
        {k: t.detach() for k, t in maps.items()},
        dict(zip(maps, derivatives, strict=True)),
        tuple(t.detach() for t in new),
    )


def analyze(args):
    trace = load(args.gradient)
    ckpt = Checkpoint(CHECKPOINT)
    model = Reference(ckpt)
    ids = load(args.root / "ids.pt")
    x = rms(ckpt.raw("embed.weight")[ids].float(), model.cfg.rms_norm_eps, ckpt.tensor("embed_norm.weight"))
    blocks = ()
    totals = {}
    for v in range(trace["visit"] + 1):
        g = load(args.layers / f"layer_{v:02d}.pt")
        w = ckpt.layer(v, experts=None)
        seed = trace["grad"][v]
        values, derivatives, blocks = inputs(model, w, v, x, blocks, seed["residual"], g)
        x = g["output"]
        if args.details is None:
            print("verified", v, {k: y.shape[-1] for k, y in values.items()}, flush=True)
            continue

        def read(name):
            return load(args.details / f"{v:02d}_{name}.pt")

        def replicated(y):
            for other in y[1:]:
                torch.testing.assert_close(other, y[0], atol=0, rtol=0)
            return y[0]

        def join(y):
            return y.transpose(0, 1).flatten(1)

        def tree(y):
            return (y[0] + y[1]) + (y[2] + y[3])

        def bias(label, tt, fp, dx):
            delta = (tt.double() - fp.double()) * 1e6
            s = float(fp.square().mean().sqrt())
            pred = torch.stack(
                [
                    fp.double().flatten() / s,
                    fp.sign().double().flatten(),
                    fp.double().abs().flatten() / s,
                    torch.ones_like(fp).double().flatten(),
                ],
                dim=0,
            )
            coef = torch.linalg.solve(pred @ pred.T, pred @ delta.flatten())
            predicted = coef * (pred @ dx.double().flatten())
            rms = float(delta.square().mean().sqrt() / s)
            print(
                "bias",
                v,
                label,
                "rms",
                round(rms, 3),
                "mean",
                round(float(delta.mean()) / s, 3),
                "std",
                round(float(delta.std()) / s, 3),
                "coef",
                [round(t / s, 3) for t in coef.tolist()],
                "gap",
                round(float((delta * dx.double()).sum()), 5),
                [round(t, 5) for t in predicted.tolist()],
                flush=True,
            )

        def project(label, tt, fp, dx):
            assert tt.shape == fp.shape == dx.shape
            delta = tt - fp
            assert torch.isfinite(delta).all()
            z = delta.double() * dx.double() * 1e6
            per_channel = z.sum(0)
            top = int(per_channel.abs().argmax())
            rms = float(delta.norm() / fp.norm()) * 1e6
            gain = float((fp * delta).sum() / fp.square().sum()) * 1e6
            print(
                "stage",
                v,
                label,
                "ppm",
                round(rms, 3),
                "gain",
                round(gain, 3),
                "gap",
                round(float(z.sum()), 5),
                "channel",
                top,
                round(float(per_channel[top]), 5),
                flush=True,
            )
            return float(z.sum())

        (qkv,) = read("front_qkv")
        projected = 0.0
        for k, start in (
            ("wq_du.weight", 0),
            ("gate_attn.weight", 24),
            ("wr_du.weight", 48),
            ("attn_sink_proj.weight", 51),
            ("wk_dv.weight", 52),
            ("k_sconv.weight_proj", 60),
            ("wv_dv.weight", 61),
            ("v_sconv.weight_proj", 69),
        ):
            if k not in values:
                assert k.endswith("weight_proj")
                continue
            t = values[k]
            before = join(qkv[:, :, start * 32 : start * 32 + t.shape[-1] // 4])
            projected += project(k, before, t, derivatives[k])
        context = project("gated", join(sum(read("attention"))), values["gated"], derivatives["gated"])
        output = project("project", tree(read("project")[0]), g["attn"], derivatives["wo_ud.weight"])
        exact = join(sum(read("attention"))).double() @ w["attn.wo_ud.weight"].double().T
        bias("wo", tree(read("project")[0]), exact, derivatives["wo_ud.weight"])
        bias(
            "cpu", g["attn"], values["gated"].double() @ w["attn.wo_ud.weight"].double().T, derivatives["wo_ud.weight"]
        )
        attn = project("residual", replicated(read("attn_tp_conv")[0]), g["residual"], seed["residual"])
        mix = project("mix", replicated(sum(read("mlp_mix"))), g["mlp_input"], seed["mlp_input"])
        parts = dict(qkv=projected, context=context - projected, wo=output - context, attn_conv=attn - output)
        if v < trace["visit"]:
            raw = g["moe"].detach().requires_grad_()
            conv = short_conv(raw, w["mlp_sconv.weight"])
            torch.testing.assert_close(conv + g["residual"], x, atol=0, rtol=0)
            (dmoe,) = torch.autograd.grad(conv, (raw,), grad_outputs=seed["output"])
            bias("experts", tree(read("experts")[0]), g["moe"], dmoe)
            experts = project("experts", tree(read("experts")[0]), g["moe"], dmoe)
            post = project("post", replicated(read("mlp_tp_conv")[0]), g["output"], seed["output"])
            parts.update(experts=experts, mlp_conv=post - experts)
        else:
            parts.update(mix=mix - attn)
        for k, amt in parts.items():
            totals[k] = totals.get(k, 0.0) + amt
        print("parts", v, parts, flush=True)
    print("totals", totals, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "layers", "gradient", "details"):
        p.add_argument("--" + k, type=Path, required=k != "details")
    torch.set_num_threads(5)
    analyze(p.parse_args())
