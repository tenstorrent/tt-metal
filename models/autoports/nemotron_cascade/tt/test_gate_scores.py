# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure raw sigmoid precision and verify the executed top-six on real adapter rows."""

import argparse
import json
import os
from pathlib import Path

import torch

import ttnn

from .layer import Weights, run, upload
from .model import host_tensor, load_layer
from .moe import gate_planes


def check(mesh, weights, source, index):
    x = torch.load(source / f"residual-{index-1}.pt", weights_only=True, mmap=True)[-1024:]
    assert x.shape == (1024, 2688) and x.dtype == torch.float32
    gain, state = weights.layer(index)
    norm = torch.nn.functional.rms_norm(x, (2688,), gain.float(), 1e-5)
    w = state["gate.weight"].float().T
    bias = state["gate.e_score_correction_bias"].float()
    ideal = (norm @ w).sigmoid()
    ordered = (ideal + bias).topk(7)
    ids = ordered.indices[:, :6].sort(1).values
    margin = ordered.values[:, 5] - ordered.values[:, 6]
    hi = norm.bfloat16().float()
    layer = load_layer(mesh, weights, index, "E", 16)
    source = upload(mesh, x, dtype=ttnn.float32)
    target = upload(mesh, torch.zeros(4, 1024, 2688), True)
    record = ttnn.to_device(host_tensor(mesh, torch.full((1024, 128), torch.nan)), mesh)
    selections = ttnn.to_device(host_tensor(mesh, torch.full((1024, 16), -1, dtype=torch.int32)), mesh)

    def read(out):
        values = [ttnn.to_torch(t).view(1024, -1).clone() for t in ttnn.get_device_tensors(out)]
        for other in values[1:]:
            torch.testing.assert_close(values[0], other, rtol=0, atol=0)
        return values[0]

    for lo in range(3 if os.getenv("CASCADE_GATE_SPLIT", "0") == "1" else 2):
        os.environ["CASCADE_ROUTER_LO"] = str(int(lo > 0))
        if lo == 2:
            layer["up"] = upload(mesh, gate_planes(w.T))
            faces = norm.unflatten(-1, (-1, 8))
            step = torch.exp2(
                torch.frexp(faces.abs().amax(-1, keepdim=True))[1].float()
                - 1
                - int(os.getenv("CASCADE_GATE_BITS", "5"))
            )
            hi = ((faces / step).round() * step).flatten(-2)
        for trace in (record, selections):
            run(
                mesh,
                32,
                x=source,
                output=target,
                routes=trace,
                prompt_groups=True,
                split_gate=False,
                packed_rank=True,
                **layer,
            )
        a = read(record)
        chosen = read(selections)[:, :6].long().sort(1).values
        assert a.isfinite().all() and a.min() >= 0 and a.max() <= 1
        # Reproduce fixed point comparison, choosing lower IDs on ties.
        q = (a * 2**24).long() + (bias * 2**24).long()
        result = q.argsort(dim=1, descending=True, stable=True)[:, :6].sort(1).values
        torch.testing.assert_close(chosen, result, rtol=0, atol=0)
        norm_hat = hi + (norm - hi).bfloat16().float() if lo else hi
        dot = norm_hat @ w
        sim = dot.sigmoid()
        err = a - sim
        wrong = (chosen != ids).any(1)
        sat = (sim > 0.00001) & (sim < 0.99999) & (a > 0) & (a < 1)
        z = torch.logit(a[sat]) - dot[sat]
        print(
            json.dumps(
                dict(
                    layer=index,
                    low=lo,
                    misses=int(wrong.sum()),
                    margin=margin[wrong].tolist(),
                    sim_misses=int(((sim + bias).topk(6).indices.sort(1).values != ids).any(1).sum()),
                    mae_vs_ideal=float((a - ideal).abs().mean()),
                    mae=float(err.abs().mean()),
                    maximum=float(err.abs().max()),
                    root_mse=float(err.square().mean().sqrt()),
                    mean=float(err.mean()),
                    dot_median=float(z.abs().median()),
                    dot_p95=float(z.abs().quantile(0.95)),
                    dot_mean=float(z.mean()),
                )
            ),
            flush=True,
        )
        torch.save(dict(dot=dot, score=a, ref=ideal, bias=bias), f"gate-{index}-{lo}.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--layers", type=int, nargs="+", default=[38, 47, 1, 22])
    args = p.parse_args()
    torch.set_num_threads(3)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=32000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        w = Weights()
        for i in args.layers:
            check(dev, w, args.capture, i)
    finally:
        ttnn.close_mesh_device(dev)
