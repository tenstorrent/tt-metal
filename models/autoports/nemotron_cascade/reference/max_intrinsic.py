# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Separate inherited input error from the accumulation inside one recurrent layer."""

import argparse
from pathlib import Path

import torch

from .max_boundaries import initial, reference
from .max_context import Inputs
from .max_later import ROWS, TOTAL, emit, valid
from .max_mamba import propagate, rel, unpack
from .max_reconstruct import load
from .streaming import streamed_block


def make_input(a, d):
    x = initial(a, d.tree, 12)
    layer = d.model.block(13)
    for j, part in enumerate(x.split(32768), 1):
        streamed_block(layer, part)
        assert valid(part)
        emit("progress", tokens=j * 32768)
    target = reference(d.tree, 13)
    diff = rel(x[-len(target) :] - target, target)
    emit("validated", error=diff)
    assert diff < 1e-6
    with a.source.open("xb") as f:
        torch.save(x, f)


def scan(mesh, weights, a, d):
    import os
    from types import SimpleNamespace
    from unittest.mock import patch

    import ttnn

    from ..tt import mamba_prefill, moe, prompt_projection
    from ..tt.collective import CollectivePool
    from ..tt.layer import upload
    from ..tt.model import host_tensor, load_layer
    from ..tt.prompt import Prompt
    from ..tt.sampler import Sampler
    from ..tt.test_wide_prompt import cache_state

    pool = CollectivePool(mesh, prompt_pairs=True)
    sampler = Sampler(mesh)
    emit("l1", tp=pool.buf.buffer_address(), recv=sampler.recv.buffer_address())
    layers = []
    for i in range(13, 19):
        layers.append(load_layer(mesh, weights, i, "E" if i % 2 else "M", 3))
        ttnn.synchronize_device(mesh)
    meta = ttnn.to_device(host_tensor(mesh, torch.zeros(1, 32, dtype=torch.int32)), mesh)
    settings = SimpleNamespace(
        mesh=mesh, ring_pool=pool, residual_dtype=ttnn.float32, layers=layers, meta=meta, folded=None
    )
    p = Prompt(settings, ROWS)
    assert p.fused_tp and "prompt_expert" not in layers[0]
    state = layers[1]
    assert "prompt_up" in state and "prompt_down" in state
    x = load(a.source)
    h = load(d.tree / "middle" / "full12.pt")
    for src, i in [(x, 13), (h, 12)]:
        assert src.shape == (TOTAL, 2688) and src.dtype == torch.float32
        assert rel(src[-ROWS:] - d.hidden(i), d.hidden(i)) < 1e-6
    results = {}
    for name, src in (("from13", x), ("from12", h), ("pair13", h), ("repeat", x)):
        if name == "pair13":
            # Use the existing prompt-plane kernel in this diagnostic subset.
            # Only layer 13 changes. Build the extra planes in memory.
            with patch.dict(os.environ, CASCADE_WEIGHT_CACHE="0"):
                layers[0]["prompt_expert"] = moe.prompt_weights(mesh, weights.path, 13, weights.layer(13)[1])
            ttnn.synchronize_device(mesh)
        for n, xx in enumerate(src[:-ROWS].split(ROWS)):
            fields = torch.full((1, 32), -1, dtype=torch.int32)
            fields[0, :7] = torch.tensor([0, n * ROWS, ROWS, 0, 0, 0, 0])
            ttnn.copy_host_to_device_tensor(host_tensor(mesh, fields), meta)
            inp = upload(mesh, xx, dtype=ttnn.float32)
            if src is x:
                z, mix = p._operands(state)
                prompt_projection.project(mesh, inp, state, z)
                mamba_prefill.run(mesh, z, mix, state["aux"], meta, ROWS, paired_output=True)
            else:
                settings.embeddings = [inp]
                p.wide_forward(False, None)
            if (n + 1) % 8 == 0:
                ttnn.synchronize_device(mesh)
            if (n + 1) % 128 == 0:
                emit("scan", mode=name, tokens=(n + 1) * ROWS)
        ttnn.synchronize_device(mesh)
        assert (n + 1) * ROWS == TOTAL - ROWS
        for i in (14,) if src is x else (14, 16, 18):
            pair = tuple(u.clone() for u in cache_state(layers[i - 13], 1))
            assert all(u.isfinite().all() for u in pair)
            if name == "repeat":
                for obs, ref in zip(pair, results["from13", i], strict=True):
                    assert torch.equal(obs, ref)
                emit("repeated", layer=i)
            else:
                results[name, i] = pair
                with Path(f"{name}-{i}.pt").open("xb") as f:
                    torch.save(pair, f)
                emit("saved", mode=name, layer=i)
    return results


def measure(d, results):
    for i in (14, 16, 18):
        x = d.hidden(i - 1)
        layer = d.model.block(i)
        cases = {"shipped": unpack(load(d.a.captures / f"state-{i}.pt"))}
        for (name, j), pair in results.items():
            if i == j:
                cases[name] = unpack(pair)
        path = d.a.later / f"boundary-{i}.pt"
        teacher = None
        if path.exists():
            data = load(path)
            teacher = cases["fp32"] = (data["history"], data["state"])
        for name, (history, state) in cases.items():
            y, _, _, _ = propagate(layer, x, history.clone(), state.clone())
            extra = {}
            if teacher:
                extra.update(
                    history_error=rel(history - teacher[0], teacher[0]),
                    state_error=rel(state - teacher[1], teacher[1]),
                )
            if name == "fp32":
                assert rel(y - d.hidden(i), d.hidden(i)) < 1e-5
            d.measure(i, name, x, y[d.rows], **extra)


def study(a, d):
    import ttnn

    from ..tt.layer import Weights

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        results = scan(mesh, Weights(a.weights), a, d)
    finally:
        ttnn.close_mesh_device(mesh)
    measure(d, results)


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    d = Inputs(a)
    if a.mode == "prepare":
        make_input(a, d)
    else:
        study(a, d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("later", type=Path)
    p.add_argument("captures", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("mode", choices=("prepare", "study"))
    p.add_argument("--threads", type=int, default=4)
    run(p.parse_args())
