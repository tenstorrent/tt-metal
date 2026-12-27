# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Matched teacher-forced T1024 Mamba stages in the final 16K of the 1M prompt."""

import argparse
import os
from pathlib import Path
from unittest.mock import patch

import torch

import ttnn

from ..reference.goldens import Checkpoint
from ..reference.max_mamba import calculate, unpack
from . import fold, mamba, mamba_prefill, prompt_projection
from .collective import Collective, CollectivePool
from .layer import Weights, upload
from .model import host_tensor, load_layer
from .sampler import Sampler
from .test_prompt_projection import shards
from .test_wide_prompt import cache_state, compare

START = 1048576 - 16384
BLOCK = 1024


def load(path):
    return torch.load(path, weights_only=True, mmap=True)


def seeded(mesh, layer, before):
    # Slot 2 is the immutable first input. The full trajectory advances in slot 1.
    for i, (width, values) in enumerate(zip((96, 1024), before, strict=True)):
        assert values.dtype == torch.float32
        data = torch.zeros(4, 4, values.shape[1])
        data[:, 2].copy_(values)
        target = layer["aux"][2 + i]
        assert target.dtype == ttnn.float32
        host = ttnn.from_torch(
            data.view(-1, width),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
        ttnn.copy_host_to_device_tensor(host, target)
    for got, ref in zip(cache_state(layer, 2), before, strict=True):
        assert torch.equal(got, ref)


def folded_table(mesh, snapshot, tokens):
    # Record only the selected FP32 rows of the actual upload for the
    # conversion comparison. The mixer then indexes the tables on device.
    result = torch.full((4, len(tokens), 2592), torch.nan)
    original = fold.tables

    def record(path):
        for i, table in enumerate(original(path)):
            idx = tokens - i * fold.ROWS
            use = (idx >= 0) & (idx < fold.ROWS)
            result[:, use] = table.reshape(4, fold.ROWS, 2592)[:, idx[use].long()]
            yield table

    with patch.object(fold, "tables", record):
        tables = fold.upload_tables(mesh, snapshot)
    assert result.isfinite().all()
    return result, tables


def teacher(reference, idx, x, before):
    block = reference.block(idx)
    projections, mixed = [], []
    with block.mixer.in_proj.register_forward_hook(lambda m, xs, y: projections.append(fold._parts(y[0]))):
        with block.mixer.out_proj.register_forward_pre_hook(lambda m, xs: mixed.append(xs[0][0].clone())):
            y, history, state, _ = calculate(block, x, before)
    return (
        block.mixer.out_proj,
        torch.cat(projections, dim=1).view(4, len(x), 2592),
        torch.cat(mixed),
        y,
        history,
        state,
    )


@torch.inference_mode()
def probe(mesh, pool, weights, args, idx):
    n = args.blocks * BLOCK
    x = load(args.exact / f"{idx-1}.pt")[:n]
    before = load(args.capture / f"state-{idx}.pt")
    reference = Checkpoint(weights.path)
    post, projected, mixed, target, history, state = teacher(reference, idx, x, before)
    print("layer", idx, "reference on recorded carry vs exact complete run", flush=True)
    exact = load(args.exact / f"{idx}.pt")[:n]
    print("inherited", float((target - exact).norm() / (exact - x).norm()), flush=True)
    layer = load_layer(mesh, weights, idx, "M", 3)
    seeded(mesh, layer, before)
    ring = Collective(mesh, 32, pool)
    modes = [(layer, "standard")]
    if args.planes_control:
        assert "prompt_up" in layer and "prompt_down" in layer
        plain = {k: v for k, v in layer.items() if k not in ("prompt_up", "prompt_down")}
        modes = [(plain, "standard"), (layer, "planes")]
    elif "prompt_up" in layer or "prompt_down" in layer:
        modes = [(layer, "planes")]

    embed = [{} for _ in range(args.blocks)]
    tables = None
    if idx == 0:
        tokens = load(args.golden)["tokens"][START : START + n]
        embeddings = []
        raw = weights["backbone.embeddings.weight"]
        assert torch.equal(raw[tokens.long()].float(), x)
        for part in raw.chunk(8):
            embeddings.append(ttnn.to_device(host_tensor(mesh, part.reshape(-1, 32).clone()), mesh))
            ttnn.synchronize_device(mesh)
        for row, ids in zip(embed, tokens.split(BLOCK), strict=True):
            row.update(ids=ttnn.to_device(host_tensor(mesh, ids.reshape(-1, 32).int()), mesh), embeddings=embeddings)
        if args.fold:
            actual_table, tables = folded_table(mesh, weights.path, tokens)
            compare("folded_host_rows", actual_table, projected)

    inputs = []
    for i, xx in enumerate(x.split(BLOCK)):
        meta = torch.zeros(1, 32, dtype=torch.int32)
        meta[0, 1] = START + i * BLOCK
        meta[0, 3] = 2 if i == 0 else 0
        metadata = ttnn.to_device(host_tensor(mesh, meta), mesh)
        src = embed[i]["embeddings"][0] if idx == 0 else upload(mesh, xx, dtype=ttnn.float32)
        inputs.append((src, metadata, embed[i]))

    mix = upload(mesh, torch.zeros(4, BLOCK, 2048), True)
    y = upload(mesh, torch.zeros(BLOCK, 2688), dtype=ttnn.float32)
    for settings, label in modes:
        for folded in range(1 + int(tables is not None)):
            print(f"layer={idx} mode={label} folded={folded} rows={n}", flush=True)
            z = [upload(mesh, torch.zeros(4, BLOCK, 2592), True, dtype=ttnn.float32) for _ in inputs]
            if not folded:
                for zi, (src, _, embedding) in zip(z, inputs, strict=True):
                    prompt_projection.project(mesh, src, settings, zi, **embedding)
                compare("project", torch.cat([shards(zi) for zi in z], dim=1), projected)
            control = {}
            for paired, grid in args.profiles:
                for bits, mask in args.readouts:
                    print(f"paired={paired} state={grid} output={bits} readout={mask}", flush=True)
                    got, out = [], []
                    with patch.dict(
                        os.environ,
                        CASCADE_SCAN_PAIRED_BITS=str(paired),
                        CASCADE_SCAN_STATE_BITS=str(grid),
                        CASCADE_SCAN_READOUT=str(mask),
                        CASCADE_SCAN_OUTPUT_BITS=str(bits),
                    ):
                        for zi, (src, metadata, embedding) in zip(z, inputs, strict=True):
                            lookup = (embedding["ids"], tables) if folded else None
                            mamba_prefill.run(
                                mesh,
                                zi,
                                mix,
                                layer["aux"],
                                metadata,
                                BLOCK,
                                folded=lookup,
                                paired_output="prompt_down" in settings,
                            )
                            prompt_projection.post(mesh, src, mix, settings, y, ring, **embedding)
                            values = shards(mix)
                            result = values[:, :, :1024] + values[:, :, 1024:]
                            got.append(result.transpose(0, 1).reshape(BLOCK, 4096))
                            ys = shards(y)
                            assert torch.equal(ys, ys[:1].expand_as(ys))
                            out.append(ys[0].clone())
                    values, result = torch.cat(got), torch.cat(out)
                    parts = cache_state(layer, 1)
                    baseline = control.setdefault((paired, grid), parts)
                    for part, ref in zip(parts, baseline, strict=True):
                        torch.testing.assert_close(part, ref, atol=0, rtol=0)
                    actual_history, actual_state = unpack(parts)
                    compare("mixed", values, mixed)
                    compare("history", actual_history, history)
                    compare("state", actual_state, state)
                    compare("delta_state", actual_state - unpack(before)[1], state - unpack(before)[1])
                    local = post(values)
                    compare("mixed_with_fp32_post", local, target - x)
                    compare("post_local", result - x, local)
                    compare("branch", result - x, target - x)
                    compare("residual", result, target)
                    for part, ref in zip(cache_state(layer, 2), before, strict=True):
                        assert torch.equal(part, ref)


def exercise(mesh, args):
    assert mamba.face_k() == 8 and mamba.face_bits() > 0 and os.getenv("CASCADE_SCAN_FACE") == "7"
    pool = CollectivePool(mesh, prompt_pairs=True)
    sampler = Sampler(mesh)
    print("L1", pool.buf.buffer_address(), sampler.recv.buffer_address(), flush=True)
    weights = Weights()
    for idx in args.layer:
        probe(mesh, pool, weights, args, idx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--exact", type=Path, default=Path("/tmp/cascade-reference/max-diag/exact"))
    parser.add_argument("--golden", type=Path, default=Path("/tmp/cascade-reference/max.pt"))
    parser.add_argument("--blocks", type=int, default=4, choices=range(1, 16))
    parser.add_argument("--layer", type=int, nargs="+", default=[0, 2, 4])
    parser.add_argument("--fold", action="store_true")
    parser.add_argument("--planes-control", action="store_true")
    parser.add_argument(
        "--profiles", type=lambda s: tuple(map(int, s.split(","))), nargs="+", default=[(3, 0), (4, 0), (4, 4), (4, 5)]
    )
    parser.add_argument(
        "--readouts",
        type=lambda s: tuple(map(int, s.split(","))),
        nargs="+",
        default=[(int(os.getenv("CASCADE_SCAN_OUTPUT_BITS", "0")), int(os.getenv("CASCADE_SCAN_READOUT", "0")))],
        help="output bits,readout mask pairs to compare against the same carry",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(1243)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        exercise(mesh, args)
    finally:
        ttnn.close_mesh_device(mesh)
