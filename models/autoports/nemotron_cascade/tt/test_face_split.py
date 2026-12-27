# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure Mamba's HiFi4 split error with an identity and the actual block."""

import argparse
import os
from unittest.mock import patch

import torch

import ttnn

from ..reference.goldens import Checkpoint
from . import prompt_projection
from .collective import CollectivePool
from .layer import Weights, upload
from .mamba import face_k
from .model import load_layer
from .sampler import Sampler
from .test_prompt_projection import shards
from .test_wide_mamba import probe as decode
from .test_wide_prompt import compare
from .test_wide_prompt import probe as prompt


def quantize(x, bits):
    if not bits:
        high = x.bfloat16().float()
    else:
        grouped = x.reshape(*x.shape[:-1], -1, face_k())
        exponent = torch.frexp(grouped.abs().amax(-1, keepdim=True)).exponent
        q = torch.exp2((exponent - bits - 1).float().clamp_min(-126))
        high = (torch.round(grouped / q) * q).reshape_as(x)
    return high + (x - high).bfloat16().float()


@torch.inference_mode()
def identity(mesh, weights, idx, bits, up):
    data = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)
    pad = data["hidden"][idx]
    ref = Checkpoint(weights.path).block(idx).norm(pad)[:, :2592]
    layer = load_layer(mesh, weights, idx, "M", 1)
    assert layer["aux"][2].dtype == ttnn.float32
    layer["up"] = up
    x = upload(mesh, pad, dtype=ttnn.float32)
    z = upload(mesh, torch.zeros(4, 128, 2592), True, dtype=ttnn.float32)
    prompt_projection.project(mesh, x, layer, z)
    got = shards(z)
    torch.testing.assert_close(got, got[:1].expand_as(got), atol=0, rtol=0)
    compare("identity", got[0], ref)
    compare("identity_vs_split_model", got[0], quantize(ref, bits))


def exercise(mesh, args):
    weights = Weights()
    pool = CollectivePool(mesh, prompt_pairs=True)
    sampler = Sampler(mesh)
    print("L1", pool.buf.buffer_address(), sampler.recv.buffer_address(), flush=True)
    assert pool.fp32_partials
    eye = torch.eye(2688, dtype=torch.bfloat16)[:, :2592]
    up = upload(mesh, eye.expand(4, -1, -1), True)
    for bits in args.bits:
        with patch.dict(os.environ, CASCADE_FACE_SPLIT_BITS=str(bits)):
            for i in args.layer:
                print(f"split_k={face_k()} split_bits={bits} layer={i}", flush=True)
                identity(mesh, weights, i, bits, up)
                prompt(mesh, pool, weights, i, args.length, [], args.profile)
                if args.steps:
                    solo = decode(mesh, pool, i, args.steps, 1)
                    full = decode(mesh, pool, i, args.steps, 16)
                    torch.testing.assert_close(solo, full, atol=0, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", nargs="+", type=int, default=[0, 2, 32])
    parser.add_argument("--length", nargs="+", type=int, default=[32, 128])
    parser.add_argument("--bits", nargs="+", type=int, default=[0, 2, 3, 4])
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--profile", action="store_true")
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
