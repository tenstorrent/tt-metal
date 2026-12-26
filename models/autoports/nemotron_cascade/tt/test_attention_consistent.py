# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure the model's corrected online softmax against its exact slow control."""

import argparse
import os
from unittest.mock import patch

import torch
import torch.nn.functional as F

import ttnn

from . import attention_prefill, layer
from .test_attention import pack_weights
from .test_attention_exponential import compare
from .test_attention_poly import sample


class Modes:
    """Apply the real runtime toggle, without substituting kernel sources."""

    def __init__(self, **options):
        self.options = options

    def __iter__(self):
        for key, value in self.options.items():
            with patch.dict(os.environ, CASCADE_FIXED_PEAK="0", CASCADE_UNITY=str(value)):
                yield key, attention_prefill.KERNELS

    def items(self):
        return iter(self)


def test(mesh, reps):
    hidden = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)["hidden"]
    weights = layer.Weights()
    changes = 0
    for index in (5, 12, 19, 26, 33, 42):
        print("Projected rows", index, flush=True)
        gamma, w = weights.layer(index)
        up, _ = pack_weights(w)
        normalized = F.rms_norm(hidden[index], (2688,), gamma.float(), eps=1e-5)
        projected = (normalized @ up.float()).bfloat16()
        shuffle = torch.cat([torch.randperm(128) for _ in range(64)])
        qkv = projected[:, shuffle, :]
        kv = qkv[:, :, 1024:].reshape(4, -1, 2, 128).permute(2, 0, 1, 3).contiguous()
        counts = sample(mesh, Modes(reference=2, fast=1, original=0), qkv[:, -1024:], kv, 0)
        assert not counts["fast"]
        changes += counts["original"]
    print("Original changes", changes, "out of", 6 * 4 * 1024 * 1024, flush=True)
    torch.manual_seed(1546)
    compare(mesh, Modes(reference=2, fast=1, repeat=2), reps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=1)
    options = parser.parse_args()
    torch.manual_seed(8336)
    torch.set_num_threads(4)
    device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        trace_region_size=16000000,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
    )
    try:
        test(device, options.reps)
    finally:
        ttnn.close_mesh_device(device)
