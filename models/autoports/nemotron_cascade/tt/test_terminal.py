# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Validate per-rank vocabulary shards on real last-layer goldens."""

import torch

import ttnn

from .layer import Weights, check, run, upload


def terminal(mesh):
    data = torch.load("/tmp/cascade-reference/short.pt", weights_only=True, mmap=True)
    weights = Weights()
    gamma = upload(mesh, weights["backbone.norm_f.weight"].expand(32, -1))
    matrix = upload(mesh, weights["lm_head.weight"].view(4, 32768, 2688).transpose(1, 2), True)
    inp = upload(mesh, data["hidden"][-1, :32])
    output = upload(mesh, torch.zeros(4, 32, 32768), True)
    run(mesh, 32, "LM_HEAD", 1024, inp, gamma, matrix, None, output)
    actual = torch.cat([ttnn.to_torch(t).view(32, -1).float() for t in ttnn.get_device_tensors(output)], 1)
    for n in (1, 16):
        run(mesh, n, "LM_HEAD", 1024, inp, gamma, matrix, None, output)
        part = torch.cat([ttnn.to_torch(t).view(32, -1)[:n].float() for t in ttnn.get_device_tensors(output)], 1)
        torch.testing.assert_close(part, actual[:n], rtol=0, atol=0)
        print("identical logits", n, part.numel(), flush=True)
    gold = data["logits"][:32]
    check(actual, gold)
    kl = torch.nn.functional.kl_div(actual.log_softmax(-1), gold.softmax(-1), reduction="none").sum(-1)
    print(
        "isolated head",
        kl.mean().item(),
        kl.quantile(0.95).item(),
        int((actual.argmax(1) == gold.argmax(1)).sum()),
        "/32",
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        terminal(dev)
    finally:
        ttnn.close_mesh_device(dev)
