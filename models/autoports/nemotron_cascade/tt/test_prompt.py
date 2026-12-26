# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Test joined prompt layers, chunk continuity, trace reset and decode handoff."""

import time

import torch

import ttnn

from .model import Model


def compare(result, gold):
    kl = torch.nn.functional.kl_div(result.float().log_softmax(-1), gold.softmax(-1), reduction="none").sum(-1)
    print(
        "KL",
        kl.mean().item(),
        "p95",
        kl.quantile(0.95).item(),
        "max",
        kl.max().item(),
        "matches",
        int((result.argmax(1) == gold.argmax(1)).sum()),
        "/",
        len(gold),
        flush=True,
    )
    assert torch.isfinite(kl).all()


def test(mesh):
    source = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)
    model = Model(mesh, 16, 1048576)
    try:
        model.allocate_cache(8208, 128)
        model.warmup(1)
        model.warmup(16)
        model.prompt.warmup()
        table = torch.tensor([12], dtype=torch.int32)
        model._table(table.view(1, -1))
        tokens = source["tokens"].flatten()
        p = model.prompt

        def observe(i, output):
            ranks = [ttnn.to_torch(t).view(32, -1).float() for t in ttnn.get_device_tensors(output)]
            assert all(torch.equal(v, ranks[0]) for v in ranks)
            gold = source["hidden"][i + 1, :32]
            err = (ranks[0] - gold).norm(dim=1) / gold.norm(dim=1)
            print("prompt", i, model.layers[i]["mode"], "mean/max rel", err.mean().item(), err.max().item(), flush=True)
            assert torch.isfinite(err).all()

        p.inputs(tokens[:32], 0, 9)
        p.forward(True, observe)
        out = [model.read(32)]
        compare(out[0], source["logits"][:32])
        p.trace(True)
        p.trace(False)
        model._table(table.view(1, -1))
        for start in (32, 64, 96):
            p.inputs(tokens[start : start + 32], start, 9)
            ttnn.execute_trace(mesh, model.traces[32, True], cq_id=0, blocking=False)
            out.append(model.read(32))
        logits = torch.cat(out)
        print("all prompt rows")
        compare(logits, source["logits"][:128])
        for rep in range(4):
            tic = time.perf_counter()
            last = p.prefill(tokens[:128], 0, 9, table)
            print("prefill 128 ms", 1e3 * (time.perf_counter() - tic), flush=True)
            torch.testing.assert_close(last, logits[127], atol=0, rtol=0)
        for length in (1, 2, 7, 16, 31, 33, 65, 97, 127):
            last = p.prefill(tokens[:length], 0, 9, table)
            print("tail", length)
            compare(last[None], source["logits"][length - 1 : length])
        last = p.prefill(tokens[:97], 0, 9, table)
        after = [last]
        for start in range(97, 128):
            after.append(model.decode(tokens[start : start + 1], torch.tensor([start]), [9], table.view(1, -1))[0])
        print("handoff")
        compare(torch.stack(after), source["logits"][96:128])
    finally:
        model.close()


if __name__ == "__main__":
    torch.set_num_threads(6)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=192000000,
    )
    try:
        test(dev)
    finally:
        ttnn.close_mesh_device(dev)
