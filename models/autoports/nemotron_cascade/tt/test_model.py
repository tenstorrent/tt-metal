# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check joined rank outputs, position-zero reset, traced replay and warm step time."""

import argparse
import faulthandler
import time

import torch

import ttnn

from .collective import Collective
from .model import Model


def compare(output, gold):
    actual = output.float().flatten()
    target = gold.float().flatten()
    print(
        "relative error",
        float((actual - target).norm() / target.norm()),
        "gain",
        float(actual.dot(target) / target.dot(target)),
    )
    assert actual.isfinite().all()


def test(mesh, positions, reps):
    data = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)
    m = Model(mesh, 16, 1048576)
    try:
        m.allocate_cache(8208, 128)
        m.rings[1] = Collective(mesh, 1)
        table = torch.arange(1, 8193, dtype=torch.int32).view(1, -1)
        m._table(table)
        m._inputs(data["tokens"][:1], torch.tensor([0]), [0])

        def observe(i, x):
            partials = [ttnn.to_torch(t).reshape(32, -1)[0] for t in ttnn.get_device_tensors(x)]
            print(
                "layer",
                i,
                m.layers[i]["mode"],
                "rank spread",
                float((torch.stack(partials) - partials[0]).abs().max()),
                end=" ",
            )
            compare(partials[0], data["hidden"][i + 1, 0])
            assert all(torch.equal(t, partials[0]) for t in partials)

        m._forward(1, observe)
        first = m.read(1)
        print("untraced logits")
        compare(first, data["logits"][0])
        out = []
        for p in range(positions):
            logits = m.decode(data["tokens"][p : p + 1], torch.tensor([p]), [0], table)
            if not p:
                torch.testing.assert_close(logits, first, rtol=0, atol=0)
            out.append(logits)
        actual = torch.cat(out)
        gold = data["logits"][:positions]
        kl = torch.nn.functional.kl_div(actual.log_softmax(-1), gold.softmax(-1), reduction="none").sum(-1)
        print(
            "teacher-forced",
            positions,
            "KL",
            kl.mean().item(),
            "p95",
            kl.quantile(0.95).item(),
            "matches",
            int((actual.argmax(1) == gold.argmax(1)).sum()),
        )
        # Repeat a reset step so time is independent of mutated state.
        m._inputs(data["tokens"][:1], torch.tensor([0]), [0])
        ttnn.synchronize_device(mesh)
        start = time.perf_counter()
        for _ in range(reps):
            ttnn.execute_trace(mesh, m.traces[1, True], cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        print("reset step ms", 1000 * (time.perf_counter() - start) / reps)
        torch.testing.assert_close(first, m.read(1), atol=0, rtol=0)
    finally:
        m.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--positions", type=int, default=128)
    p.add_argument("--reps", type=int, default=100)
    args = p.parse_args()
    faulthandler.dump_traceback_later(60)
    torch.set_num_threads(6)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    dev = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=96000000,
    )
    try:
        test(dev, args.positions, args.reps)
    finally:
        ttnn.close_mesh_device(dev)
