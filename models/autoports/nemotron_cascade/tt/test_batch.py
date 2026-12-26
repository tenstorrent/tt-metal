# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Find the first differing activation across slot ownership and occupancy."""

import torch

import ttnn

from .model import Model


def test(mesh):
    tokens = torch.load("/tmp/cascade-reference/long.pt", mmap=True, weights_only=True)["tokens"]
    m = Model(mesh, 16, 1048576)
    try:
        m.allocate_cache(8208, 128)
        for batch in (1, 16):
            m.warmup(batch)
            # An observer materializes intermediate residuals in DRAM.
            # Compile that program too while all decode slots are idle,
            # before recording any prompt or decode trace.
            m._forward(batch, observe=lambda i, x: None)
            ttnn.synchronize_device(mesh)
        m.prompt.warmup()
        table = torch.arange(1, 49, dtype=torch.int32).view(16, 3)
        length = 129
        golden = {}
        failures = []

        def replay(label, slots, active, values, compare):
            b = len(slots)
            print("batch case", label, flush=True)
            for row in active:
                out = m.prefill(tokens[:length], 0, slots[row], table[slots[row]])
                if "prefill" not in golden:
                    golden["prefill"] = out
                torch.testing.assert_close(out, golden["prefill"], atol=0, rtol=0)
            pos = torch.full((b,), -1, dtype=torch.int32)
            pos[active] = length
            m._table(table[slots])
            m._inputs(values, pos, slots)
            first = []

            def observe(i, x):
                v = ttnn.to_torch(ttnn.get_device_tensors(x)[0]).reshape(32, -1)[compare]
                if i not in golden:
                    golden[i] = v[0].clone()
                    return
                bad = (v != golden[i]).sum(-1)
                if bad.any() and not first:
                    first.append(i)
                    print(
                        "first divergence",
                        label,
                        i,
                        m.layers[i]["mode"],
                        bad.tolist(),
                        float((v - golden[i]).abs().max()),
                        flush=True,
                    )

            m._forward(b, observe=observe)
            observed = m.read(b)
            out = observed[compare]
            # Restore each live request to its pre-decode state. Check
            # the unobserved, traced L1 path against the same active rows.
            for row in active:
                restored = m.prefill(tokens[:length], 0, slots[row], table[slots[row]])
                torch.testing.assert_close(restored, golden["prefill"], atol=0, rtol=0)
            traced = m.decode(values, pos, slots, table[slots])
            torch.testing.assert_close(traced[active], observed[active], atol=0, rtol=0)
            if "decode" not in golden:
                golden["decode"] = out[0].clone()
            bad = (out != golden["decode"]).sum(-1)
            print("logit differences", bad.tolist(), "greedy", out.argmax(-1).tolist(), flush=True)
            if bad.any() or first:
                failures.append(label)

        slots = list(range(16))
        same = tokens[length].expand(16).clone()
        replay("solo", [0], [0], same[:1], [0])
        replay("padded", slots, [0], same, [0])
        replay("full", slots, slots, same, slots)
        mixed = tokens[length : length + 16].clone()
        mixed[5] = mixed[13] = mixed[0]
        replay("mixed", slots[::-1], slots, mixed, [0, 5, 13])
        assert not failures, failures
    finally:
        m.close()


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
