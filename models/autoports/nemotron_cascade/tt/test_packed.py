# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Cross-check shared projections against independent traces on unrelated histories."""

import os
import statistics
import time

import torch

import ttnn

from .generator import DeviceGenerator
from .model import Model
from .prefix import PromptCache


def states(model):
    # Keep inactive pages too. Compare as bytes since some are uninitialized.
    for index, layer in enumerate(model.layers):
        if layer["mode"] == "MOE":
            continue
        caches = layer["aux"][-2:]
        for kind, cache in enumerate(caches):
            for rank, t in enumerate(ttnn.get_device_tensors(cache)):
                data = ttnn.to_torch(t).contiguous().view(torch.uint8).reshape(-1)
                yield (index, kind, rank), data.clone()


def exact(a, b, label):
    if a.shape != b.shape or not torch.equal(a, b):
        print("Mismatch", label, flush=True)
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def compare(g, tokens, clients):
    m = g.model
    packs = g.packed
    slots = [11, 2, 9, 0, 6, 14, 4, 12][:clients]
    pages = torch.tensor(
        [[33, 64], [5, 65], [29, 66], [13, 67], [17, 68], [37, 69], [21, 70], [41, 71]], dtype=torch.int32
    )[:clients]
    rows = tokens[:clients]
    poisoned = tokens[8 : 8 + clients]
    samplers = [
        (True, lambda row, seed=slot: m.sampler.sample_prompt(m.logits, m.ids, m.meta, row, 127, 1.0, 0.95, seed))
        for slot in slots
    ]

    def prefill(batch, packed, samples=False, timings=None):
        g.packed = packs if packed else {}
        histories = batch[:, :128]
        calls = packs[clients].calls
        start = time.perf_counter()
        out = g.prefill(
            histories.unbind(),
            [0] * clients,
            slots,
            pages,
            histories=histories,
            original_lens=[128] * clients,
            readouts=samplers if samples else None,
        )
        if timings is not None:
            timings.append(1000 * (time.perf_counter() - start))
        assert packs[clients].calls == calls + int(packed)
        assert all(g.ends[slot] == 128 for slot in slots)
        assert [g.prefix.live[s] for s in slots] == [x.numpy().tobytes() for x in histories]
        return out

    def follow(batch):
        # Permute the compact row order independently on each forced step.
        logits = []
        for k in range(4):
            order = torch.arange(clients).roll(k + 1).flip(0)
            t = batch[order, 128 + k]
            pos = torch.full((clients,), 128 + k, dtype=torch.int32)
            logits.append(g.decode(t, pos, [slots[i] for i in order], pages[order]))
        return torch.stack(logits)

    start_logits = prefill(rows, False)
    expected = follow(rows)
    cached = dict(states(m)) if clients == 8 else {}
    # Refill the very same slots and KV pages with different histories.
    # A missing write in the packed run cannot inherit the reference.
    assert not torch.equal(start_logits, prefill(poisoned, False))
    follow(poisoned)
    actual = prefill(rows, True)
    exact(actual, start_logits, "all prefill logits")
    exact(follow(rows), expected, "four forced steps")
    if cached:
        size = 0
        for name, data in states(m):
            exact(data, cached.pop(name), name)
            size += data.numel()
        assert not cached
        print("Packed cache bytes exact", size, flush=True)

    # Advance real device samplers with distinct seeds. Include metadata
    # uploads and token reads, and exclude untimed warmups and comparisons.
    answer = prefill(rows, False, True)
    exact(prefill(rows, True, True), answer, "seeded IDs")
    trials = [[], []]
    for rep in range(5):
        for packed in (bool(rep & 1), not bool(rep & 1)):
            actual = prefill(rows, packed, True, trials[packed])
            exact(answer, actual, "repeated seeded IDs")
    print(
        "Packed P128",
        clients,
        "exact logits",
        start_logits.numel() + expected.numel(),
        "serial/packed ms",
        [round(statistics.median(t), 3) for t in trials],
        trials,
        flush=True,
    )


def run(mesh):
    tok = torch.load("/tmp/cascade-reference/bench-context.pt", weights_only=True, mmap=True)
    if isinstance(tok, dict):
        tok = tok["tokens"]
    tokens = tok.flatten()[: 16 * 132].reshape(16, 132).int()
    m = Model(mesh, 16, 1048576, prefix_slots=2)
    try:
        g = DeviceGenerator(m, 16, 1048576)
        g.prefix = PromptCache(16, 2)
        g.allocate_cache(80, 128)
        g.prepare_traces((1, 2, 4, 8), True)
        m.traces[("prompt_sampler",)] = m.sampler.capture_prompt(m.logits, m.ids, m.meta)
        for b in (2, 4, 8):
            m._trace(b, True)
        assert sorted(g.packed) == [2, 4, 8]
        for b in (2, 4, 8):
            compare(g, tokens, b)
        assert not g.prefix.saved
    finally:
        m.close()


if __name__ == "__main__":
    os.environ["CASCADE_PACK_PROMPTS"] = "1"
    torch.set_num_threads(3)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=256000000,
    )
    try:
        run(device)
    finally:
        ttnn.close_mesh_device(device)
