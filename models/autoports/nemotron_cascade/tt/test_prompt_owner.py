# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare joined rank-owned prompt and packed traces with the original all-gather."""

import argparse
import os
import statistics
import time
from unittest.mock import patch

import torch

import ttnn

from .generator import DeviceGenerator
from .model import Model
from .prefix import PromptCache
from .test_packed import compare, exact, states


def validate(mesh, model, mode):
    source = torch.load("/tmp/cascade-reference/bench-context.pt", mmap=True, weights_only=True)
    rows = (source["tokens"] if isinstance(source, dict) else source).flatten().int()
    g = DeviceGenerator(model, 16, 1048576)
    g.prefix = PromptCache(16, 2)
    g.allocate_cache(80, 128)
    prompt = model.prompt
    variants = (prompt.wide, *prompt.intermediate, prompt.bulk)
    assert [p.length for p in variants] == [128, 512, 256, 1024]
    model.warmup(1, sample=True)
    with patch.dict(os.environ, CASCADE_TP_OWNER="0"):
        prompt.warmup()
    batches = (1, 2, 4, 6, 8, 16)
    g.prepare_traces(batches, True)
    model.traces[("prompt_sampler",)] = model.sampler.capture_prompt(model.logits, model.ids, model.meta)
    for b in batches:
        model._trace(b, True)
        model._trace(b, True, True)
    # Both controls and candidates run from the same addresses. Capture
    # the alternative prefill schedules only after every program exists.
    keys = []
    with patch.dict(os.environ, CASCADE_TP_OWNER="0"):
        for p in variants:
            for head in (False, True):
                key = (p.length, head)
                keys.append(key)
                original = model.traces.pop(key)
                model.traces[("gather", *key)] = p.trace(head)
                model.traces[key] = original
    print("Owner mode", mode, "trace count", len(model.traces), flush=True)
    active = True

    def select(candidate):
        nonlocal active
        if active != candidate:
            for key in keys:
                other = ("gather", *key)
                model.traces[key], model.traces[other] = model.traces[other], model.traces[key]
            active = candidate

    # The packed traces still use the new transport. Their serial
    # controls run the original full all-gather and independent sums.
    select(False)
    assert sorted(g.packed) == [2, 4, 8]
    for clients in sorted(set(g.packed) | g.pack_padding):
        compare(g, rows[: 16 * 132].reshape(16, 132), clients)
    assert not g.prefix.saved
    table = torch.randperm(79, generator=torch.Generator().manual_seed(2601)).int() + 1

    def trial(length):
        slot = 13
        tokens = rows[:length]
        boundary = (length - 1) // 128 * 128

        def prefill(data, readout=None):
            return prompt.prefill(data, 0, slot, table, save=18 if boundary else 0, save_at=boundary, readout=readout)

        def chain(data):
            outputs = [prefill(data)]
            for pos in range(length, length + 3):
                outputs.append(model.decode(rows[pos : pos + 1], torch.tensor([pos]), [slot], table.view(1, -1))[0])
            return torch.stack(outputs)

        select(False)
        expected = chain(tokens)
        assert torch.isfinite(expected).all()
        saved = dict(states(model)) if length in (127, 1023, 2048) else {}
        assert not torch.equal(chain(rows[8192 : 8192 + length]), expected)
        select(True)
        exact(chain(tokens), expected, "prompt and forced decode")
        size = 0
        if saved:
            for name, data in states(model):
                exact(data, saved.pop(name), name)
                size += data.numel()
            assert not saved
        if boundary:
            restored = prompt.prefill(tokens[boundary:], boundary, 2, table, restore=18)
            exact(restored, expected[0], "restore last page")

        def draw(index):
            assert index == (length - 1) % 32
            return model.sampler.sample_prompt(
                model.logits, model.ids, model.meta, index, length - 1, 1.0, 0.95, (1 << 50) + length
            )

        durations = [[], []]
        first = None
        for rep in range(5):
            for candidate in (rep % 2, 1 - rep % 2):
                select(candidate)
                start = time.perf_counter()
                ids = prefill(tokens, draw)
                durations[candidate].append(1e3 * (time.perf_counter() - start))
                if first is None:
                    first = ids.clone()
                exact(ids, first, "sampled prompt")
        control, owner = map(statistics.median, durations)
        gain = statistics.median(a - b for a, b in zip(*durations, strict=True))
        print(
            "Owner exact",
            length,
            "logits",
            expected.numel(),
            "cache bytes",
            size,
            "ms",
            round(control, 4),
            round(owner, 4),
            "paired gain",
            round(gain, 4),
            "samples",
            durations,
            flush=True,
        )

    for length in (65, 127, 128, 161, 255, 256, 289, 511, 512, 641, 1023, 1024, 1152, 2048):
        trial(length)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    os.environ["CASCADE_TP_OWNER"] = str(args.mode)
    torch.set_num_threads(3)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        l1_small_size=24576,
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        trace_region_size=256000000,
    )
    try:
        model = Model(mesh, 16, 1048576, prefix_slots=2)
        try:
            validate(mesh, model, args.mode)
        finally:
            model.close()
    finally:
        ttnn.close_mesh_device(mesh)
