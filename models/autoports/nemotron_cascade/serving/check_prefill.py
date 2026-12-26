# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Time the exact HTTP 128-token prompts and check prefill sampling against logits."""

import argparse
import json
import statistics
from time import perf_counter
from unittest.mock import patch

import torch

import ttnn

from ..tt import prompt as tt_prompt
from ..tt.generator import DeviceGenerator
from ..tt.model import Model, host_tensor
from ..tt.sampler import oracle
from .measure import prompt


def route_probe(model, slots, tokens, table):
    # Log exact routed IDs on a separate eager pass. The latency probes below
    # use the uninstrumented serving trace with the same input and KV blocks.
    original = tt_prompt.run
    outputs = iter(slots)

    def instrument(*args, **kwargs):
        if kwargs.get("prompt_groups"):
            kwargs["routes"] = next(outputs)
        return original(*args, **kwargs)

    model._table(table.view(1, -1))
    model.prompt.wide.inputs(tokens, 0, 0)
    with patch.object(tt_prompt, "run", instrument):
        model.prompt.wide.forward(True)
    logits = model.read(32)[-1]
    tables = torch.stack([ttnn.to_torch(ttnn.get_device_tensors(slot)[0]) for slot in slots])
    routes = tables[:, :, :6].long()
    assert routes.min() >= 0 and routes.max() < 128
    unions = [len(g.unique()) for g in routes]
    slices = [int(((torch.bincount(g.flatten(), minlength=128) + 31) // 32).sum()) for g in routes]
    return logits, unions, slices


def check(model, seed, trace_prompt):
    gen = DeviceGenerator(model, 16, 1048576)
    gen.allocate_cache(8208, 128)
    slots = [
        ttnn.to_device(host_tensor(model.mesh, torch.full((128, 16), -1, dtype=torch.int32)), model.mesh)
        for layer in model.layers
        if layer["mode"] == "MOE"
    ]
    table = torch.arange(1, 8193, dtype=torch.int32)
    golden = torch.load("/tmp/cascade-reference/long.pt", weights_only=True, mmap=True)["tokens"].int().flatten()
    gen.prepare_traces((1, 16), True)
    model._trace(1, True, sample=True)
    model._trace(16, True, sample=True)
    if trace_prompt:
        model.traces[("prompt_sampler",)] = model.sampler.capture_prompt(model.logits, model.ids, model.meta)
    base = model.prefill(golden[:128], 0, 0, table)
    print("Warm 128 argmax", int(base.argmax()))
    tests = [("golden", golden[:128])] + [
        (f"point_{i}", torch.tensor(prompt(128, seed + i), dtype=torch.int32)) for i in range(1, 6)
    ]

    for name, tokens in tests:
        times = []
        for _ in range(3):
            start = perf_counter()

            def profile(row):
                ttnn.synchronize_device(model.mesh)
                ready = perf_counter()
                logits = model.read(32)[row]
                read = perf_counter()
                token = model.sampler.sample_prompt(model.logits, model.ids, model.meta, row, 127, 1.0, 0.95, seed)
                done = perf_counter()
                times.append([1000 * (end - begin) for begin, end in [(start, ready), (ready, read), (read, done)]])
                return logits, token

            logits, token = model.prompt.prefill(tokens, 0, 0, table, readout=profile)
        torch.testing.assert_close(logits, model.prefill(tokens, 0, 0, table), atol=0, rtol=0)
        assert token.item() == oracle(logits, 1.0, 0.95, seed, 127), (name, token)
        start = perf_counter()
        direct = model.prompt.prefill(
            tokens,
            0,
            0,
            table,
            readout=lambda row: model.sampler.sample_prompt(
                model.logits, model.ids, model.meta, row, 127, 1.0, 0.95, seed
            ),
        )
        total = 1000 * (perf_counter() - start)
        assert direct.item() == token.item()
        instrumented, unions, slices = route_probe(model, slots, tokens, table)
        torch.testing.assert_close(logits, instrumented, atol=0, rtol=0)
        tt, read, sample = map(statistics.median, zip(*times, strict=True))
        print(
            json.dumps(
                dict(
                    name=name,
                    tt_ms=tt,
                    read_ms=read,
                    sample_ms=sample,
                    direct_ms=total,
                    union=statistics.mean(unions),
                    slices=statistics.mean(slices),
                    times=times,
                )
            ),
            flush=True,
        )
    lengths = (
        1,
        16,
        17,
        32,
        65,
        80,
        81,
        95,
        96,
        97,
        111,
        112,
        113,
        127,
        129,
        145,
        256,
        273,
        511,
        512,
        529,
        768,
        897,
        1024,
        1153,
    )
    for length in lengths:
        tokens = golden[:length]
        logits = model.prefill(tokens, 0, 0, table)

        def sample(row):
            assert row == (length - 1) % 32
            return model.sampler.sample_prompt(model.logits, model.ids, model.meta, row, length - 1, 0.0, 1.0, seed)

        direct = model.prompt.prefill(tokens, 0, 0, table, readout=sample)
        assert direct.item() == logits.argmax().item(), (length, direct, logits.argmax())
    assert (
        model.prompt.prefill(golden[:1024], 0, 0, table, save=18, save_at=1024, project=False, readout=lambda row: row)
        == 31
    )
    restored = model.prompt.prefill(golden[1024:length], 1024, 1, table, restore=18, readout=sample)
    assert restored.item() == direct.item()
    print(f"Prompt draw: restored snapshot matches cold, {len(lengths)} prompt lengths passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1798256473742405309)
    parser.add_argument("--trace-prompt", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=192000000,
    )
    try:
        model = Model(mesh, 16, 1048576, prefix_slots=128, bulk=True)
        try:
            check(model, args.seed, args.trace_prompt)
        finally:
            model.close()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
