# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare counted tails with the original sequence of shorter prefill traces."""

import argparse
import os
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import torch

import ttnn

from .generator import DeviceGenerator
from .model import Model
from .prefix import PromptCache
from .test_packed import exact, states


def test(mesh, *, save_logits=None, compare_logits=None, long_prefix=0):
    data = torch.load("/tmp/cascade-reference/bench-context.pt", mmap=True, weights_only=True)
    rows = (data["tokens"] if isinstance(data, dict) else data).flatten().int()
    if not (0 <= long_prefix <= min(len(rows) - 10240, 1048576 - 2048)) or long_prefix % 1024:
        raise ValueError("Long prefix must be a multiple of 1024 with room for the continuation and poisoned rows")
    num_pages = max(24, long_prefix // 128 + 16)
    m = Model(mesh, 16, 1048576, prefix_slots=2)
    try:
        g = DeviceGenerator(m, 16, 1048576)
        g.prefix = PromptCache(16, 2)
        g.allocate_cache(num_pages, 128)
        p = m.prompt
        groups = (p.bulk, *p.intermediate)
        limits = tuple(group.tail_min for group in groups)
        assert len(groups) == 3 and all(limits), "Set CASCADE_LONG_TAILS=1 before launching"

        def configure(counted):
            for group, minimum in zip(groups, limits, strict=True):
                group.tail_min = minimum if counted else None

        # Build a separate control without the dynamic kernel defines.
        # Warm both sets of programs before capturing either one.
        fixed = os.getenv("CASCADE_FIXED_PEAK", "1")
        unity = int(os.getenv("CASCADE_UNITY", "0"))
        control_env = dict(CASCADE_LONG_TAILS="0", CASCADE_FIXED_PEAK="0", CASCADE_UNITY="2" if unity else "0")
        print("Fixed peak", fixed, "unity", unity, "static control", control_env, flush=True)
        m.warmup(1, sample=True)
        configure(False)
        with patch.dict(os.environ, control_env):
            p.warmup()
        configure(True)
        g.prepare_traces((1,), True)
        configure(False)
        with patch.dict(os.environ, control_env):
            for group in groups:
                for head in (False, True):
                    key = (group.length, head)
                    trace = m.traces.pop(key)
                    m.traces["static", *key] = group.trace(head)
                    m.traces[key] = trace
        configure(True)
        m._trace(1, True)
        m.traces[("prompt_sampler",)] = m.sampler.capture_prompt(m.logits, m.ids, m.meta)
        if g.packed:
            # Packed clients must still see their own last row and must
            # not inherit the dynamic trace's shared metadata.
            slots = [3, 9, 12]
            pages = torch.tensor([[3, 4], [22, 23], [17, 18]], dtype=torch.int32)
            histories = rows[: 3 * 128].reshape(3, 128)

            def batch():
                return g.prefill(
                    histories.unbind(), [0] * 3, slots, pages, histories=histories, original_lens=[128] * 3
                )

            packed = g.packed
            g.packed = {}
            expected = batch()
            g.packed = packed
            actual = batch()
            exact(actual, expected, "three independent prompt rows")
            if 3 in g.pack_padding:
                assert packed[4].active == 3
            print("Packed and serial prefill exact", actual.numel(), flush=True)

        table = torch.randperm(num_pages - 1, generator=torch.Generator().manual_seed(8003)).int() + 1
        p.prefill(rows[:128], 0, 6, table, save=18, save_at=128)

        def select(counted):
            if bool(p.bulk.tail_min) == bool(counted):
                return
            configure(counted)
            for group in groups:
                for head in (False, True):
                    key = (group.length, head)
                    other = ("static", *key)
                    m.traces[key], m.traces[other] = m.traces[other], m.traces[key]

        outputs = {}

        def compare(pos, length, *, check_state=False):
            end = pos + length
            boundary = (end - 1) // 128 * 128
            restore = 18 if pos else 0
            sample_seed = (1 << 58) + 19 * end
            active = rows[pos:end]
            poison = rows[8192 + pos : 8192 + end]

            def prefill(tokens, readout=None):
                return p.prefill(tokens, pos, 11, table, restore=restore, save=19, save_at=boundary, readout=readout)

            def draw(index):
                assert index == (length - 1) % 32
                return m.sampler.sample_prompt(m.logits, m.ids, m.meta, index, end - 1, 1.0, 0.95, sample_seed)

            def chain(tokens):
                logits = [prefill(tokens)]
                for i in range(end, end + 3):
                    logits.append(m.decode(rows[i : i + 1], torch.tensor([i]), [11], table.view(1, -1))[0])
                return torch.stack(logits)

            select(False)
            expected = chain(active)
            cache = dict(states(m)) if check_state else {}
            assert torch.isfinite(expected).all()
            assert not torch.equal(chain(poison), expected)
            select(True)
            actual = chain(active)
            exact(actual, expected, "prefill and decode")
            if save_logits or compare_logits:
                outputs[pos, length] = actual.clone()
            checked = 0
            if check_state:
                for name, tensor in states(m):
                    exact(tensor, cache.pop(name), name)
                    checked += tensor.numel()
                assert not cache
            # Restore into a separate live slot, after overwriting the
            # active convolution and SSD state with three decode steps.
            restored = p.prefill(rows[boundary:end], boundary, 1, table, restore=19)
            exact(restored, expected[0], "snapshot at last full page")

            times = [[], []]
            sample = None
            for rep in range(3):
                for counted in (rep % 2, 1 - rep % 2):
                    select(counted)
                    begin = time.perf_counter()
                    got = prefill(active, draw)
                    times[counted].append(1e3 * (time.perf_counter() - begin))
                    if sample is None:
                        sample = got.clone()
                    exact(got, sample, "fixed seed")
            before, after = map(statistics.median, times)
            print(
                "multitail",
                pos,
                length,
                "exact logits",
                expected.numel() + restored.numel(),
                "cache bytes",
                checked,
                "ms",
                round(before, 3),
                round(after, 3),
                "gain",
                round(before - after, 3),
                flush=True,
            )

        for n in (
            161,
            162,
            191,
            192,
            225,
            255,
            256,
            289,
            321,
            384,
            417,
            448,
            511,
            512,
            641,
            673,
            767,
            768,
            833,
            896,
            929,
            992,
            1023,
            1024,
            1185,
        ):
            compare(128, n, check_state=n in (161, 289, 641, 1023))
        for n in (161, 255, 289, 511, 641, 1023):
            compare(0, n)
        # Long cold prompts predominantly issue full headless blocks.
        # Expose any overhead of the counted control path itself.
        trials = [[], []]
        control = []
        for r in range(8):
            for counted in (r % 2, 1 - r % 2):
                select(counted)
                tokens = rows[1024 * r : 1024 * (r + 1)]
                ttnn.synchronize_device(m.mesh)
                start = time.perf_counter()
                index = p.prefill(tokens, 0, 5, table, readout=lambda i: i, project=False)
                ttnn.synchronize_device(m.mesh)
                trials[counted].append(1e3 * (time.perf_counter() - start))
                assert index == 31
                result = m.decode(
                    rows[1024 * (r + 1) : 1024 * (r + 1) + 1], torch.tensor([1024]), [5], table.view(1, -1)
                )[0]
                if len(control) == r:
                    control.append(result)
                else:
                    exact(result, control[r], "headless continuation")
        print("headless T1024", [statistics.mean(a) for a in trials], trials, flush=True)
        if long_prefix:
            # Exercise multiple updates on all twelve page stripes, and
            # at 16K or longer also traverse the 96-leaf decode tree twice.
            def prime(counted):
                select(counted)
                start = time.perf_counter()
                logits = p.prefill(rows[:long_prefix], 0, 6, table, save=18, save_at=long_prefix)
                print(
                    "Long prefix",
                    long_prefix,
                    "counted",
                    counted,
                    "elapsed",
                    time.perf_counter() - start,
                    flush=True,
                )
                return logits

            baseline = prime(False)
            assert torch.isfinite(baseline).all()
            cache = dict(states(m))
            exact(prime(True), baseline, "long prefix")
            size = 0
            for key, tensor in states(m):
                exact(tensor, cache.pop(key), key)
                size += tensor.numel()
            assert not cache
            print("Long prefix logits and full cache exact", size, flush=True)
            for length in (255, 511, 1023):
                compare(long_prefix, length, check_state=length == 1023)

        if save_logits:
            with save_logits.open("xb") as stream:
                torch.save(outputs, stream)
        if compare_logits:
            # Arithmetic drift across two different builds is a diagnostic.
            # Each build must independently satisfy all bitwise checks above.
            baseline = torch.load(compare_logits, weights_only=True, map_location="cpu")
            assert baseline.keys() == outputs.keys()
            for name, indexes in (("prefill", slice(0, 1)), ("decode", slice(1, 4))):
                old = torch.cat([baseline[k][indexes] for k in outputs]).double()
                new = torch.cat([outputs[k][indexes] for k in outputs]).double()
                assert old.shape == new.shape
                lp, lq = old.log_softmax(-1), new.log_softmax(-1)
                kl = (lp.exp() * (lp - lq)).sum(-1)
                assert torch.isfinite(kl).all()
                print(
                    "Cross-build",
                    name,
                    "positions",
                    len(kl),
                    "exact rows",
                    int((old == new).all(-1).sum()),
                    "top-1 matches",
                    int((old.argmax(-1) == new.argmax(-1)).sum()),
                    "KL mean/p95/max",
                    float(kl.mean()),
                    float(kl.quantile(0.95)),
                    float(kl.max()),
                    flush=True,
                )
    finally:
        m.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save-logits", type=Path)
    mode.add_argument("--compare-logits", type=Path)
    parser.add_argument(
        "--long-prefix",
        type=int,
        default=0,
        help="Also prime this many tokens before tail checks",
    )
    options = parser.parse_args()
    torch.set_num_threads(3)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    device = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=256000000,
    )
    try:
        test(
            device,
            save_logits=options.save_logits,
            compare_logits=options.compare_logits,
            long_prefix=options.long_prefix,
        )
    finally:
        ttnn.close_mesh_device(device)
