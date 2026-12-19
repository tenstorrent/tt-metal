# SPDX-License-Identifier: Apache-2.0
"""CPU prefix scheduling tests with the same lane and sampler management as serving."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ...serving.prefix_sizing import replay
from ...serving.test_adapter import decode, prefill
from ..cache_size import same_trace
from ..test_generator import engine
from .cache import PrefixCache


class Tokens:
    """Mirrors request.all_token_ids, indexed and kept alive by the scheduler."""

    def __init__(self, ids):
        self.ids = ids.tolist()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, key):
        return self.ids[key]


class Bank:
    def __init__(self, backend, capacity):
        self.backend = backend
        self.capacity = capacity
        self.states = [None] * capacity

    def copy(self, lane, slot, *, save):
        if save:
            self.states[slot] = self.backend.state[lane]
        else:
            self.backend.state[lane] = self.states[slot]


def setup(capacity=2, *, retire=False):
    model, gen, runtime, backend = engine(4)
    gen.prefix = PrefixCache(Bank(backend, capacity), retire=retire)
    return model, gen.prefix, backend


class TestCache(unittest.TestCase):
    def test_inline_trace_boundaries(self):
        sizes = (128, 512, 1024, 2048, 4096)
        for n in range(1, 4097):
            before = n // 32 * 32
            chosen = next(size for size in sizes if size >= n)
            expected = before > 0 and n != before and before not in sizes
            self.assertEqual(same_trace(64, n + 64, before + 64, sizes), expected, (n, chosen))
            self.assertFalse(same_trace(65, n + 65, before + 64, sizes))
        self.assertFalse(same_trace(0, 4199, 4192, sizes))
        self.assertFalse(same_trace(0, 128, 96, sizes))

    def test_inline_snapshot(self):
        # Fake the separate writer destination. Hold the real lane's
        # final state and use only the stored prefix on the new lane.
        for tail in range(1, 32):
            model, cache, backend = setup()
            backend.inline_prefix = True
            backend.state.append(None)
            backend.prompt = SimpleNamespace(sizes=(128,))
            ordinary = backend.prefill

            def prefill_with_snapshot(data, chunks, starts, table, slots, final):
                if starts[0] == 0:
                    backend.state[4] = int((chunks[0][:64] + torch.arange(64)).sum()) % 32
                return ordinary(data, chunks, starts, table, slots, final)

            backend.prefill = prefill_with_snapshot
            table = torch.tensor([[3, 2, 1]])
            prompt = (torch.arange(64 + tail) * 2 + 3).reshape(1, -1)
            first = prefill(model, prompt, table, slots=[3]).clone()
            self.assertEqual(backend.prefills, [([3], [0], [64 + tail])])
            self.assertEqual(cache.latest[3], prompt[0, :64].int().numpy().tobytes())
            self.assertNotIn(4, cache.latest)
            model.release_request(3)
            ids = Tokens(prompt[0])
            self.assertEqual(cache.clip(ids, 64), 64)
            again = prefill(model, prompt, torch.tensor([[3, 2, 4]]), starts=[64], slots=[1])
            self.assertTrue(torch.equal(again, first))
            self.assertEqual(cache.reused, 64)

    def test_continuation_and_reused_lane(self):
        model, cache, backend = setup()
        table = torch.tensor([[3, 2, 1]])
        prompt = torch.arange(83).reshape(1, -1)
        first = prefill(model, prompt, table, slots=[3])
        self.assertEqual(backend.prefills, [([3], [0], [64]), ([3], [64], [19])])
        decode(model, first.argmax(-1), [83], table, remap=[3, 1, 2, 0])
        model.release_request(0)
        ids = Tokens(prompt[0])
        self.assertEqual(cache.clip(ids, 64), 64)
        self.assertEqual(cache.clip(ids, 32), 0)
        backend.prefills.clear()
        again = prefill(model, prompt, torch.tensor([[3, 2, 4]]), starts=[64], slots=[1])
        self.assertEqual(backend.prefills, [([1], [64], [19])])
        self.assertTrue(torch.equal(again, first))
        self.assertEqual(cache.reused, 64)
        self.assertEqual(cache.restores, 1)
        self.assertEqual(cache.clip(Tokens(prompt[0, :64]), 64), 0)
        self.assertEqual(cache.clip(Tokens(prompt[0] + 1), 64), 0)
        self.assertEqual(cache.clip(prompt[0].tolist(), 64), 0)

    def test_pin_eviction_and_duplicates(self):
        model, cache, backend = setup(1)
        key = torch.arange(36).reshape(1, -1)
        table = torch.tensor([[1, 2, 3]])
        initial = prefill(model, key, table)
        model.release_request(0)
        req = Tokens(key[0])
        second = Tokens(key[0])
        self.assertEqual(cache.clip(req, 32), 32)
        self.assertEqual(cache.clip(second, 32), 32)
        del req
        prefill(model, key + 3, torch.tensor([[4, 5, 6]]), slots=[2])
        self.assertEqual(cache.skipped, 1)
        self.assertEqual(cache.clip(Tokens(key[0] + 3), 32), 0)
        repeated = prefill(model, key.repeat(2, 1), torch.tensor([[1, 7, 0], [1, 8, 0]]), starts=[32, 32])
        self.assertTrue(torch.equal(repeated, initial.expand_as(repeated)))
        del second
        model.release_request(0)
        model.release_request(1)
        prefill(model, key + 7, table)
        self.assertEqual(cache.clip(Tokens(key[0]), 32), 0)
        self.assertEqual(cache.clip(Tokens(key[0] + 7), 32), 32)
        with self.assertRaises(RuntimeError):
            cache.restore(0, key[0, :32])

    def test_unique_retirement_waits_for_successful_copy(self):
        model, cache, _ = setup(1, retire=True)
        prompt = torch.arange(36)
        prefill(model, prompt[None], torch.tensor([[1, 2]]))
        model.release_request(0)
        req = Tokens(prompt)
        for _ in range(2):
            self.assertEqual(cache.clip(req, 32), 32)
        with patch.object(cache.store, "copy", side_effect=RuntimeError("submission failed")):
            with self.assertRaisesRegex(RuntimeError, "submission failed"):
                cache.restore(1, prompt[:32])
        self.assertIn(req, cache.pins)
        self.assertEqual(cache.retired, 0)
        cache.restore(1, prompt[:32])
        self.assertNotIn(req, cache.pins)
        self.assertEqual(cache.retired, 1)
        cache.save(1, prompt[:32] + 1)
        self.assertEqual(cache.skipped, 0)
        self.assertEqual(cache.clip(req, 32), 0)
        self.assertEqual(cache.clip(Tokens(prompt + 1), 32), 32)

    def test_cancelled_duplicate_retains_other_reader(self):
        model, cache, _ = setup(1, retire=True)
        prompt = torch.arange(36)
        prefill(model, prompt[None], torch.tensor([[1, 2]]))
        model.release_request(0)
        self.assertEqual(cache.clip(prompt.tolist(), 32), 0)
        a, b = Tokens(prompt), Tokens(prompt)
        for req in (a, b):
            self.assertEqual(cache.clip(req, 32), 32)
        del req, a
        self.assertEqual(cache.clip(b, 32), 32)
        cache.restore(1, prompt[:32])
        self.assertIn(b, cache.pins)
        self.assertEqual(cache.retired, 0)
        cache.save(1, prompt[:32] + 1)
        self.assertEqual(cache.skipped, 1)
        del b
        c = Tokens(prompt)
        self.assertEqual(cache.clip(c, 32), 32)
        cache.restore(2, prompt[:32])
        self.assertNotIn(c, cache.pins)
        self.assertEqual(cache.retired, 1)
        cache.save(2, prompt[:32] + 1)
        self.assertEqual(cache.skipped, 1)

    def test_snapshot_pressure(self):
        turns = [dict(prompt=list(range(n)), output=[1]) for n in (65, 129, 193, 257)]
        for n in (12, 16):
            baseline = replay(turns, n, n, generated=False, chunk=64, tail=False)
            self.assertGreater(baseline["skipped"], 0)
            row = replay(turns, n, n, generated=False, chunk=64, tail=False, retire=True)
            self.assertEqual(row["restored_per_user"], 64 + 128 + 192)
            self.assertEqual(row["retired"], n * 3)
            self.assertEqual(row["skipped"], 0)

    def test_ragged_continuation(self):
        model, cache, backend = setup()
        table = torch.tensor([[1, 2, 3]])
        prompt = torch.arange(81).reshape(1, -1)
        prefill(model, prompt, table, ends=[17], final=[False])
        prefill(model, prompt, table, starts=[17], ends=[64], final=[False])
        result = prefill(model, prompt, table, starts=[64])
        self.assertEqual(backend.prefills, [([0], [0], [17]), ([0], [17], [47]), ([0], [64], [17])])
        self.assertEqual(cache.restores, 0)
        cold, _, _ = setup()
        self.assertTrue(torch.equal(result, prefill(cold, prompt, table)))
