# SPDX-License-Identifier: Apache-2.0
"""Exact lookup for generated state, delayed host completion and eviction."""

import unittest

import torch

from ...serving.test_adapter import decode, prefill
from ..test_generator import engine
from .cache import PrefixCache
from .test_cache import Bank, Tokens


def setup(users=1, capacity=16, context=96):
    model, gen, runtime, backend = engine(users, context)
    cache = PrefixCache(Bank(backend, capacity), tail=True, generated=True)
    gen.prefix = cache
    return model, gen, cache, backend


class TestGenerated(unittest.TestCase):
    def test_aligned_tail(self):
        model, gen, cache, backend = setup(context=65536)
        ids = torch.arange(32768)
        table = torch.arange(1, 2049)[None]
        expected = prefill(model, ids[None], table)
        model.release_request(0)
        self.assertEqual(cache.boundary(32768, False), 32768)
        self.assertEqual(cache.boundary(32736, True), 32736)
        self.assertEqual(cache.boundary(32769, True), 32768)
        self.assertEqual(cache.boundary(32768, True), 32736)
        self.assertEqual(cache.clip(Tokens(ids), 32768), 32736)
        self.assertEqual(cache.clip(Tokens(ids + 1), 32768), 0)
        actual = prefill(model, ids[None], table, starts=[32736])
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(backend.prefills[-1], ([0], [32736], [32]))

    def test_pending_until_readback(self):
        model, gen, cache, backend = setup()
        ids = torch.arange(30)
        table = torch.tensor([[2, 3, 1]])
        first = prefill(model, ids[None], table).argmax(-1)
        output = decode(model, first, [30], table)
        delayed, _ = model.read_decode_output(output, True)
        third = decode(model, first, [-1], None, reload=False, blocking=True)
        prompt = torch.cat((model.cache[2].clone(), third.flatten()))
        self.assertEqual(cache.clip(Tokens(prompt), 32), 0)
        self.assertFalse(cache.slots)
        state = backend.state[0]
        second = model.process_decode_output_host(delayed, is_tokens=True)
        self.assertEqual(second.item(), prompt[31])
        model.release_request(0)
        self.assertEqual(cache.clip(Tokens(prompt), 0), 0)
        self.assertEqual(cache.clip(Tokens(prompt), 32), 32)
        self.assertEqual(cache.generated_saved, 1)
        changed = prompt.clone()
        changed[31] += 1
        self.assertEqual(cache.clip(Tokens(changed), 32), 0)
        expected = (state + int(prompt[32]) + 32) % 32
        self.assertEqual(prefill(model, prompt[None], table, starts=[32]).argmax(-1).item(), expected)

    def test_preemption_and_late_completion(self):
        model, gen, cache, backend = setup(capacity=1)
        ids = torch.arange(30)
        table = torch.tensor([[1, 2, 3]])
        first = prefill(model, ids[None], table).argmax(-1)
        out = decode(model, first, [30], table)
        delayed, _ = model.read_decode_output(out, True)
        third = decode(model, first, [-1], None, reload=False, blocking=True)
        stale = torch.cat((model.cache[1].clone(), third.flatten()))
        model.release_request(0)
        self.assertEqual(cache.deferred_dropped, 1)
        self.assertEqual(len(cache.free), 1)
        first = prefill(model, (ids + 10)[None], table).argmax(-1)
        model.process_decode_output_host(delayed, is_tokens=True)
        second = decode(model, first, [30], table, blocking=True)
        # A host-forced reload supersedes the previous sampled ID.
        known = second + 1
        host = decode(model, known, [31], table, host=True, blocking=True)
        prompt = torch.cat((model.cache[1], host.argmax(-1).flatten()))
        model.release_request(0)
        self.assertEqual(cache.clip(Tokens(stale), 32), 0)
        self.assertEqual(cache.clip(Tokens(prompt), 32), 32)
        self.assertEqual(prompt[31], known.item())
        self.assertEqual(cache.generated_saved, 1)

    def test_remap_and_slot_pressure(self):
        model, gen, cache, backend = setup(users=4, capacity=4)
        ids = torch.arange(4 * 31).view(4, 31)
        table = torch.arange(1, 13).view(4, 3)
        first = prefill(model, ids, table).argmax(-1)
        order = [2, 0, 3, 1]
        sampled = decode(model, first[order], [31] * 4, table[order], remap=order, blocking=True)
        owners = []
        for row, lane in enumerate(order):
            prompt = torch.cat((ids[lane], first[lane], sampled[row]))
            owner = Tokens(prompt)
            owners.append(owner)
            self.assertEqual(cache.clip(owner, 32), 32)
            self.assertEqual(backend.state[lane], cache.store.states[cache.pins[owner]])
            model.release_request(row)
        self.assertEqual(len(cache.free), 0)
        prefill(model, (ids + 500)[:1], table[:1])
        decode(model, first[:1], [31], table[:1], blocking=True)
        self.assertEqual(cache.skipped, 1)
        model.release_request(0)
        self.assertEqual(cache.clip(Tokens(ids[0] + 500), 0), 0)
        for req in owners:
            self.assertEqual(cache.clip(req, 32), 32)

    def test_one_rolling_generated_slot(self):
        model, gen, cache, backend = setup(capacity=2, context=160)
        ids = torch.arange(61)
        table = torch.arange(1, 6)[None]
        token = prefill(model, ids[None], table).argmax(-1)
        for pos in range(61, 129):
            token = decode(model, token, [pos], table, host=True, blocking=True).argmax(-1)
        model.release_request(0)
        history = Tokens(model.cache[1:].flatten()[:129])
        self.assertEqual(len(cache.slots), 2)
        self.assertEqual(cache.clip(history, 128), 128)
        self.assertEqual(cache.clip(history, 96), 32)
        self.assertEqual(cache.generated_saved, 3)
        self.assertEqual(cache.skipped, 0)

    def test_independent_waiting_request_and_rolling_page_in_one_slot_per_user(self):
        model, gen, cache, backend = setup(users=2, capacity=2, context=128)
        ids = torch.arange(2 * 95).reshape(2, 95)
        table = torch.arange(1, 9).reshape(2, 4)
        prefill(model, ids[:, :50], table)
        model.release_request(0)
        model.release_request(1)
        owners = [Tokens(row) for row in ids]
        self.assertEqual([cache.clip(owner, 32) for owner in owners], [32, 32])
        # The second request restores first. Keep the first pin while
        # waiting for pages, even as the second user writes two snapshots.
        token = prefill(model, ids[1:], table[1:], starts=[32]).argmax(-1)
        self.assertIn(owners[0], cache.pins)
        self.assertNotIn(owners[1], cache.pins)
        expected = decode(model, token, [95], table[1:], blocking=True)
        model.release_request(0)
        continuation = torch.cat((ids[1], token.flatten(), expected.flatten()))
        self.assertEqual(cache.clip(Tokens(continuation), 96), 96)
        prefill(model, ids[:1], table[:1], starts=[32])
        self.assertEqual(cache.clip(Tokens(continuation), 96), 96)
        self.assertEqual(cache.clip(owners[0], 64), 64)
        self.assertEqual(cache.skipped, 0)

    def test_shared_slot_keeps_all_readers(self):
        model, gen, cache, backend = setup(capacity=1)
        ids = torch.arange(76)
        table = torch.tensor([[1, 3, 2]])
        prefill(model, ids[None, :50], table)
        model.release_request(0)
        first = Tokens(ids)
        second = Tokens(ids)
        self.assertEqual(cache.clip(first, 32), 32)
        self.assertEqual(cache.clip(second, 32), 32)
        expected = prefill(model, ids[None], table, starts=[32])
        model.release_request(0)
        self.assertEqual(len(cache.pins), 2)
        self.assertEqual(cache.skipped, 1)
        del first
        result = prefill(model, ids[None], table, starts=[32])
        self.assertTrue(torch.equal(expected, result))
        self.assertEqual(len(cache.pins), 0)
        self.assertEqual(cache.clip(second, 64), 64)
        self.assertEqual(cache.skipped, 1)

    def test_superseded_anchor_is_cheapest_victim(self):
        _, _, cache, _ = setup(users=2, capacity=3, context=128)
        ids = torch.arange(2 * 100).reshape(2, 100)
        for lane in (0, 1):
            cache.save(lane, ids[lane, :32])
            cache.begin(lane, ids[lane, :63])
        cache.consume(0, 63, int(ids[0, 63]), False)
        # Touch the older anchor so ordinary LRU would evict user 1.
        self.assertEqual(cache.clip(Tokens(ids[0]), 32), 32)
        cache.consume(1, 63, int(ids[1, 63]), False)
        for lane in (0, 1):
            self.assertEqual(cache.clip(Tokens(ids[lane]), 64), 64)
        self.assertEqual(cache.clip(Tokens(ids[0]), 32), 0)
        self.assertEqual(cache.clip(Tokens(ids[1]), 32), 32)
        self.assertEqual(cache.skipped, 0)
