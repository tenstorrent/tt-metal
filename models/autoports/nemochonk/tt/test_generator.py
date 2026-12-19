# SPDX-License-Identifier: Apache-2.0
"""CPU orchestration tests. No TT import or board access."""

import unittest
from types import SimpleNamespace

import torch

from ..serving.adapter import NemoChonkForCausalLM
from ..serving.sampler.reference import VOCAB, pick
from ..serving.test_adapter import decode, prefill
from .generator import Generator
from .packed import Packed


class _Runtime:
    def __init__(self):
        self.writes = []
        self.logit_reads = []
        self.first_draws = []
        self.traces = set()

    def zeros(self, rows, width, *, unsigned=False):
        return torch.zeros(rows, width, dtype=torch.int32)

    def put(self, dst, data):
        self.writes.append(dst)
        dst.copy_(data)

    def set_policy(self, packed):
        self.policy = packed.copy()
        self.writes.append(self.policy)

    def token_view(self, tokens):
        return tokens

    def bind_sample(self, logits, tokens, positions, batch, *, policy=None):
        def sample():
            if policy is not None:
                assert batch == 1
                words = policy.numpy().view("uint32").reshape(16, 4).copy()
                self.first_draws.append((words, int(positions[0, 0])))
                tokens[0, :1] = pick(logits[:, 0], words, positions[0, :1])[:1]
                positions[0, 0] += 1
                return
            active = positions[0, :batch] >= 0
            tokens[0, :batch][active] = logits[active, 0, :32].argmax(-1).int()
            positions[0, :batch][active] += 1

        return sample

    def capture(self, op):
        self.traces.add(op)
        return op

    def replay(self, trace):
        assert trace in self.traces
        trace()

    def release(self, trace):
        self.traces.remove(trace)

    def sync(self):
        pass

    def read(self, data, *, tokens, asynchronous):
        if not tokens:
            self.logit_reads.append(asynchronous)
        return data.clone(), [object()] if asynchronous else []

    def to_host(self, data, *, tokens, count):
        return data[0, :count].long().view(count, 1) if tokens else data[:count]


class _Model:
    def __init__(self, capacity):
        self.state = [0] * capacity
        self.prefills = []
        self.logits = torch.zeros(1, 1, VOCAB)
        self.calls = 0
        self.prefill_captured = False

    def allocate_kv_cache(self, pages, block_size):
        return torch.full((pages, block_size), -1)

    def warmup_prefill(self, cache):
        self.state[0] = -1

    def capture_prefill(self):
        assert self.calls > 0
        self.prefill_captured = True

    def reset(self, cache):
        self.state[:] = [0] * len(self.state)
        cache.fill_(-1)

    def _consume(self, slot, tokens, position, table, cache):
        positions = torch.arange(position, position + len(tokens))
        pages = table[positions // 32]
        assert (pages > 0).all() and (pages < len(cache)).all()
        cache[pages, positions % 32] = tokens.long()
        self.state[slot] = (self.state[slot] + int(tokens.sum()) + int(positions.sum())) % 32
        return self.state[slot]

    def prefill(self, cache, chunks, starts, page_table, slots, final):
        self.prefills.append((slots, starts, list(map(len, chunks))))
        assert page_table.shape == (len(slots), self.width)
        assert len(slots) == len(chunks) == len(starts) == len(final) == 1
        logits = self.logits.zero_()
        for i, (slot, chunk, start) in enumerate(zip(slots, chunks, starts)):
            if start == 0:
                self.state[slot] = 0
            logits[i, 0, self._consume(slot, chunk, start, page_table[i], cache)] = 1
        return logits if any(final) else None

    def bind_decode(self, cache, tokens, positions, table, state_ids, batch):
        assert not self.prefill_captured
        logits = torch.zeros(batch, 1, VOCAB)

        def run():
            self.calls += 1
            logits.zero_()
            for i in range(batch):
                p = int(positions[0, i])
                if p >= 0:
                    lane = int(state_ids[0, i])
                    j = self._consume(lane, tokens[0, i : i + 1], p, table[i], cache)
                    logits[i, 0, j] = 1

        return run, logits


def engine(n, context=96, *, first=False):
    runtime = _Runtime()
    backend = _Model(n)
    gen = Generator(
        mesh_device=None, model_path=None, max_batch_size=n, max_seq_len=context, model=backend, runtime=runtime
    )
    backend.width = gen.width
    pages = (context + 31) // 32
    model = NemoChonkForCausalLM(gen, n, VOCAB)
    cache = model.allocate_kv_cache((pages * n + 1, 1, 32, 256), torch.bfloat16, 72)
    model.model_capabilities = dict(model.model_capabilities, device_prefill_min_p=first)
    model.warmup_model_prefill(cache, first, False)
    for capture in (False, True):
        model.warmup_model_decode(cache, n, pages, True, capture)
    runtime.writes.clear()
    assert backend.prefill_captured
    assert not any(backend.state) and (cache == -1).all()
    return model, gen, runtime, backend


class GeneratorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_first_tokens_are_final_only_and_invariant(self):
        from unittest.mock import patch

        prompt = torch.arange(24).reshape(3, 8)
        user_seeds = [2**60 + 1, 123, 456]

        def run(order, final):
            model, gen, runtime, _ = engine(4, first=True)
            policy_before = gen.policy.copy()
            params = SimpleNamespace(
                seed=[user_seeds[i] if f else None for i, f in zip(order, final)],
                min_p=[[0.005, 0.2, 0.5][i] for i in order],
                temperature=[1.0] * len(order),
                top_k=[int(VOCAB)] * len(order),
                top_p=[1.0] * len(order),
            )

            def request(starts, ends, mask, sampling):
                n = len(order)
                return model.prefill_forward(
                    tokens=prompt[order],
                    start_pos=[starts] * n,
                    prompt_lens=[ends] * n,
                    prefill_sampling_mask=mask,
                    page_table=torch.tensor([[i + 1] for i in order]),
                    kv_cache=model.cache,
                    empty_slots=list(reversed(range(n))),
                    sampling_params=sampling,
                    enable_trace=False,
                )

            with patch("secrets.randbits", side_effect=AssertionError("unneeded RNG draw")):
                seen = request(0, 3, [False] * len(order), params)
                self.assertEqual(seen.tolist(), [[0]] * len(order))
                self.assertEqual(runtime.first_draws, [])
                out = request(3, 8, final, params)
            self.assertEqual(runtime.logit_reads, [])
            self.assertTrue((gen.policy == policy_before).all())
            self.assertEqual(out.shape, (len(order), 1))
            self.assertEqual([pos for _, pos in runtime.first_draws], [7] * sum(final))
            self.assertEqual(
                [int(words[0, 0]) for words, _ in runtime.first_draws],
                [user_seeds[i] & 0xFFFFFFFF for i, f in zip(order, final) if f],
            )
            return out.flatten().tolist()

        batched = run([0, 1, 2], [True, False, True])
        self.assertEqual(batched[1], 0)
        self.assertEqual([batched[2], batched[0]], run([2, 0], [True, True]))
        self.assertEqual([batched[0]], run([0], [True]))

    def test_first_token_host_fallback(self):
        model, gen, runtime, _ = engine(2, first=True)
        output = prefill(model, torch.arange(8)[None], torch.tensor([[1]]))
        self.assertEqual(output.shape, (1, 1, VOCAB))
        self.assertEqual(runtime.first_draws, [])
        self.assertEqual(runtime.logit_reads, [False])
        with self.assertRaisesRegex(ValueError, "per-row min_p"):
            gen.prefill(
                [torch.arange(8)],
                [0],
                torch.tensor([[1]]),
                [0],
                model.cache,
                [True],
                sampling=SimpleNamespace(min_p=None),
            )

    def test_decode_time_padding(self):
        from io import StringIO

        from ..serving.decode_clock import observe

        model, gen, runtime, backend = engine(4)
        stamp = model.decode_clock = StringIO()
        table = torch.tensor([[3, 0, 0]])
        first = prefill(model, torch.arange(31).reshape(1, -1), table, slots=[3]).argmax(-1)
        output = decode(model, first, [31], table, remap=[3, 1, 2, 0])
        origin = output.clock[1]
        data = output.data.flatten()
        expected = data[:1].clone()
        data[24:30] = torch.tensor([0x4E454D4F, -2, 1, 1, 5, -6])
        handles, events = model.read_decode_output(output, True)
        self.assertEqual(len(events), 1)
        data.zero_()
        got = model.process_decode_output_host(handles, True)
        self.assertEqual(got.shape, (1, 1))
        self.assertEqual(got.item(), expected.item())
        self.assertEqual(stamp.getvalue(), f"{origin} 1 4294967294 5\n")
        for word in range(24, 30):
            broken = handles.data.clone().flatten()
            broken[word] ^= 1
            with self.assertRaises(ValueError):
                observe(stamp, origin, 1, broken)
        with self.assertRaises(ValueError):
            observe(stamp, origin, 2, handles.data)
        for batch in (1, 2, 4, 8, 16):
            words = handles.data.clone().flatten()
            words[26] = batch
            observe(stamp, origin, batch, words)
            if batch > 2:
                observe(stamp, origin, batch - 1, words)

    def test_trace_ownership_and_page_only(self):
        model, gen, runtime, backend = engine(4)
        table = torch.tensor([[3, 0, 0]])
        prompt = torch.arange(31).reshape(1, -1)
        first = prefill(model, prompt, table, slots=[3]).argmax(-1)
        out = decode(model, first, [31], table, remap=[3, 1, 2, 0], seed=2**60 + 17)
        self.assertEqual(runtime.policy[0, :2].tolist(), [17, 2**28])
        pending, events = model.read_decode_output(out, True)
        self.assertEqual(len(events), 1)
        runtime.writes.clear()
        table[0, 1] = 6
        second = decode(model, first * 0 - 1, [-1], table, reload=False, page=True, blocking=True)
        self.assertEqual(len(runtime.writes), 1)
        self.assertIs(runtime.writes[0], gen.bindings[1].table)
        previous = model.process_decode_output_host(pending, is_tokens=True)
        self.assertEqual(previous.item(), model.cache[6, 0])
        runtime.writes.clear()
        decode(model, first, [-1], None, reload=False, blocking=True)
        self.assertFalse(runtime.writes)
        self.assertEqual(second.item(), model.cache[6, 1])
        self.assertEqual(gen.ends[3], 34)
        self.assertEqual(gen.positions[0, 0], 34)
        self.assertEqual(backend.calls, 6)
        self.assertEqual(len(runtime.traces), 6)
        model.release_persistent_capture()
        model.release_persistent_capture()
        self.assertFalse(runtime.traces)

    def test_two_live_rows_after_compaction(self):
        for n in (2, 3, 4, 8, 16):
            model, gen, runtime, backend = engine(n)
            self.assertIn(2, model.tt_supported_decode_batch_sizes)
            table = torch.arange(1, n * 3 + 1).view(n, 3)
            slots = [n - 1, 0]
            live = table[slots]
            outputs = prefill(model, torch.arange(8).reshape(2, 4), live, slots=slots)
            result = decode(model, outputs.argmax(-1), [4, 4], live, remap=slots + list(range(1, n - 1)), blocking=True)
            self.assertEqual(gen.active, tuple(slots))
            self.assertEqual(gen.bindings[2].batch, 2)
            decode(model, result, [-1, -1], None, reload=False, blocking=True)
            self.assertEqual(gen.ends, [6] + [0] * (n - 2) + [6])
            self.assertTrue(torch.equal(result[:, 0], model.cache[live[:, 0], 5]))
            model.release_request(1)
            decode(model, result[:1], [6], live[:1], blocking=True)
            self.assertEqual(gen.active, (n - 1,))
            self.assertEqual(gen.ends, [0] * (n - 1) + [7])
            model.release_persistent_capture()
            self.assertFalse(runtime.traces)

    def test_late_release_after_compaction(self):
        model, gen, runtime, backend = engine(16)
        table = torch.arange(1, 49).view(16, 3)
        first = prefill(model, torch.arange(16).view(16, 1), table).argmax(-1)
        second = decode(model, first, [1] * 16, table, blocking=True)
        order = [15, *range(1, 15), 0]
        third = decode(model, second[order], [2] * 15 + [-1], table[order], remap=order, blocking=True)
        self.assertEqual(gen.active, tuple(order[:-1]))
        # Scheduler reports the finished request one step after the gather.
        model.release_request(15)
        runtime.writes.clear()
        decode(model, third, [-1] * 16, None, reload=False, blocking=True)
        self.assertFalse(runtime.writes)
        self.assertEqual(gen.ends, [0] + [4] * 15)
        self.assertTrue(torch.equal(model.cache[table[order[:-1], 0], 3], third[:-1, 0]))
        model.release_request(1)
        with self.assertRaisesRegex(ValueError, "input reload"):
            decode(model, third, [-1] * 16, None, reload=False, blocking=True)

    def test_million_page_lut(self):
        from unittest.mock import patch

        from .page_order import LAYOUTS, cold_table, index_pages

        linear = torch.arange(1, 32769, dtype=torch.int32)[None]
        warm = linear.clone()
        warm[:, :5] = warm[:, :5].flip(1)
        random = (1 + torch.randperm(32768, generator=torch.Generator().manual_seed(173), dtype=torch.int32))[None]
        self.assertTrue(torch.equal(linear, cold_table(32769, linear=True)))
        self.assertTrue(torch.equal(random, cold_table(32769)))
        for order in LAYOUTS:
            with self.subTest(order=order), patch.dict("os.environ", NEMO_PAGE_ORDER=order):
                model, gen, _, _ = engine(1, 1048576)
                self.assertEqual(gen.page_order, order)
                lookup = index_pages(order, 32769).int()
                self.assertEqual(lookup[0].item(), 0)
                self.assertEqual(lookup[-1].item(), 32768)
                for scheduler in (linear, warm, warm.flip(1), random, random[:, ::2]):
                    saved = scheduler.clone()
                    actual = gen._table(scheduler, 1, 1)
                    self.assertTrue(torch.equal(saved, scheduler))
                    self.assertTrue(torch.equal(actual[:, : saved.size(1)], lookup[saved]))
                    self.assertFalse(actual[:, saved.size(1) :].any())
                    self.assertEqual(actual.dtype, torch.int32)
                # Reallocate a returned page to another request. No stale
                # logical-to-physical assignment may outlive the arena.
                for k in range(2):
                    row = torch.tensor([[257, 0]])
                    prompt = (torch.arange(31) + k * 32).reshape(1, -1)
                    prefill(model, prompt, row)
                    self.assertTrue(torch.equal(model.cache[lookup[257], :31], prompt[0]))
                    self.assertTrue((model.cache[0] == -1).all())
                    model.release_request(0)
                model.release_persistent_capture()

    def test_xor_resident_page_upload(self):
        from unittest.mock import patch

        with patch.dict("os.environ", NEMO_PAGE_ORDER="xor"):
            model, gen, runtime, _ = engine(1, 1048576)
        a, b = 257, 32767
        pa, pb = a ^ (a >> 7), b ^ (b >> 7)
        table = torch.tensor([[a, 0]], dtype=torch.int32)
        first = prefill(model, torch.arange(31)[None], table).argmax(-1)
        second = decode(model, first, [31], table, blocking=True)
        self.assertEqual(model.cache[pa, 31].item(), first.item())
        runtime.writes.clear()
        table[0, 1] = b
        third = decode(model, second, [-1], table, reload=False, page=True, blocking=True)
        bound = gen.bindings[1].table
        self.assertEqual(len(runtime.writes), 1)
        self.assertIs(runtime.writes[0], bound)
        self.assertEqual(bound[0, :2].tolist(), [pa, pb])
        self.assertEqual(model.cache[pb, 0].item(), second.item())
        runtime.writes.clear()
        before = bound.clone()
        with patch.object(gen, "_table", side_effect=AssertionError("Unexpected reload")):
            decode(model, third, [-1], table, reload=False, blocking=True)
        self.assertTrue(torch.equal(bound, before))
        self.assertEqual(table.tolist(), [[a, b]])
        self.assertFalse(runtime.writes)
        self.assertEqual(model.cache[pb, 1].item(), third.item())
        for bad in (-1, 32769):
            with self.assertRaises(IndexError):
                gen._table(torch.tensor([[bad]]), 1, 1)
        model.release_persistent_capture()

    def test_last_page_at_full_context(self):
        limit = 1048576
        model, gen, runtime, backend = engine(1, limit)
        self.assertEqual(gen.width, 32768)
        table = (1 + torch.randperm(32768, generator=torch.Generator().manual_seed(17), dtype=torch.int32))[None]
        prompt = torch.arange(limit - 2).remainder_(VOCAB)
        for start in range(0, len(prompt), 2048):
            end = min(start + 2048, len(prompt))
            final = end == len(prompt)
            out = prefill(model, prompt[None, :end], table, starts=[start], final=[final])
            if not final:
                self.assertFalse(out.any())
        self.assertEqual(len(backend.prefills), 512)
        self.assertEqual(gen.ends, [limit - 2])
        first = out.argmax(-1)
        second = decode(model, first, [limit - 2], table, temperature=1.0, seed=2**60 + 7, blocking=True)
        decode(model, second, [-1], None, reload=False, blocking=True)
        self.assertEqual(gen.ends, [limit])
        self.assertEqual(gen.positions[0, 0].item(), limit)
        self.assertEqual(runtime.policy[0, :2].tolist(), [7, 2**28])
        expected = torch.cat((prompt, first.flatten(), second.flatten()))
        self.assertTrue(torch.equal(model.cache[table[0]].flatten(), expected))
        self.assertTrue((model.cache[0] == -1).all())
        calls = backend.calls
        with self.assertRaisesRegex(ValueError, "configured context"):
            decode(model, second, [-1], None, reload=False, blocking=True)
        with self.assertRaisesRegex(ValueError, "Decode at"):
            decode(model, second, [limit], table, blocking=True)
        self.assertEqual(backend.calls, calls)

    def test_partial_capacity_and_lanes(self):
        model, gen, runtime, backend = engine(3)
        table = torch.tensor([[2, 6, 3], [5, 4, 7], [1, 8, 9]])
        seq = torch.arange(3 * 70).reshape(3, 70)
        slots = [2, 0, 1]
        prefill(model, seq, table, slots=slots, ends=[31, 34, 15], final=[False] * 3)
        out = prefill(model, seq, table, starts=[31, 34, 15], ends=[33, 67, 19], slots=slots, final=[True, True, False])
        self.assertFalse(out[2].any())
        self.assertEqual(backend.prefills[-3:], [([2], [31], [2]), ([0], [34], [33]), ([1], [15], [4])])
        self.assertEqual(runtime.logit_reads, [True, False])
        self.assertEqual(out[:2].argmax(-1).flatten().tolist(), [backend.state[2], backend.state[0]])
        history = backend.state[1]
        logits = decode(model, out.argmax(-1), [33, 67, -1], table, remap=slots, host=True, blocking=True)
        self.assertEqual(logits.shape, (3, 1, VOCAB))
        self.assertEqual(gen.bindings[4].batch, 4)
        self.assertEqual(backend.state[1], history)
        self.assertEqual(gen.lanes, slots)
        self.assertEqual(gen.ends, [68, 19, 34])
        prefill(model, seq[2:], table[2:], starts=[19], ends=[27], slots=[2])
        self.assertEqual(backend.prefills[-1], ([1], [19], [8]))
        model.release_request(2)
        with self.assertRaisesRegex(ValueError, "Missing recurrent"):
            prefill(model, seq[2:], table[2:], starts=[27], ends=[29], slots=[2])
        prefill(model, seq[2:], table[2:], starts=[0], ends=[1], slots=[2])
        self.assertEqual(backend.state[1], int(seq[2, 0]) % 32)

    def test_packed_cold_and_serial_fallback(self):
        model, gen, runtime, backend = engine(8, 160)
        slots = [3, 0, 2, 1, 4, 7, 5, 6]
        table = torch.arange(1, 41).reshape(8, 5)
        lengths = [5, 128, 17, 74, 3, 129, 31, 48]
        chunks = [torch.arange(length) + i for i, length in enumerate(lengths)]
        starts = [0] * 8
        final = [True] * 8
        expected = gen.prefill(chunks, starts, table, slots, gen.cache, final)
        serial_state = list(backend.state)
        backend.prefills.clear()
        calls = []

        def run(chunk_list, lanes, pages):
            calls.append(lanes)
            rows = []
            for i, (chunk, lane) in enumerate(zip(chunk_list, lanes)):
                backend.state[lane] = 0
                value = backend._consume(lane, chunk, 0, pages[i], gen.cache)
                row = backend.logits.clone().zero_()
                row[0, 0, value] = 1
                rows.append(row)
            return rows

        backend.packed = Packed.__new__(Packed)
        backend.packed.width = 4
        backend.packed.run = run
        actual = gen.prefill(chunks, starts, table, slots, gen.cache, final)
        self.assertTrue(torch.equal(expected, actual))
        self.assertEqual(serial_state, backend.state)
        self.assertEqual(calls, [slots[:4]])
        self.assertEqual(len(backend.prefills), 4)
        self.assertEqual(gen.packed_groups, 1)
        # Nonfinal rows, cold prompts of 1..4 tokens and requests >128
        # fall back even when a complete group of four is available.
        final[2] = False
        gen.prefill(chunks, starts, table, slots, gen.cache, final)
        self.assertEqual(gen.packed_groups, 1)
        self.assertEqual(len(backend.prefills), 12)
        final[2] = True
        for n in (2, 3):
            serial = gen.prefill(chunks[:n], starts[:n], table[:n], slots[:n], gen.cache, final[:n])
            self.assertTrue(torch.equal(expected[:n], serial))
        self.assertEqual(calls, [slots[:4], slots[:3]])
        self.assertEqual(gen.packed_rows, 7)
        self.assertEqual(len(backend.prefills), 14)

    def test_gdp_segments(self):
        # Check every live length and every possible pad count. Direct W1
        # copies just the last three live rows, possibly across two chunks
        # owned by different workers. Their global addresses must agree
        # with the scan writer, including unaligned tails.
        for width, minimum in ((4, 3), (8, 6), (16, 9)):
            with self.subTest(width=width):
                self._gdp_segments(width, minimum)

    def _gdp_segments(self, width, minimum):
        seen = set()
        for active in range(minimum, width + 1):
            for start in range(0, 128, min(minimum, 14)):
                chunks = [range((start + i) % 128 + 1) for i in range(active)]
                lanes = [(i * 7 + start) % 16 for i in range(active)]
                pairs = Packed.segment_table(chunks, lanes).reshape(16, 2).tolist()
                self.assertEqual(pairs[active:], [[0, 0]] * (16 - active))
                seen.update(map(len, chunks))
                for groups in (5, 6):
                    writes = set()
                    credits = []
                    for owner in range(groups):
                        for chunk in range(owner, width * 16, groups):
                            credits.append(chunk)
                            base = 8 * chunk
                            segment, offset = divmod(base, 128)
                            left = max(0, pairs[segment][1] - offset)
                            if left < 11:
                                writes.update(range(base + max(0, left - 3), base + min(left, 8)))
                    self.assertEqual(sorted(credits), list(range(width * 16)))
                    state = {}
                    for segment, (lane, count) in enumerate(pairs):
                        if count:
                            end = 128 * segment + count
                            history = list(range(max(128 * segment, end - 3), end))
                            state[lane] = history
                            for row in history:
                                writes.remove(row)
                    self.assertFalse(writes)
                    expected = {}
                    for i, (lane, chunk) in enumerate(zip(lanes, chunks, strict=True)):
                        expected[lane] = [128 * i + row for row in chunk[-3:]]
                    self.assertEqual(state, expected)
        self.assertEqual(seen, set(range(1, 129)))

    def test_cold_pages(self):
        table = torch.arange(1, 33, dtype=torch.int32).view(4, 8).flip(0)
        for length in range(129):
            chunks = [range(length), range(129 - length), range(1), range(128)] if length else []
            for count in range(len(chunks) + 1):
                meta, ids = Packed.attention_pages(chunks[:count], table)
                valid = list(map(len, chunks[:count])) + [0] * (4 - count)
                self.assertEqual(meta[0, :7].tolist(), [0, 0, 512, *valid])
                for group, n in enumerate(valid):
                    for j in range(4):
                        self.assertEqual(ids[0, 4 * group + j], table[group, j] if j * 32 < n else 0)
        with self.assertRaisesRegex(ValueError, "exclusive"):
            Packed.attention_pages([range(7), range(7)], table[:1].expand(2, -1))
        with self.assertRaisesRegex(ValueError, "nonzero"):
            Packed.attention_pages([range(33)], torch.zeros_like(table))

    def test_wide_groups_and_idle_segments(self):
        model, gen, runtime, backend = engine(16, 128)
        calls = []

        def bind(width, *, fallback=False):
            group = Packed.__new__(Packed)
            group.width = width
            group.fallback = None if width == 4 else bind(4, fallback=True)
            group.rt = runtime
            group.host = runtime.zeros(64, 32)
            group.tokens = group.host.clone()
            group.gdp = runtime.zeros(1, 32) if not fallback else None
            group.metadata = [runtime.zeros(1, 32) for _ in range(width)]
            group.tables = [runtime.zeros(1, 32) for _ in range(width)]
            group.final = [runtime.zeros(1, 32) for _ in range(width)]
            group.trace = None
            group.outputs = [backend.logits.clone() for _ in range(width)]

            def observe():
                calls.append(width)
                for i in range(width):
                    pos, lane, count = group.metadata[i][0, :3].tolist()
                    if group.gdp is not None:
                        self.assertEqual(group.gdp[0, 2 * i : 2 * i + 2].tolist(), [lane, count])
                    self.assertEqual(pos, 0)
                    offset = i * group.segment
                    self.assertEqual(group.final[i][0, 2].item(), offset + max(1, count))
                    self.assertFalse(group.tokens.flatten()[offset + count : offset + group.segment].any())
                    if not count:
                        self.assertFalse(group.tables[i].any())
                        self.assertFalse(group.metadata[i].any())
                        continue
                    chunk = group.tokens.flatten()[offset : offset + count]
                    backend.state[lane] = 0
                    value = backend._consume(lane, chunk, 0, group.tables[i][0], gen.cache)
                    group.outputs[i].zero_()[0, 0, value] = 1

            group.ops = (observe,)
            return group

        for width, cases in [
            (4, [(8, [4, 4]), (7, [4, 4]), (4, [4]), (3, [4]), (2, [])]),
            (16, [(16, [16]), (15, [16]), (14, [16]), (13, [4] * 3), (8, [4] * 2), (2, [])]),
            (8, [(16, [8, 8]), (12, [8, 4]), (8, [8]), (7, [8]), (6, [8]), (5, [4]), (2, [])]),
        ]:
            group = bind(width)
            before = runtime.traces.copy()
            group.capture()
            group.capture()
            self.assertEqual(len(runtime.traces), len(before) + (1 if width == 4 else 2))
            for count, expected_calls in cases:
                lanes = list(reversed(range(16)))[:count]
                table = torch.arange(64, 0, -1).view(16, 4)[:count]
                chunks = [torch.arange(128 - i * 5) + i for i in range(count)]
                args = chunks, [0] * count, table, lanes, gen.cache, [True] * count
                backend.packed = None
                reference = gen.prefill(*args)
                state = list(backend.state)
                pages = gen.cache.clone()
                backend.packed = group
                calls.clear()
                self.assertTrue(torch.equal(gen.prefill(*args), reference))
                self.assertEqual(calls, expected_calls)
                self.assertEqual(backend.state, state)
                self.assertTrue(torch.equal(gen.cache, pages))
            group.release()
            group.release()
            self.assertEqual(runtime.traces, before)

        model, gen, runtime, backend = engine(16, 256)
        for width, calls_for_9, calls_for_8 in ((16, [16], [4, 4]), (8, [8], [8]), (4, [4, 4], [4, 4])):
            group = bind(width)
            group.pack_gdp = width == 16
            group.pack_mixed = True
            group.capture()
            for shorts, expected_calls in [(9, calls_for_9), (8, calls_for_8)]:
                backend.reset(gen.cache)
                lanes = [(i * 7) % 16 for i in range(16)]
                table = torch.arange(128, 0, -1).view(16, 8)
                chunks = [
                    torch.arange(128 if not i % 2 or (i == 1 and shorts == 9) else 133 + i) + i for i in range(16)
                ]
                args = chunks, [0] * 16, table, lanes, gen.cache, [True] * 16
                backend.packed = None
                reference = gen.prefill(*args)
                state = list(backend.state)
                pages = gen.cache.clone()
                backend.reset(gen.cache)
                backend.packed = group
                calls.clear()
                self.assertTrue(torch.equal(gen.prefill(*args), reference))
                self.assertEqual(calls, expected_calls)
                self.assertEqual(backend.state, state)
                self.assertTrue(torch.equal(gen.cache, pages))
            group.release()

    def test_mixed_packing_excludes_continuations_and_generated_replays(self):
        group = Packed.__new__(Packed)
        group.width = 4
        group.pack_mixed = True
        chunks = [range(n) for n in (128, 8, 4, 128, 9, 7, 10, 12)]
        starts = [0, 32, 0, 0, 0, 0, 0, 0]
        ends = [s + len(c) for s, c in zip(starts, chunks, strict=True)]
        original = [128, 40, 4, 127, 32, 7, 10, 12]
        final = [True, True, True, True, False, True, True, True]
        self.assertEqual(group.gather(0, chunks, starts, ends, original, final), (group, [0, 5, 6, 7]))
        self.assertEqual(group.gather(1, chunks, starts, ends, original, final), (None, []))
        group.pack_mixed = False
        self.assertEqual(group.gather(0, chunks, starts, ends, original, final), (None, []))

    def test_serial_prefill_preserves_each_final_row(self):
        model, gen, runtime, backend = engine(4)
        table = torch.arange(1, 13).reshape(4, 3)
        seq = torch.arange(12).reshape(4, 3)
        order = [3, 0, 2, 1]
        output = prefill(model, seq, table, slots=order, final=[True, False, True, True])
        self.assertEqual(runtime.logit_reads, [True, True, False])
        self.assertEqual(gen.ends, [3] * 4)
        self.assertEqual(output.sum((1, 2)).tolist(), [1, 0, 1, 1])
        self.assertEqual(output.argmax(-1).flatten().tolist(), [6, 0, 24, 1])
        for row, lane in enumerate(order):
            self.assertEqual(backend.state[lane], (seq[row].sum().item() + 3) % 32)
            self.assertTrue(torch.equal(model.cache[table[row, 0], :3], seq[row]))

    def test_host_remap_and_dormant_sampler(self):
        model, gen, runtime, backend = engine(4)
        table = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
        seq = torch.arange(8).reshape(4, 2)
        tokens = prefill(model, seq, table).argmax(-1)
        params = SimpleNamespace(
            temperature=[1.0] * 4, top_k=[VOCAB] * 4, top_p=[1.0] * 4, min_p=[0.005] * 4, seed=[5, 6, 7, 8]
        )
        output = gen.decode(
            tokens,
            [2] * 4,
            table,
            model.cache,
            params,
            enable_trace=False,
            slot_remap=None,
            reload_inputs=True,
            reload_page_table=False,
            reload_sampling_params=True,
            reset_sampling_state=True,
        )
        next_ids = gen.process_decode_output_host(gen.read_decode_output(output, False)[0], True)
        decode(model, next_ids.flip(0), [3] * 4, table.flip(0), host=True, remap=[3, 2, 1, 0], blocking=True)
        gen.decode(
            next_ids.flip(0),
            [4] * 4,
            table.flip(0),
            model.cache,
            params,
            enable_trace=True,
            slot_remap=None,
            reload_inputs=True,
            reload_page_table=False,
            reload_sampling_params=True,
            reset_sampling_state=False,
        )
        self.assertEqual(runtime.policy[:4, 0].tolist(), [8, 7, 6, 5])
        self.assertEqual(gen.ends, [5] * 4)
        with self.assertRaisesRegex(ValueError, "permutation"):
            decode(model, next_ids, [5] * 4, table, remap=[0] * 4)
        self.assertEqual(gen.lanes, [3, 2, 1, 0])
