# SPDX-License-Identifier: Apache-2.0
"""CPU orchestration tests. No TT import or board access."""

import unittest
from types import SimpleNamespace

import torch

from ..serving.adapter import NemoChonkForCausalLM
from ..serving.sampler.reference import VOCAB
from ..serving.test_adapter import decode, prefill
from .generator import Generator


class _Runtime:
    def __init__(self):
        self.writes = []
        self.logit_reads = []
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

    def bind_sample(self, logits, tokens, positions, batch):
        def sample():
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


def engine(n, context=96):
    runtime = _Runtime()
    backend = _Model(n)
    gen = Generator(
        mesh_device=None, model_path=None, max_batch_size=n, max_seq_len=context, model=backend, runtime=runtime
    )
    backend.width = gen.width
    pages = (context + 31) // 32
    model = NemoChonkForCausalLM(gen, n, VOCAB)
    cache = model.allocate_kv_cache((pages * n + 1, 1, 32, 256), torch.bfloat16, 72)
    model.warmup_model_prefill(cache, False, False)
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

        backend.packed = SimpleNamespace(width=4, segment=128, run=run)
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
