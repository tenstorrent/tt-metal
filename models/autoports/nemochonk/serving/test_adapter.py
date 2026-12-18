# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for TT prefill masks, slot permutations and decode overlap."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from .adapter import NemoChonkForCausalLM
from .launch import BASE, DEFAULT_PATH


def build(capacity=16, stats=""):
    cfg = SimpleNamespace(**json.loads((BASE / "text/config.json").read_text()))
    with patch.dict(os.environ, NEMO_STANDIN="1", NEMO_MODEL_PATH=str(DEFAULT_PATH), NEMO_STATS=stats):
        model = NemoChonkForCausalLM.initialize_vllm_model(
            cfg, SimpleNamespace(shape=(1, 4)), capacity, max_seq_len=128
        )
    cache = model.allocate_kv_cache((capacity * 4 + 1, 1, 32, 256), torch.bfloat16, 72)
    model.warmup_model_prefill(cache, False, False)
    for trace in (False, True):
        model.warmup_model_decode(cache, capacity, 4, True, trace)
    return model


def prefill(model, tokens, table, starts=None, ends=None, slots=None, final=None):
    n = len(tokens)
    return model.prefill_forward(
        tokens=tokens,
        page_table=table,
        start_pos=starts or [0] * n,
        prompt_lens=ends or [tokens.shape[1]] * n,
        kv_cache=model.cache,
        empty_slots=slots,
        prefill_sampling_mask=final or [True] * n,
        enable_trace=False,
    )


def decode(
    model,
    tokens,
    positions,
    table,
    *,
    host=False,
    reload=True,
    page=False,
    remap=None,
    temperature=0,
    seed=0,
    blocking=False,
):
    n = len(tokens)
    sampling = SimpleNamespace(
        temperature=[temperature] * n, top_k=[262144] * n, min_p=[0.005] * n, top_p=[1.0] * n, seed=[seed] * n
    )
    return model.decode_forward(
        tokens=tokens,
        start_pos=torch.tensor(positions),
        page_table=table,
        kv_cache=model.cache,
        enable_trace=True,
        read_from_device=blocking,
        reload_inputs=reload,
        reload_page_table=page,
        reload_sampling_params=reload and not host,
        reset_sampling_state=reload and not host,
        slot_remap=remap,
        sampling_params=None if host else sampling,
    )


class ProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.n_threads)

    def test_chunk_and_resume(self):
        model = build()
        table = torch.tensor([[4, 1, 3, 2], [7, 6, 8, 5]])
        tokens = torch.arange(150).view(2, 75)
        expected = prefill(build(), tokens, table, ends=[75, 68])
        self.assertFalse(prefill(model, tokens, table, ends=[31, 42], slots=[9, 5], final=[False, False]).any())
        # Discarded history must never be evaluated again.
        tokens[:, :31] = -999999
        mixed = prefill(model, tokens, table, starts=[31, 42], ends=[75, 67], final=[True, False], slots=[9, 5])
        last = prefill(model, tokens[1:], table[1:], starts=[67], ends=[68], slots=[5])
        self.assertTrue(torch.equal(torch.cat((mixed[:1], last)), expected))
        with self.assertRaises(ValueError):
            prefill(model, tokens, table, final=[True, 1])
        with self.assertRaises(ValueError):
            prefill(model, tokens, table, starts=[31, 42], slots=[5, 5])

    def test_resident_readback_transition(self):
        with TemporaryDirectory(dir=BASE) as d:
            stats = Path(d) / "stats"
            model = build(4, str(stats))
            table = torch.tensor([[2, 0, 0, 0]])
            prompt = torch.arange(31).view(1, -1)
            token = prefill(model, prompt, table, slots=[3]).argmax(-1)
            output = decode(model, token, [31], table, remap=torch.tensor([3, 1, 2, 0]))
            handles, events = model.read_decode_output(output, async_read=True)
            self.assertFalse(events)
            table[0, 1] = 4
            # Corrupt stale host values to catch accidental reloads.
            second = decode(model, token * 0, [-1], table, reload=False, page=True)
            first = model.process_decode_output_host(handles, is_tokens=True)
            self.assertEqual(model.cache[4, 0], first.item())
            logits = decode(model, second, [33], table, host=True, blocking=True)
            history = torch.cat((prompt, token, first, second), dim=1)
            self.assertTrue(torch.equal(logits, prefill(build(4), history, table)))
            with self.assertRaises(ValueError):
                decode(model, second, [34], table, reload=True, page=True)
            model.release_request(0)
            model.release_persistent_capture()
            records = [json.loads(x) for x in stats.read_text().splitlines()]
            self.assertEqual([r["host"] for r in records if r["step"] == "decode"], [False, False, True])

    def test_host_remap_and_padding(self):
        model = build()
        self.assertEqual(model.tt_supported_decode_batch_sizes, (1, 2, 4, 8, 16))
        table = torch.arange(1, 65).view(16, 4)
        tokens = torch.arange(16 * 10).view(16, 10)
        predicted = prefill(model, tokens, table).argmax(-1)
        permutation = torch.arange(15, -1, -1)
        logits = decode(model, predicted.flip(0), [10] * 11 + [-1] * 5, table.flip(0), remap=permutation, host=True)
        expected = prefill(build(), torch.cat((tokens, predicted), dim=1), table)
        self.assertTrue(torch.equal(logits[:11], expected.flip(0)[:11]))
        self.assertTrue((model.cache[table[:5, 0], 10] == -1).all())

    def test_seed(self):
        model = build(1)
        table = torch.tensor([[2, 4, 3, 1]])
        prompt = torch.arange(9).view(1, -1)

        def stream(seed):
            tok = prefill(model, prompt, table).argmax(-1)
            results = []
            for i in range(12):
                tok = decode(model, tok, [9 + i], table, temperature=1, seed=seed, reload=i == 0)
                results.append(tok.item())
            return results

        for seed in (-(2**63) + 1, 2**63 - 1, 2**24 + 17):
            self.assertEqual(stream(seed), stream(seed))
        self.assertNotEqual(stream(None), stream(None))
