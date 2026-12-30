# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host checks for serving boundaries; these do not qualify device execution."""

import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from ..tt.checkpoint import MODEL_ID, REVISION, resolve_checkpoint
from ..tt.precision import load_precision


def adapter_class(*, model=object, generator=object, decode_state=object):
    name = "models.demos.granite42_30b_qb2.tt.generator_vllm"
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "tt/generator_vllm.py")
    module = importlib.util.module_from_spec(spec)
    prefix = name.rsplit(".", 1)[0]
    stubs = {
        "ttnn": SimpleNamespace(FabricConfig=SimpleNamespace(FABRIC_1D_RING=object())),
        f"{prefix}.generator": SimpleNamespace(
            GraniteGenerator=generator,
            DecodeState=decode_state,
        ),
        f"{prefix}.model": SimpleNamespace(GraniteModel=model),
    }
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module.GraniteForCausalLM


class TestServingContract(unittest.TestCase):
    def setUp(self):
        self.adapter = adapter_class()()
        self.adapter.generator = Mock()
        self.adapter.generator.pages_per_row = 8
        self.adapter.generator._bucket.side_effect = lambda n: next(b for b in (1, 8, 16) if n <= b)
        self.table = torch.tensor([[4, 7, 0, 0], [11, 13, 17, 0]], dtype=torch.int32)
        self.params = SimpleNamespace(
            temperature=[0.0, 0.0], top_k=[1, 1], top_p=[1.0, 1.0], seed=[3, 5], enable_log_probs=None
        )

    def decode(self, **kwargs):
        decode_kw = {
            "tokens": torch.tensor([[601], [602]], dtype=torch.int32),
            "start_pos": torch.tensor([63, 95], dtype=torch.int32),
            "page_table": self.table,
            "kv_cache": [object()],
            "sampling_params": self.params,
            "read_from_device": False,
        }
        decode_kw.update(**kwargs)
        return self.adapter.decode_forward(**decode_kw)

    def test_adapter_declares_prefix_cache_support(self):
        self.assertTrue(self.adapter.model_capabilities["supports_prefix_caching"])

    def test_grammar_activation_precedes_generator_construction(self) -> None:
        """Only requested grammar allocates a mask before the first prefill warmup."""
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                samplers = {False: Mock(), True: Mock()}
                generator = Mock(samplers=samplers)
                cls = adapter_class(model=Mock(), generator=Mock(return_value=generator))
                adapter = cls.initialize_vllm_model(None, object(), 16, 131072)
                if enabled:
                    adapter.enable_device_grammar()
                self.assertEqual(adapter.device_grammar_enabled, enabled)
                cache = adapter.allocate_kv_cache((64, 2, 32, 128), None, 1)
                self.assertEqual(samplers[False].enable_device_grammar.call_count, int(enabled))
                samplers[True].enable_device_grammar.assert_not_called()
                adapter.warmup_model_prefill(cache)
                generator.prepare.assert_called_once_with()

    def test_real_vllm_generation_protocol_selects_tt_bridge(self):
        from vllm.model_executor.models.interfaces_base import is_text_generation_model

        cls = adapter_class()
        self.assertTrue(is_text_generation_model(cls))
        with self.assertRaisesRegex(RuntimeError, "initialize_vllm_model"):
            cls(vllm_config=object())
        for method, args in (("embed_input_ids", (None,)), ("forward", (None, None)), ("compute_logits", (None,))):
            with self.subTest(method=method), self.assertRaises(RuntimeError):
                getattr(self.adapter, method)(*args)

    def test_host_logits_exclude_inactive_bucket_rows(self):
        for batch, bucket in ((5, 8), (10, 16)):
            with self.subTest(batch=batch):
                logits = torch.arange(bucket * 17).reshape(bucket, 17).float()
                self.adapter.generator.decode_forward.return_value = logits
                actual = self.adapter.decode_forward(
                    torch.zeros(batch, 1), torch.arange(batch), torch.zeros(batch, 8), [object()], sampling_params=None
                )
                self.assertEqual(actual.shape, (batch, 1, 17))
                torch.testing.assert_close(actual[:, 0], logits[:batch])
                self.assertEqual(self.adapter.generator.decode_forward.call_args.kwargs["sampling_mode"], "host")
                self.adapter.generator.set_sampling_params.assert_not_called()

    def test_host_prefill_preserves_dense_scheduler_order_and_chunk_offsets(self):
        logits = torch.arange(5 * 17).reshape(5, 1, 17).float()
        self.adapter.generator.prefill_forward.return_value = logits
        tokens = torch.arange(5 * 16).reshape(5, 16)
        # The plugin compacts scheduled requests into dense rows; physical KV
        # pages need not be contiguous or ordered with those rows.
        table = torch.tensor([[91, 4], [7, 19], [52, 3], [8, 70], [61, 9]])
        actual = self.adapter.prefill_forward(
            tokens, table, [object()], prompt_lens=[8, 12, 5, 9, 16], start_pos=[4, 8, 1, 5, 12]
        )
        torch.testing.assert_close(actual, logits)
        call = self.adapter.generator.prefill_forward.call_args
        self.assertEqual(call.kwargs["prompt_lens"], [4] * 5)
        for row, start in enumerate((4, 8, 1, 5, 12)):
            torch.testing.assert_close(call.args[0][row], tokens[row, start : start + 4])
        torch.testing.assert_close(call.kwargs["page_table"][:5, :2], table.int())

    def test_scheduler_page_remap_refreshes_without_reloading_tokens(self):
        table = torch.arange(80).reshape(10, 8)
        self.adapter.generator.decode_forward.return_value = torch.zeros(16, 17)
        self.adapter.decode_forward(
            torch.zeros(10, 1), torch.arange(10), table, [object()], reload_inputs=False, reload_page_table=True
        )
        forwarded = self.adapter.generator.decode_forward.call_args.kwargs
        self.assertFalse(forwarded["reload_inputs"])
        self.assertTrue(forwarded["reload_page_table"])
        torch.testing.assert_close(forwarded["page_table"][:10], table.int())
        self.assertEqual(torch.count_nonzero(forwarded["page_table"][10:]), 0)

    def test_greedy_and_stochastic_rows_preserve_sampling_parameters(self):
        params = SimpleNamespace(temperature=[0, 0.7], top_k=[-1, 32], top_p=[1, 0.95], seed=[19, 23])
        self.assertEqual(self.adapter._sampling(params, positions=[4, 12]), "device")
        args = self.adapter.generator.set_sampling_params.call_args.kwargs
        self.assertEqual(args["top_k"][:2], [1, 32])
        self.assertEqual(args["temperature"][:2], [1, 0.7])
        self.assertEqual(args["top_p"][:2], [0, 0.95])
        seeds, positions = self.adapter.generator.reset_sampling_state.call_args.args
        self.assertEqual(seeds[:2], [19, 23])
        self.assertEqual(positions, [4, 12])

    def test_masked_sample_uses_the_captured_bucket_and_sampling_inputs(self):
        self.adapter.enable_device_grammar()
        generator = self.adapter.generator
        generator.samplers = {False: Mock()}
        state = SimpleNamespace(batch=8, logits=object())
        generator.decode_forward.return_value = state
        positions = torch.tensor([63, -1])
        remap = torch.tensor([1, 0])
        payload = self.decode(
            sampling_params=None,
            defer_device_sampling=True,
            start_pos=positions,
            slot_remap=remap,
            reload_sampling_params=False,
            reset_sampling_state=True,
        )
        positions.zero_()
        remap.zero_()

        self.assertIs(payload.state, state)
        self.assertEqual(payload.positions.tolist(), [63, -1])
        self.assertEqual(payload.slot_remap.tolist(), [1, 0])
        self.assertFalse(payload.reload_sampling_params)
        self.assertTrue(payload.reset_sampling_state)
        self.assertEqual(generator.decode_forward.call_args.kwargs["sampling_mode"], "deferred")
        generator.replay.assert_not_called()
        generator.prepare_sampling_rows.assert_not_called()
        generator.reset_sampling_state.assert_not_called()

        mask = torch.full((2, 4), -1, dtype=torch.int32)
        tokens = self.adapter.sample_deferred_decode(payload, self.params, grammar_bitmask=mask)

        generator.samplers[False].update_grammar_bitmask.assert_called_once_with(mask)
        generator.set_sampling_params.assert_not_called()
        generator.reset_sampling_state.assert_called_once()
        self.assertIs(generator.reset_sampling_state.call_args.args[1], payload.positions)
        generator.prepare_sampling_rows.assert_called_once_with(
            state, payload.positions, payload.slot_remap, reset=True
        )
        generator.sample_decode.assert_called_once_with(state, grammar=True)
        self.assertIs(tokens, generator.sample_decode.return_value)
        self.assertIsNone(self.adapter.deferred_decode)

    def test_immediate_decode_forwards_remap_without_creating_a_payload(self):
        gen = self.adapter.generator
        remap = torch.tensor([1, 0])
        tokens = self.decode(slot_remap=remap, reset_sampling_state=False)
        forwarded = gen.decode_forward.call_args.kwargs

        self.assertEqual(forwarded["sampling_mode"], "device")
        self.assertIs(forwarded["slot_remap"], remap)
        self.assertFalse(forwarded["reset_sampling_state"])
        self.assertIs(tokens, gen.decode_forward.return_value)
        self.assertIsNone(self.adapter.deferred_decode)

        gen.decode_forward.return_value = torch.zeros(8, 17)
        self.decode(sampling_params=None, slot_remap=remap)
        forwarded = gen.decode_forward.call_args.kwargs

        self.assertEqual(forwarded["sampling_mode"], "host")
        self.assertIs(forwarded["slot_remap"], remap)
        self.assertFalse(forwarded["reset_sampling_state"])

    def test_stale_payload_cannot_consume_another_decode_in_the_same_bucket(self):
        gen = self.adapter.generator
        gen.samplers = {False: Mock()}
        kwargs = {"sampling_params": None, "defer_device_sampling": True}
        first = self.decode(**kwargs)
        self.adapter.sample_deferred_decode(first, self.params)

        with self.assertRaisesRegex(RuntimeError, "already consumed"):
            self.adapter.sample_deferred_decode(first, self.params)
        gen.sample_decode.assert_called_once_with(first.state, grammar=False)

        second = self.decode(**kwargs, reload_inputs=False, reload_sampling_params=False, reset_sampling_state=False)

        self.assertIs(second.state, first.state)

        gen.reset_mock()

        with self.assertRaisesRegex(RuntimeError, "stale"):
            self.adapter.sample_deferred_decode(first, self.params)
        self.assertIs(self.adapter.deferred_decode, second)
        self.assertEqual(gen.mock_calls, [])

        self.adapter.sample_deferred_decode(second, self.params, grammar_bitmask=None)

        gen.samplers[False].update_grammar_bitmask.assert_not_called()
        gen.set_sampling_params.assert_not_called()
        gen.reset_sampling_state.assert_not_called()
        gen.sample_decode.assert_called_once_with(second.state, grammar=False)

    def test_mask_failure_precedes_seed_updates_and_blocks_later_calls(self):
        self.adapter.enable_device_grammar()
        gen = self.adapter.generator
        gen.samplers = {False: Mock()}
        gen.samplers[False].update_grammar_bitmask.side_effect = ValueError("no allowed token")
        payload = self.decode(sampling_params=None, defer_device_sampling=True)
        mask = torch.zeros(2, 4, dtype=torch.int32)

        with self.assertRaisesRegex(ValueError, "no allowed token"):
            self.adapter.sample_deferred_decode(payload, self.params, grammar_bitmask=mask)
        gen.set_sampling_params.assert_not_called()
        gen.reset_sampling_state.assert_not_called()
        gen.prepare_sampling_rows.assert_not_called()
        gen.sample_decode.assert_not_called()

        gen.reset_mock()

        for submit in (
            self.decode,
            lambda: self.adapter.sample_deferred_decode(payload, self.params),
            lambda: self.adapter.prefill_forward(None, None, None, [1]),
        ):
            with self.subTest(submit=submit), self.assertRaisesRegex(RuntimeError, "restart"):
                submit()

        self.assertEqual(gen.mock_calls, [])

    def test_sampling_trace_failure_blocks_decode(self):
        payload = self.decode(sampling_params=None, defer_device_sampling=True)
        self.adapter.generator.sample_decode.side_effect = RuntimeError("trace failed")
        with self.assertRaisesRegex(RuntimeError, "trace failed"):
            self.adapter.sample_deferred_decode(payload, self.params)
        with self.assertRaisesRegex(RuntimeError, "restart"):
            self.decode()

    def test_deferred_sampling_accepts_disabled_logprobs(self):
        payload = self.decode(sampling_params=None, defer_device_sampling=True)
        self.params.enable_log_probs = False
        tokens = self.adapter.sample_deferred_decode(payload, self.params)
        self.assertIs(tokens, self.adapter.generator.sample_decode.return_value)

    def test_deferred_sampling_rejects_scalar_logprobs(self):
        payload = self.decode(sampling_params=None, defer_device_sampling=True)
        self.params.enable_log_probs = True
        with self.assertRaisesRegex(ValueError, "logprobs"):
            self.adapter.sample_deferred_decode(payload, self.params)
        self.adapter.generator.sample_decode.assert_not_called()

    def test_deferred_logprobs_rejected_even_without_a_mask(self):
        payload = self.decode(sampling_params=None, defer_device_sampling=True)
        self.params.enable_log_probs = [True, False]

        with self.assertRaisesRegex(ValueError, "logprobs"):
            self.adapter.sample_deferred_decode(payload, self.params)
        self.adapter.generator.prepare_sampling_rows.assert_not_called()
        self.adapter.generator.sample_decode.assert_not_called()

    def test_prefill_cannot_overwrite_a_pending_decode(self):
        payload = self.decode(sampling_params=None, defer_device_sampling=True)
        generator = self.adapter.generator
        generator.reset_mock()

        with self.assertRaisesRegex(RuntimeError, "deferred decode is pending"):
            self.adapter.prefill_forward(
                torch.tensor([[1], [2]]), self.table, [object()], [1, 1], sampling_params=self.params
            )

        self.assertEqual(generator.mock_calls, [])
        self.assertIs(self.adapter.deferred_decode, payload)
        self.adapter.sample_deferred_decode(payload, self.params)
        generator.sample_decode.assert_called_once_with(payload.state, grammar=False)

    def test_a_decode_while_a_deferred_payload_is_pending_raises_before_any_effect(self):
        self.adapter.enable_device_grammar()

        generator = self.adapter.generator
        generator.decode_forward.return_value = SimpleNamespace(batch=8, logits=object())
        sampling_kw = {"sampling_params": None, "defer_device_sampling": True}
        payload = self.decode(**sampling_kw)

        self.assertIsNotNone(payload)
        generator.decode_forward.assert_called_once()

        for kw in ({}, sampling_kw):
            with self.subTest(kwargs=kw):
                with self.assertRaisesRegex(RuntimeError, "deferred decode is pending"):
                    self.decode(**kw)

                generator.decode_forward.assert_called_once()
                generator.set_sampling_params.assert_not_called()
                generator.reset_sampling_state.assert_not_called()
                self.assertIs(self.adapter.deferred_decode, payload)


class TestPrecisionContract(unittest.TestCase):
    def test_invalid_operator_boundary_is_rejected(self):
        policy = load_precision()
        policy["token_dtype"] = "bfloat16"
        with self.assertRaisesRegex(ValueError, "token_dtype"):
            load_precision(policy)

    def test_caller_policy_is_not_mutated(self):
        policy = load_precision()
        loaded = load_precision(policy)
        loaded["weight_groups"]["down"] = "bfloat16"
        self.assertEqual(policy["weight_groups"]["down"], "bfloat4_b")


class TestTokenHistoryBounds(unittest.TestCase):
    def test_invalid_scratch_batch_is_rejected_before_kernel_creation(self):
        name = "models.demos.granite42_30b_qb2.tt.token_history"
        spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "tt/token_history.py")
        module = importlib.util.module_from_spec(spec)
        dtype, layout = object(), object()
        with patch.dict(sys.modules, {"ttnn": SimpleNamespace(uint32=dtype, ROW_MAJOR_LAYOUT=layout)}):
            spec.loader.exec_module(module)
        for batch in (0, 33, 65):
            with self.subTest(batch=batch), self.assertRaisesRegex(ValueError, "batches 1..32"):
                module.append_tokens(
                    SimpleNamespace(dtype=dtype, layout=layout, shape=(1, 1, 1, batch)),
                    SimpleNamespace(dtype=dtype, layout=layout, shape=(2, 1, 1, batch)),
                    SimpleNamespace(dtype=dtype, layout=layout, shape=(1,)),
                )


class TestCheckpointResolution(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)
        (self.path / "config.json").write_text(
            json.dumps({"model_type": "granite", "architectures": ["GraniteForCausalLM"]})
        )
        (self.path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"model.embed_tokens.weight": "model-00001.safetensors"}})
        )
        for name in ("tokenizer.json", "tokenizer_config.json", "model-00001.safetensors"):
            (self.path / name).touch()

    def test_explicit_local_directory_does_not_consult_hub(self):
        download = Mock(side_effect=AssertionError("local checkpoint must not access the hub"))
        with patch.dict(os.environ, {"HF_MODEL": str(self.path)}), patch.dict(
            sys.modules, {"huggingface_hub": SimpleNamespace(snapshot_download=download)}
        ):
            self.assertEqual(resolve_checkpoint(), self.path)
        download.assert_not_called()

    def test_default_and_repository_id_resolve_pinned_offline_snapshot(self):
        for source in (None, MODEL_ID):
            with self.subTest(source=source):
                download = Mock(return_value=str(self.path))
                with patch.dict(os.environ, {}, clear=True), patch.dict(
                    sys.modules, {"huggingface_hub": SimpleNamespace(snapshot_download=download)}
                ):
                    if source is not None:
                        os.environ["HF_MODEL"] = source
                    self.assertEqual(resolve_checkpoint(), self.path)
                download.assert_called_once_with(MODEL_ID, revision=REVISION, local_files_only=True)

    def test_missing_shard_fails_before_device_weight_upload(self):
        (self.path / "model-00001.safetensors").unlink()
        with patch.dict(os.environ, {"HF_MODEL": str(self.path)}):
            with self.assertRaisesRegex(FileNotFoundError, "model-00001.safetensors"):
                resolve_checkpoint()

    def test_unrelated_architecture_is_rejected(self):
        (self.path / "config.json").write_text(json.dumps({"model_type": "llama"}))
        with patch.dict(os.environ, {"HF_MODEL": str(self.path)}):
            with self.assertRaisesRegex(ValueError, "GraniteForCausalLM"):
                resolve_checkpoint()
