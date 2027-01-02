# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")
from models.experimental.ops.quasar.qwen3_vl.tt import generator_vllm


def test_single_user_prefill_receives_sliced_multi_user_page_table():
    class FakeTTGenerator:
        def __init__(self):
            self.calls = []

        def _get_prefill_user_page_table(self, page_table, kv_cache, prefill_len):
            self.calls.append((page_table, kv_cache, prefill_len))
            return page_table[:, :17]

    class FakeVLLMGenerator:
        def __init__(self):
            self._ttt_generator = FakeTTGenerator()
            self.prefill_kwargs = None

        def prefill_forward_single_user_text(self, input_prefill, **kwargs):
            self.prefill_kwargs = kwargs
            return input_prefill

    generator = FakeVLLMGenerator()
    input_prefill = object()
    page_table = torch.arange(128, dtype=torch.int32).reshape(2, 64)
    kv_cache = object()
    rot_mats = object()
    deepstack_visual_embeds = object()

    result = generator_vllm._prefill_single_user_with_sliced_page_table(
        generator,
        input_prefill,
        page_table,
        user_id=1,
        decoding_pos=1043,
        rot_mats=rot_mats,
        kv_cache=kv_cache,
        deepstack_visual_embeds=deepstack_visual_embeds,
    )

    assert result is input_prefill
    assert generator._ttt_generator.calls == [(page_table, kv_cache, 1043)]
    sliced_page_table = generator.prefill_kwargs.pop("page_table")
    assert torch.equal(sliced_page_table, page_table[:, :17])
    assert generator.prefill_kwargs == {
        "user_id": 1,
        "last_token_idx": 1042,
        "rot_mats": rot_mats,
        "kv_cache": kv_cache,
        "deepstack_visual_embeds": deepstack_visual_embeds,
    }


def test_decode_input_update_contract():
    adapter = generator_vllm.Qwen3VLForConditionalGeneration
    assert adapter.decode_input_update_contract == 1
    assert adapter.model_capabilities["supports_async_decode"] is False


@pytest.mark.parametrize("new_deltas", [None, [0, -3, 7, 11]])
def test_decode_keeps_rope_deltas_aligned_with_compacted_batch(new_deltas):
    adapter = generator_vllm.Qwen3VLForConditionalGeneration
    generator = adapter.__new__(adapter)
    rope_setup = SimpleNamespace(batch_size=4, rope_deltas=torch.tensor([0, 5, -3, 7]))
    expected_deltas = [0, -3, 7, 5] if new_deltas is None else new_deltas
    slot_remap = [0, 2, 3, 1]

    class FakeTTGenerator:
        model = [SimpleNamespace(rope_setup=rope_setup)]

        def decode_forward(
            self, *, reload_inputs, reload_page_table, reload_sampling_params, reset_sampling_state, **kwargs
        ):
            assert reload_inputs and reload_page_table
            assert not reload_sampling_params and not reset_sampling_state
            assert kwargs["slot_remap"] is slot_remap
            return rope_setup.rope_deltas.tolist()

        def __del__(self):
            pass

    generator._ttt_generator = FakeTTGenerator()
    assert (
        generator.decode_forward(
            tokens=torch.tensor([[1], [2], [3], [4]]),
            start_pos=torch.tensor([1, 1, 1, 1]),
            rope_deltas_all_users=new_deltas,
            slot_remap=slot_remap,
            reload_inputs=True,
            reload_page_table=True,
            reload_sampling_params=False,
            reset_sampling_state=False,
        )
        == expected_deltas
    )


@pytest.mark.parametrize("sampling_params, retry_deltas", [(None, [0, -3, 7, 5]), (object(), [0, 7, 5, -3])])
def test_failed_decode_keeps_rope_deltas_in_step_with_sampling(sampling_params, retry_deltas, expect_error):
    """A failed host-sampled decode leaves the remap pending, so the retry must start from the original deltas."""
    adapter = generator_vllm.Qwen3VLForConditionalGeneration
    generator = adapter.__new__(adapter)
    rope_setup = SimpleNamespace(batch_size=4, rope_deltas=torch.tensor([0, 5, -3, 7]))

    class FakeTTGenerator:
        model = [SimpleNamespace(rope_setup=rope_setup)]
        fail = True

        def decode_forward(self, **kwargs):
            if self.fail:
                raise RuntimeError("readback failed")
            return rope_setup.rope_deltas.tolist()

        def __del__(self):
            pass

    generator._ttt_generator = FakeTTGenerator()
    kwargs = dict(tokens=None, start_pos=None, sampling_params=sampling_params, slot_remap=[0, 2, 3, 1])
    with expect_error(RuntimeError, "readback failed"):
        generator.decode_forward(**kwargs)
    generator._ttt_generator.fail = False

    assert generator.decode_forward(**kwargs) == retry_deltas
