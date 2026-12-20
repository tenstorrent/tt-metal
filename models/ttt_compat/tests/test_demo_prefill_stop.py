# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.parametrize(
    "first_tokens, stop_at_eos, decode_steps, expected",
    [
        ([1, 1], True, 0, ["0", "0"]),
        ([1, 2], True, 2, ["0", "0,2,3,3"]),
        ([1, 2], False, 2, ["0,1,3,3", "0,2,3,3"]),
    ],
    ids=["all-stop", "one-stops", "stopping-disabled"],
)
def test_demo_prefill_stop(first_tokens, stop_at_eos, decode_steps, expected, monkeypatch):
    from models.ttt_compat.demo import simple_text_demo as demo

    batch_size = len(first_tokens)
    prompts = [[0] for _ in first_tokens]
    tokenizer = SimpleNamespace(stop_tokens={1}, all_special_ids={1}, decode=lambda ids: ",".join(map(str, ids)))
    model_args = SimpleNamespace(
        max_context_len=128, base_model_name="test", device_name="N150", encode_prompt=lambda *args, **kwargs: [0]
    )
    model = SimpleNamespace(_supports_on_device_sampling=False)
    generator = Mock()
    generator.prefill_forward_text.return_value = torch.nn.functional.one_hot(torch.tensor(first_tokens)[:, None], 4)
    generator.decode_forward.return_value = (None, None)
    request = SimpleNamespace(
        config=SimpleNamespace(getoption=lambda name: None),
        node=SimpleNamespace(callspec=SimpleNamespace(id="ci-eval-32-prefill-stop")),
    )

    prefill_inputs = ([torch.tensor(prompt) for prompt in prompts], prompts, [1] * batch_size, [1] * batch_size)
    monkeypatch.setenv("HF_MODEL", "")
    monkeypatch.setenv("MESH_DEVICE", "N150")
    monkeypatch.setattr(demo, "hf_max_context_len", lambda: None)
    monkeypatch.setattr(
        demo, "prepare_generator_args", lambda **kwargs: ([model_args], [model], None, None, tokenizer, None, 1, [0])
    )
    monkeypatch.setattr(demo, "preprocess_inputs_prefill", lambda *args, **kwargs: prefill_inputs)
    monkeypatch.setattr(demo, "Generator", lambda *args, **kwargs: generator)
    monkeypatch.setattr(demo, "sample_host", lambda *args, **kwargs: (None, torch.full((batch_size, 1, 1), 3)))
    monkeypatch.setattr(demo, "determine_device_name", lambda device: "N150")
    monkeypatch.setattr(demo, "resolve_perf_targets", lambda **kwargs: None)
    monkeypatch.setattr(demo.test_demo_text, "batch32_outputs", [], raising=False)

    demo.test_demo_text(
        input_prompts=["prompt"],
        instruct=False,
        repeat_batches=1,
        max_seq_len=128,
        batch_size=batch_size,
        max_generated_tokens=2,
        paged_attention=False,
        page_params={},
        sampling_params={"temperature": 0, "top_p": 1},
        optimizations=None,
        stop_at_eos=stop_at_eos,
        mesh_device=None,
        is_ci_env=False,
        is_ci_v2_env=False,
        ci_only=False,
        data_parallel=1,
        reset_seeds=None,
        request=request,
        token_accuracy=False,
        stress_test=False,
        enable_trace=False,
        model_location_generator=None,
        num_layers=1,
        mode="full",
        use_prefetcher=False,
    )

    assert generator.decode_forward.call_count == decode_steps
    assert demo.test_demo_text.batch32_outputs == [expected]
