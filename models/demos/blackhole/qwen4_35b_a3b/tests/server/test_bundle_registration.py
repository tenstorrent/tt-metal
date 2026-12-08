# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, serving venv only (skipped where vllm / vllm_tt_plugin are absent): the bundle is found through EXTRA_MODELS_DIR and resolves to the adapter class, the plugin's speculative admission accepts the
adapter's plan at B = 4 / 8 / 16 and refuses the rest, and the plugin's per-request admission answers HTTP 400 for sampled / penalty / logprob / structured requests while greedy ones pass."""

import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")
pytest.importorskip("vllm_tt_plugin")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_mtp as fk  # noqa: E402

fk.ensure_spec_decode()
from vllm import ModelRegistry  # noqa: E402
from vllm.exceptions import VLLMValidationError  # noqa: E402
from vllm.sampling_params import SamplingParams, StructuredOutputsParams  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.adapter import Qwen4MTPForCausalLM  # noqa: E402

ARCH = "TTQwen4MoeForConditionalGeneration"
BLACKHOLE_DIR = Path(__file__).resolve().parents[3]  # models/demos/blackhole


@pytest.fixture(scope="module")
def registered():
    import os

    from vllm_tt_plugin import model_registry

    old = {k: os.environ.get(k) for k in ("EXTRA_MODELS_DIR", "TT_VLLM_BUILTIN_MODELS")}
    os.environ["EXTRA_MODELS_DIR"], os.environ["TT_VLLM_BUILTIN_MODELS"] = str(BLACKHOLE_DIR), "0"
    try:
        model_registry.register_tt_models()
        yield ModelRegistry.models[ARCH]
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def test_bundle_registers_tt_prefixed_arch_and_loads_the_adapter(registered):
    assert registered.load_model_cls() is Qwen4MTPForCausalLM


def spec_config(k=1, model="vllm_tt_plugin.model_owned_drafter"):
    return SimpleNamespace(custom_method="custom_class", method=None, model=model, num_speculative_tokens=k)


@pytest.mark.parametrize("B", [4, 8, 16])
def test_plugin_admits_the_plan(B):
    from vllm_tt_plugin.spec_admission import resolve_speculative_plan

    for k in (1, 3):
        plan = resolve_speculative_plan(
            SimpleNamespace(speculative_config=spec_config(k)),
            Qwen4MTPForCausalLM,
            Qwen4MTPForCausalLM.model_capabilities,
            B,
        )
        assert (plan.effective_k, plan.accept_modes, plan.supports_narrow_decode) == (1, ("argmax_ids",), False)


@pytest.mark.parametrize("B", [1, 2, 5, 12, 24, 32])
def test_plugin_refuses_other_batches(B, expect_error):
    from vllm_tt_plugin.spec_admission import resolve_speculative_plan

    with expect_error(ValueError, "validated MTP V2 ring batches"):
        resolve_speculative_plan(
            SimpleNamespace(speculative_config=spec_config()),
            Qwen4MTPForCausalLM,
            Qwen4MTPForCausalLM.model_capabilities,
            B,
        )


def test_plugin_refuses_a_wrong_drafter_marker_and_a_missing_speculative_config(expect_error):
    from vllm_tt_plugin.spec_admission import resolve_speculative_plan

    with expect_error(ValueError, "model_owned_drafter"):
        resolve_speculative_plan(
            SimpleNamespace(speculative_config=spec_config(model="x.y")),
            Qwen4MTPForCausalLM,
            Qwen4MTPForCausalLM.model_capabilities,
            4,
        )
    assert (
        resolve_speculative_plan(
            SimpleNamespace(speculative_config=None), Qwen4MTPForCausalLM, Qwen4MTPForCausalLM.model_capabilities, 4
        )
        is None
    )


@pytest.fixture
def launch():
    """A speculating launch of the adapter as TTPlatform.validate_request sees it (the request-time config holds the admitted plan)."""
    from vllm_tt_plugin import platform as plat
    from vllm_tt_plugin.spec_admission import resolve_speculative_plan

    plan = resolve_speculative_plan(
        SimpleNamespace(speculative_config=spec_config()),
        Qwen4MTPForCausalLM,
        Qwen4MTPForCausalLM.model_capabilities,
        8,
    )
    cfg = SimpleNamespace(
        additional_config={"_tt_spec_plan": dataclasses.asdict(plan), "tt": {"sample_on_device_mode": "all"}},
        parallel_config=SimpleNamespace(data_parallel_size=1),
        speculative_config=spec_config(),
    )
    token = plat._tt_request_vllm_config.set(cfg)
    yield plat.TTPlatform
    plat._tt_request_vllm_config.reset(token)


INPUTS = {"prompt_token_ids": [1, 2, 3]}


def test_greedy_requests_pass_even_with_the_models_default_top_k_top_p(launch):
    launch.validate_request(
        INPUTS, SamplingParams(temperature=0.0, top_k=20, top_p=0.95, max_tokens=16)
    )  # generation_config top_k 20 / top_p 0.95 under --override-generation-config temperature 0
    launch.validate_request(INPUTS, SamplingParams(temperature=0.0, max_tokens=16))


@pytest.mark.parametrize(
    "kw",
    [
        dict(temperature=0.7),
        dict(
            temperature=1.0, top_k=20, top_p=0.95
        ),  # the checkpoint's own generation_config defaults when not overridden
        dict(temperature=0.0, presence_penalty=0.5),
        dict(temperature=0.0, frequency_penalty=0.5),
        dict(temperature=0.0, repetition_penalty=1.1),
        dict(temperature=0.0, logprobs=1),
        dict(temperature=0.0, logit_bias={5: 1.0}),
        dict(temperature=0.0, min_tokens=3),
        dict(temperature=0.0, bad_words=["x"]),
    ],
)
def test_sampled_penalty_logprob_requests_get_a_400(launch, kw, expect_error):
    with expect_error(VLLMValidationError, "cannot serve this request"):
        launch.validate_request(INPUTS, SamplingParams(max_tokens=16, **kw))


def test_structured_output_request_gets_a_400(launch, expect_error):
    with expect_error(VLLMValidationError, "cannot serve this request"):
        launch.validate_request(
            INPUTS,
            SamplingParams(
                temperature=0.0, max_tokens=16, structured_outputs=StructuredOutputsParams(json_object=True)
            ),
        )


def test_vllm_model_checks_pass_on_the_adapter_class():
    """The startup-time class checks of vLLM 0.34 (interfaces_base: __init__ takes vllm_config, embed_input_ids, forward(input_ids, positions), compute_logits) and the model info vLLM caches per class."""
    from vllm.model_executor.models import interfaces_base as ib
    from vllm.model_executor.models.registry import _ModelInfo

    assert ib._check_vllm_model_init(
        Qwen4MTPForCausalLM
    )  # needs **kwargs: this is what a bare-arch registration trips on
    assert ib.is_vllm_model(Qwen4MTPForCausalLM) and ib.is_text_generation_model(Qwen4MTPForCausalLM)
    assert not ib.is_pooling_model(Qwen4MTPForCausalLM)
    info = _ModelInfo.from_model_cls(Qwen4MTPForCausalLM)
    assert info.is_text_generation_model and not (
        info.is_pooling_model
        or info.supports_multimodal
        or info.supports_pp
        or info.is_hybrid
        or info.is_attention_free
        or info.has_inner_state
    )


def test_the_registered_class_is_inspected_in_vllms_subprocess(registered):
    """``inspect_model_cls`` of the TT-prefixed registration runs the class inspection in a fresh interpreter (what the engine startup does for an unseen class)."""
    info = registered.inspect_model_cls()
    assert info.is_text_generation_model and not info.is_pooling_model
