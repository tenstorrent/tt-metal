# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

__all__ = (
    "ModelCapabilitiesError",
    "ModelCapabilitiesMixin",
    "ModelCapabilitiesWarning",
)

import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Literal, TypedDict

# Maximum number of tokens that can simultaneously occupy the KV cache
# across all concurrent users. This fallback applies to model/device
# configurations not covered by a model-specific override.
# Derived from the default branch of the per-model KV-cache rules in
# the TT vLLM worker (tenstorrent/vllm#315).
# See also: https://github.com/tenstorrent/vllm/issues/315
FALLBACK_MAX_TOKENS_ALL_USERS = 131_072


class ModelCapabilitiesError(ValueError):
    """A model declares incompatible capabilities."""

    def __init__(self, model_name: str, reason: str) -> None:
        super().__init__(model_name, reason)

    def __str__(self) -> str:
        model_name, reason = self.args
        return f"`{model_name}`, unsupported capability: {reason}"


class ModelCapabilitiesWarning(UserWarning):
    """A model declares potentially unsupported capabilities."""


class ModelCapabilities(TypedDict, total=False):
    """Keys and value types a generator can declare in ``model_capabilities``.

    Every capability is optional. This type supplies no defaults.
    """

    # region Prefill and KV cache
    #: Resume a prompt after a cached prefix at a nonzero start position.
    supports_prefix_caching: bool
    #: Confirm reusable tokens via confirm_prefix_cache_hit. Requires prefix caching.
    confirms_prefix_cache_hits: bool
    #: Process a prompt across scheduler steps, independently of prefix caching.
    supports_chunked_prefill: bool
    #: Resume prefill at a token offset inside a KV block.
    supports_prefill_resume_inside_kv_block: bool
    #: Resume a multimodal prompt after a cache hit or earlier chunk.
    supports_multimodal_prefill_resume: bool
    #: Split a multimodal item across chunks. Requires multimodal prefill resume.
    supports_chunked_multimodal_input: bool
    #: Accept next_token_ids for the token following each intermediate prompt chunk.
    prefill_next_token_ids: bool
    #: Positive SDPA query chunk size when the generator cannot derive resume alignment.
    resumed_prefill_token_alignment: int
    #: Granite's device chunking flag. The plugin schedules chunks via supports_chunked_prefill.
    supports_device_chunked_prefill: bool
    # endregion

    # region Decode and sampling
    #: Split decode submission from asynchronous output readback.
    supports_async_decode: bool
    #: Sample tokens directly from device logits.
    supports_sample_on_device: bool
    #: Largest exact stochastic top_k on device. Zero routes stochastic rows to the host.
    #: With device grammar enabled, limits above 32 trigger a warning.
    max_device_top_k: int
    #: Sample unfiltered rows across the full vocabulary on supported meshes.
    #: Requires device sampling and max_device_top_k. Seeds, logprobs and filtered
    #: stochastic rows keep the batch subject to the top-k limit.
    supports_device_full_vocab_sampling: bool
    #: Apply sampling penalties on device.
    supports_device_penalties: bool
    #: Defer decode sampling until the packed grammar mask arrives. Requires device
    #: sampling and single-token output. The loaded model confirms device_grammar_enabled.
    supports_device_grammar: bool
    #: Return only the requested host logits rows, in sample_rows order.
    supports_compact_host_logits: bool
    #: Transfer only sample_rows from device. Requires compact host logits.
    supports_selective_host_readback: bool
    # endregion

    # region Speculative decoding
    #: Provide spec_plan to negotiate speculative execution with the runtime.
    supports_spec_decode: bool
    #: Features available to the requested drafting method. List each at most once.
    spec_requirements: Sequence[Literal["device_propose", "hidden_feed", "drafter_scores", "paged_drafter_cache"]]
    #: How the drafter receives hidden state. At least one mode is required for hidden_feed.
    spec_hidden_handoff: Sequence[Literal["on_device", "roundtrip"]]
    #: Return device samples for each argmax_ids verification column. Requires device sampling.
    spec_ids_are_sampled: bool
    #: Defer verification sampling for per-column token masks. Requires spec_ids_are_sampled.
    supports_spec_device_mask: bool
    #: Read verification results asynchronously and retain hidden state through proposal.
    supports_async_spec_decode: bool
    #: Verify from an unread predecessor. Requires asynchronous speculative decoding.
    supports_chained_spec_verify: bool
    #: Prefill while one verification result remains unread. Requires asynchronous speculative decoding.
    supports_prefill_over_pending_spec: bool
    # endregion

    # region Block output and pipeline stages
    #: Tokens committed per step. The plugin assumes one. Larger values select
    #: block output, incompatible with prefix caching, max_device_top_k and device grammar.
    output_tokens_per_step: int
    #: Emit blocks only for a single active request. Requires output_tokens_per_step > 1.
    tt_adaptive_block_output: bool
    #: Prompt limit in tokens. A nonzero limit requires adaptive blocks. Zero means unlimited.
    tt_adaptive_block_max_prompt_tokens: int
    #: KV positions touched per block, including verification. Zero means unspecified.
    #: A nonzero extent must cover at least output_tokens_per_step positions.
    tt_block_kv_extent_tokens: int
    #: Accept a stage_inputs payload per prefill row outside lane mode.
    supports_stage_inputs: bool
    #: Expose pop_stage_outputs after decode. Requires synchronous single-token
    #: execution without lanes or speculation.
    supports_stage_outputs: bool
    # endregion

    # region Device setup and data-parallel lanes
    #: Accept a trace_mode argument from the runtime.
    accepts_trace_mode: bool
    #: Keyword arguments for ttnn.set_fabric_config, resolved before opening the mesh.
    fabric_config: Mapping[str, object] | None
    #: Run data-parallel ranks as lanes sharing one mesh and process.
    folds_dp_into_lanes: bool | Callable[[], bool]
    #: Advertised prompts per lane in a grouped prefill. Zero disables the declaration.
    lane_prefill_group: int | Callable[[], int]
    #: Route prefill prompts to lanes in parallel.
    lane_prefill_router: bool | Callable[[], bool]
    #: Prompts per lane the prefill router handles per call.
    lane_prefill_prompts: int | Callable[[], int]
    # endregion


class ModelCapabilitiesMixin:
    """Declare generator capabilities and the shared KV-cache budget.

    When implementing a generator, subclass this mixin and define the capabilities of
    the model. ``ModelCapabilities`` declares all the capability keys and value types.
    Only the capabilities declared in the generator will be available - no defaults.

    TODO: Migrate generators that still declare ``model_capabilities`` without
          inheriting this mixin.

    Example:

    >>> class Gemma4Generator(ModelCapabilitiesMixin):
    ...     model_capabilities = {
    ...         "max_device_top_k": 32,
    ...         "supports_sample_on_device": True}
    >>> Gemma4Generator.model_capabilities
    {"max_device_top_k": 32, "supports_sample_on_device": True}

    >>> class Qwen3_8Generator(ModelCapabilitiesMixin):
    ...     model_capabilities = {"supports_device_grammar": True}
    ModelCapabilitiesError                    Traceback (most recent call last)
    ...
    ModelCapabilitiesError: `Qwen3_8Generator`, unsupported capability:
    `supports_device_grammar=True` requires `supports_sample_on_device=True`.
    """

    model_capabilities: ModelCapabilities

    def __init_subclass__(cls, **kwargs) -> None:
        """Validate capability combinations and support.

        NOTE: Currently, ``vllm-tt-plugin`` declares capability constraints;
              however, model-specific and common rules should naturally go here.
        TODO: This hook currently checks only device-grammar constraints.
              Extend it to cover other capability combinations.
        """
        super().__init_subclass__(**kwargs)

        caps = getattr(cls, "model_capabilities", {})
        if not caps:
            return

        # region Device-grammar capability constraints
        supports_device_grammar = caps.get("supports_device_grammar")
        supports_sample_on_device = caps.get("supports_sample_on_device")

        if supports_device_grammar and not supports_sample_on_device:
            raise ModelCapabilitiesError(
                cls.__name__,
                "`supports_device_grammar=True` requires `supports_sample_on_device=True`.",
            )

        max_device_top_k = caps.get("max_device_top_k")

        if supports_device_grammar and max_device_top_k is not None and max_device_top_k > 32:
            warnings.warn(
                (
                    f"`{cls.__name__}` declares `supports_device_grammar=True` with "
                    f"`max_device_top_k={max_device_top_k}`. Verify that the device sampler "
                    "honors `top_k` above 32 without clamping or rejecting requests."
                ),
                category=ModelCapabilitiesWarning,
                stacklevel=2,
            )
        # endregion

    @classmethod
    def get_max_tokens_all_users(cls, **kwargs) -> int:
        """Returns the fallback all-user KV-cache token capacity.

        Used when no model- or device-specific override applies.
        """
        return FALLBACK_MAX_TOKENS_ALL_USERS
