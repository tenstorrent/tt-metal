# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Persistent sampling controls shared by prefill and decode."""

from __future__ import annotations

import secrets

from loguru import logger

import ttnn

try:
    from ttnn._full_vocab_sampling import SamplingState, sample_full_vocab
except ModuleNotFoundError as exc:
    # Older TTNN wheels can still run the bounded sampler.
    if exc.name != "ttnn._full_vocab_sampling":
        raise
    SamplingState = sample_full_vocab = None


def clamp_top_k(sampler) -> bool:
    """Only the bounded sampler needs the formatter to cap the requested k."""
    return getattr(sampler, "ttnn_sampler", None) is None and not getattr(sampler, "full_vocab_enabled", False)


def _current_vllm_config():
    # Standalone model tests and demos can use the shared sampler without vLLM.
    try:
        from vllm.config import get_current_vllm_config_or_none
    except ImportError:
        return None
    return get_current_vllm_config_or_none()


def vllm_sampling_mode(*, standalone=None):
    """Distinguish a standalone adapter from a vLLM engine that selected CPU sampling."""
    config = _current_vllm_config()
    if config is None:
        return standalone
    return (config.additional_config or {}).get("tt", {}).get("sample_on_device_mode")


def log_sampler_selection(adapter, mode, sampler, reason):
    """Report the load-time choice once, outside the serving loop."""
    logger.info(f"{type(adapter).__name__} sample_on_device_mode={mode!r} sampler={sampler} ({reason})")


def configure_vllm_sampling(adapter, models, max_batch_size: int, *, decode_only: bool = False) -> None:
    """Install the shared sampler before warmup, keeping the class default for other instances."""
    mode = vllm_sampling_mode(standalone=None if decode_only else "all")
    if decode_only and mode == "all":
        raise ValueError(f"{type(adapter).__name__} returns prefill logits. Use sample_on_device_mode='decode_only'.")
    if mode is None:
        log_sampler_selection(adapter, mode, "host", "no device sampling mode in the active vLLM configuration")
        return
    if any(not getattr(model, "_supports_on_device_sampling", False) or model.sampling is None for model in models):
        adapter.model_capabilities = {**adapter.model_capabilities, "supports_sample_on_device": False}
        adapter.model_capabilities.pop("supports_device_grammar", None)
        adapter._device_grammar_available = False
        log_sampler_selection(adapter, mode, "host", "model has no device sampler")
        return
    # vLLM assigns different seeds to children of one request. Independent
    # requests with the same seed must agree on both bounded and wide layouts.
    for model in models:
        model.sampling.seed_manager.salt_duplicate_seeds = False
    if len(models) != 1:
        log_sampler_selection(adapter, mode, "bounded", f"expected one model, got {len(models)}")
        return
    model = models[0]
    # The output must match the feedback buffer. Qwen3.6 pads logits to 32
    # and reads back IDs separately, even for a smaller decode bucket.
    if max_batch_size != 32 and getattr(model, "_tt_supports_decode_token_feedback", True):
        log_sampler_selection(adapter, mode, "bounded", f"token feedback needs 32 slots, got {max_batch_size}")
        return
    if model.sampling.can_sample_full_vocab():
        model.sampling.enable_full_vocab_sampling()
        adapter.model_capabilities = adapter.model_capabilities.copy()
        del adapter.model_capabilities["max_device_top_k"]
        log_sampler_selection(adapter, mode, "FullVocabSampler", "compatible sampler and layout")
    else:
        log_sampler_selection(adapter, mode, "bounded", "incompatible sampler or layout")


class FullVocabSampler:
    """Stage controls before the caller captures or replays a sampling trace.

    SeedManager supplies a fresh position-specific seed for explicit requests.
    For unseeded requests TTNN advances the counter on device until the next
    reset. A reload without new seeds starts independent unseeded streams.
    """

    @staticmethod
    def supports_layout(device, *, vocab_size, padded_vocab_size):
        return SamplingState is not None and SamplingState.supports_layout(
            device, vocab_size=vocab_size, padded_vocab_size=padded_vocab_size
        )

    def __init__(self, device, vocab_size, padded_vocab_size):
        if SamplingState is None:
            raise RuntimeError("FullVocabSampler requires a TTNN build with ttnn._full_vocab_sampling")
        self.states = {
            short: SamplingState(
                device, vocab_size=vocab_size, shard_width=padded_vocab_size // device.get_num_devices(), short=short
            )
            for short in (False, True)
        }
        self.warmup = {short: state.for_warmup() for short, state in self.states.items()}
        self.state = self.states[False]
        self.set_params([1] * 32, [1.0] * 32, [1.0] * 32)

        # Both TTNN states start with all rows active and greedy controls.
        self.dirty = False
        self.active = [True] * 32

    def set_params(self, k, p, inverse_temperature, *, min_p=None):
        # The common model formatter encodes greedy as k=1, p=0, inverse temperature=1.
        # Half the smallest positive FP32 subnormal rounds to zero (ties to
        # even). Handle Python cutoffs here before TTNN converts the controls
        # to FP32 and rejects a zero cutoff.
        self.k = [1 if 0.0 <= float(prob) <= 2.0**-150 else int(limit) for limit, prob in zip(k, p, strict=True)]
        self.p = [1.0 if limit == 1 else float(value) for limit, value in zip(self.k, p, strict=True)]
        self.temperature = [
            0.0 if limit == 1 or inv == 0 else 1.0 / float(inv)
            for limit, inv in zip(self.k, inverse_temperature, strict=True)
        ]
        # Scattering a plugin batch without min_p restores the scalar default.
        if min_p is None:
            min_p = 0.0
        self.min_p = [float(min_p)] * len(self.k) if isinstance(min_p, (int, float)) else list(min_p)
        self.dirty = True

    def prepare(self, seeds, active_slots, *, prefill=False, counters=None):
        """Populate the persistent buffer before an outer prefill trace or a decode trace."""
        # MAX_UINT32 asks the old sampler to stop reseeding. TTNN already advances
        # its own counters, so that transition needs no host-to-device upload.
        fresh = seeds is not None and any(seed != 0xFFFFFFFF for seed in seeds)
        active = [True] * 32 if active_slots is None else [False] * 32
        if active_slots is not None:
            for slot in active_slots:
                active[slot] = True
        # Prefill is itself captured outside SamplingGenerator. Use one fixed
        # program even when a later request changes its k on the same trace.
        short = not prefill and SamplingState.short_eligible(top_k=self.k, temperature=self.temperature)
        if not self.dirty and not fresh and self.active == active and self.state.short == short:
            return
        self.state = self.states[short]
        self.state.update(
            top_k=self.k,
            top_p=self.p,
            temperature=self.temperature,
            min_p=self.min_p,
            seeds=list(seeds) if fresh else [secrets.randbits(32) for _ in range(32)],
            counters=[0] * 32 if counters is None else counters,
            active=active,
        )
        self.active = active
        self.dirty = False

    def sample(self, logits, output):
        if logits.dtype != ttnn.bfloat16:
            logits = ttnn.typecast(logits, ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        else:
            logits = ttnn.to_memory_config(logits, ttnn.DRAM_MEMORY_CONFIG)
        return sample_full_vocab(logits, self.state, output_tensor=output)
