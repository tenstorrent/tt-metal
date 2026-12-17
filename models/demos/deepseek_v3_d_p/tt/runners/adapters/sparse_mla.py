# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

"""Base for sparse attention tests using a hand-built HF configuration."""

from __future__ import annotations


from models.demos.common.prefill.adapter import PrefillRunParams
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mla import MLAPrefillAdapter


class SparseMLAPrefillAdapter(MLAPrefillAdapter):
    """Shared base for the DSA (sparse-attention) test variants.

    Serving is not wired: the HF config comes from a hand-built ``config_builder`` (AutoConfig
    can't load these model types) and the KV/runtime methods raise. Subclasses set the identity
    attributes and ``config_builder``.
    """

    supports_pretrained = False
    pretrained_mla_layer = None  # no reachable checkpoint, hence no MLA weights and no GPU trace
    # No golden prefill trace: these variants are exercised only by the sparse-MLA reference
    # tests, which build their own traces. Set explicitly so ``.prefill_trace_default`` is always
    # readable (the base declares it annotation-only).
    prefill_trace_default = None
    # Serving weight roots are unused (no runtime). Empty so an accidental read yields an obvious
    # empty path rather than an AttributeError.
    hf_model_default = ""
    ttnn_cache_default = ""

    def load_hf_config(self):
        """Return the hand-built HF-attribute config. ``AutoConfig`` (the base implementation)
        can't load these unregistered model types, so we go through ``config_builder`` — the same
        object conftest's ``config_only`` path resolves to."""
        return self.config_builder()

    def allocate_kv_cache(self, *, mesh_device, hf_config, params: PrefillRunParams):
        raise NotImplementedError(f"{self.name}: sparse-attention prefill serving not wired (test-only variant)")

    def build_runtime(self, *, mesh_device, hf_config, params: PrefillRunParams):
        raise NotImplementedError(f"{self.name}: sparse-attention prefill serving not wired (test-only variant)")
