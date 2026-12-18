# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Optional hybrid adapter. Requires six page tables in both prompt and decode plans."""

import os
from pathlib import Path

from .generator_vllm import Inkling2ForCausalLM as UniformAdapter
from .hybrid_layout import BLOCK, VISIT_COUNT, WINDOW, allocation, group_tables, refresh_pages, specifications


def _async_decode(generator):
    # Delay the TT import until a real worker has allocated its caches.
    from .sampler.integration import AsyncDecode

    class HybridAsyncDecode(AsyncDecode):
        def _pages(self, plan, page_table):
            refresh_pages(self.generator, plan, page_table, self.active, self.initial_positions + self.advanced)

    return HybridAsyncDecode(generator)


class Inkling2ForCausalLM(UniformAdapter):
    _HYBRID_KV_CACHE_GROUPS_ENABLED = True

    @classmethod
    def get_kv_cache_spec(cls, vllm_config):
        config = vllm_config.model_config
        if (
            config.hf_text_config.num_hidden_layers != VISIT_COUNT
            or config.get_sliding_window() != WINDOW
            or vllm_config.cache_config.block_size != BLOCK
            or vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
        ):
            raise ValueError("Hybrid Inkling requires 48 logical layers, a 1024-token window and 128-token pages")
        return specifications()

    def allocate_kv_cache_per_layer(self, per_layer_specs):
        count = allocation(per_layer_specs)
        self.cache = self.generator.allocate_cache(count, BLOCK, hybrid=True)
        self._check_cache(self.cache)
        self.async_decode = _async_decode(self.generator)
        counter_file = os.environ.get("INKLING_SAMPLING_COUNTS")
        if counter_file:
            from ..serving.counters import Counts

            self.counts = Counts(Path(counter_file))
        return self.cache

    def prefill_forward(self, *, tokens, page_table, page_tables_per_layer, **kwargs):
        tables = group_tables(page_tables_per_layer, len(tokens))
        return super().prefill_forward(tokens=tokens, page_table=tables, **kwargs)

    def decode_forward(
        self, *, page_table, page_tables_per_layer, reload_inputs=True, reload_page_table=False, **kwargs
    ):
        # The runner passes authoritative group tables on either kind of
        # refresh. Resident steps ignore stale inputs and incur no packing.
        tables = None
        if reload_inputs or reload_page_table:
            rows = len(kwargs["tokens"]) if reload_inputs else self.async_decode.width
            tables = group_tables(page_tables_per_layer, rows)
        return super().decode_forward(
            page_table=tables, reload_inputs=reload_inputs, reload_page_table=reload_page_table, **kwargs
        )
