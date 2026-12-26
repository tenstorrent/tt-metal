# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Keep reusable attention KV and recurrent snapshots on the same prefill path."""

from vllm_tt_plugin.scheduler import TTScheduler


class CascadeScheduler(TTScheduler):
    """Restrict published KV hashes to full blocks of the original prompt."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.kv_cache_manager.enable_caching:
            return
        # The pinned vLLM calls this coordinator from both allocate_slots and
        # cache_blocks. It keeps the oldest duplicate for an identical hash.
        # Decoding a reply and then prefilling it on the next chat turn can
        # produce distinct KV for that hash. Reuse of an earlier decode page
        # with a newer prefill snapshot would silently mix the two paths.
        # Scope the cap to this engine instance. Live decode still owns and
        # attends its full page table, including all of its generated tokens.
        coordinator = self.kv_cache_manager.coordinator
        publish = coordinator.cache_blocks

        def publish_prompt(request, num_computed_tokens):
            return publish(request, min(num_computed_tokens, request.num_prompt_tokens))

        coordinator.cache_blocks = publish_prompt
