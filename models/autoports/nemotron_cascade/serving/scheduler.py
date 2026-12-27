# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Keep reusable attention KV and recurrent snapshots on the same prefill path."""

import os

from vllm_tt_plugin.scheduler import TTScheduler

from ..tt.prefix import isolated_page


class CascadeScheduler(TTScheduler):
    """Restrict published KV hashes to full blocks of the original prompt."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.short_burst = os.getenv("CASCADE_SHORT_BURST", "1") == "1" and self._decode_interleave._decode_steps == 3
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
        isolated = isolated_page()

        def publish_prompt(request, num_computed_tokens):
            # An isolated one-page request has no reusable Mamba boundary.
            # Its attention page could otherwise win an oldest-hash lookup
            # for a later long request's snapshot of those same tokens.
            # An input stream can append tokens to an existing session
            # and change num_prompt_tokens. Keep its private KV out of
            # the pool across the whole stream. Streaming an HTTP response
            # has no input updates and retains normal prefix behavior.
            if isolated and (request.num_prompt_tokens <= 128 or request.resumable):
                return
            return publish(request, min(num_computed_tokens, request.num_prompt_tokens))

        coordinator.cache_blocks = publish_prompt

    def _schedule_default_mode(self, has_pending_prefill, has_running_decode):
        if self.short_burst and has_pending_prefill and has_running_decode:
            policy = self._decode_interleave
            if not policy._decode_run:
                # Pick once per insertion. Stay within the plugin policy's
                # state machine, including empty steps and cleanup releases.
                policy._decode_steps = 3
                if policy._prefill_run >= policy._prefill_steps and len(self.running) == 2:
                    a, b = self.running
                    pre, old = (a, b) if a.is_prefill_chunk else (b, a)
                    if pre.is_prefill_chunk and not old.is_prefill_chunk:
                        # Consider only work left after prefix clipping and
                        # the first chunk, never a waiting request's full input.
                        # Six solo steps take at most about half the time
                        # of a 1024-token prefill at the measured rates.
                        blocks = (pre.num_tokens - pre.num_computed_tokens) // 1024
                        remaining = old.max_tokens - old.num_output_tokens
                        if 0 < remaining <= 6 * blocks:
                            policy._decode_steps = 12
        return super()._schedule_default_mode(has_pending_prefill, has_running_decode)
