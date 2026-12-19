# SPDX-License-Identifier: Apache-2.0
"""KV admission headroom during the TT scheduler's prefill-only phase."""

from ..tt.cache_size import BLOCK


def pages(n):
    return (n + BLOCK - 1) // BLOCK


class Admissions:
    def __init__(self, scheduler, manager):
        self.scheduler = scheduler
        self.manager = manager
        # TTScheduler removes these requests temporarily, and leaves
        # partial prefills visible as it admits each waiting request.
        self.hidden = [r for r in scheduler.running if not r.is_prefill_chunk]

    def __getattr__(self, name):
        return getattr(self.manager, name)

    def allocate_slots(self, *args, **kwargs):
        if "has_scheduled_reqs" not in kwargs:
            # Continuation of an already-admitted prompt.
            return self.manager.allocate_slots(*args, **kwargs)
        active = self.hidden + self.scheduler.running
        kwargs["has_scheduled_reqs"] = bool(active) or kwargs["has_scheduled_reqs"]
        demand = sum(
            max(0, pages(min(r.num_prompt_tokens + r.max_tokens, self.scheduler.max_model_len)) - pages(r.num_tokens))
            for r in active
        )
        # This is the engine's synchronous scheduling call, on its own
        # cache manager. Preserve the vLLM check on both full ISL and chunk.
        original = self.manager.watermark_blocks
        self.manager.watermark_blocks = max(original, min(49152 // BLOCK, demand))
        try:
            return self.manager.allocate_slots(*args, **kwargs)
        finally:
            self.manager.watermark_blocks = original


class ReserveAdmissions:
    def _schedule_prefill_only(self):
        manager = self.kv_cache_manager
        self.kv_cache_manager = Admissions(self, manager)
        try:
            return super()._schedule_prefill_only()
        finally:
            self.kv_cache_manager = manager
