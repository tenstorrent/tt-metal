# SPDX-License-Identifier: Apache-2.0
"""Diagnostic adapter for the fixed B8 prompt-only retirement experiment."""

import os

from ..tt.cache_size import CacheSize
from .adapter import NemoChonkForCausalLM


def observe_aborts(manager, audit):
    # The frontend removes a disconnected stream from its output processor
    # before the normal completion metrics are updated. Observe actual frees
    # only for audited IDs in this dedicated UniProc diagnostic process.
    def observe(original):
        def called(self, request):
            result = original(self, request)
            if request.request_id in audit.seen and request.status.name == "FINISHED_ABORTED":
                audit.record(event="abort", request=request.request_id)
            return result

        return called

    # Async scheduling may detach pages now and free them after a fence.
    originals = {name: getattr(manager, name) for name in ("free", "pop_blocks_for_free")}
    hooks = {name: observe(original) for name, original in originals.items()}
    for name, hook in hooks.items():
        setattr(manager, name, hook)

    def release():
        for name, hook in hooks.items():
            if getattr(manager, name) is hook:
                setattr(manager, name, originals[name])

    return release


class RetirementProbe(NemoChonkForCausalLM):
    release_abort_audit = None

    def release_persistent_capture(self):
        if self.release_abort_audit:
            self.release_abort_audit()
            self.release_abort_audit = None
        super().release_persistent_capture()

    def allocate_kv_cache(self, shape, dtype, num_layers):
        required = dict(
            VLLM_SERVER_DEV_MODE="1",
            NEMO_PREFIX_PROMPT_ONLY="1",
            NEMO_RESUME_HIT_CAP="1",
            NEMO_REPLAY_GENERATED="1",
            NEMO_STANDIN="0",
            NEMO_KV_TOKENS="524288",
            NEMO_PREFIX_SLOTS="32",
            NEMO_PREFIX_RETIRE="0",
            NEMO_PREFIX_TAIL="0",
            NEMO_PREFIX_GENERATED="0",
            NEMO_PACK_PREFILL="0",
            NEMO_PREFILL_1024="1",
            NEMO_PREFILL_256="0",
        )
        mode = os.getenv("NEMO_RETIRE_PROBE")
        if (
            mode not in ("control", "retire")
            or any(os.getenv(k) != v for k, v in required.items())
            or os.getenv("NEMO_PREFILL_CHUNK")
        ):
            raise ValueError("Invalid retirement probe configuration")
        if (self.capacity, self.generator.max_seq_len, self.prefix_slots, shape[0] * shape[2]) != (
            8,
            131072,
            32,
            CacheSize(524288, 8).slots,
        ):
            raise ValueError("Invalid retirement probe geometry")
        cache = super().allocate_kv_cache(shape, dtype, num_layers)
        prefix = self.generator.prefix
        if prefix.retire or prefix.generated or prefix.tail or not self.release_kv_gate or prefix.store.capacity != 32:
            raise RuntimeError("Unexpected prompt cache policy")
        if self.page_audit:
            from vllm.v1.core.kv_cache_manager import KVCacheManager

            self.release_abort_audit = observe_aborts(KVCacheManager, self.page_audit)
        prefix.retire = mode == "retire"
        print("B8 single-reader retirement probe", mode, flush=True)
        return cache
