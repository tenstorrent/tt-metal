# SPDX-License-Identifier: Apache-2.0
"""Idle short-request admission via the TT plugin's scheduler extension."""

import os
import time

from vllm_tt_plugin.scheduler import TTScheduler, TTSchedulingMode

from .burst import BurstWindow, cold_limit, counter, finish_limit
from .cohort import Admission
from .reserve import ReserveAdmissions


class BurstScheduler(TTScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hint = counter()
        self.burst = BurstWindow(int(os.environ["NEMO_PACK_PREFILL"]), int(os.environ["NEMO_COALESCE_MS"]))

    def schedule(self, throttle_prefills=False):
        if (
            self.running
            or self.kv_holding_waiting
            or self.finished_req_ids
            or self._forced_mode != TTSchedulingMode.DEFAULT
            or self._deferred_prefill is not None
            or self._unreleased_step is not None
        ):
            self.burst.deadline = None
        elif self.burst.hold(time.monotonic_ns(), self.waiting, self.hint[0]):
            # No running rows. Use the plugin's ordinary no-admission
            # path so EngineCore can drain arrivals on its next iteration.
            self.set_forced_mode(TTSchedulingMode.DECODE_ONLY)
            try:
                return super().schedule(throttle_prefills)
            finally:
                self.set_forced_mode(TTSchedulingMode.DEFAULT)
        return super().schedule(throttle_prefills)


class FinishScheduler(BurstScheduler):
    """Keep the plugin's phase selection, async handoff and progress tracking."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cold_finish = os.getenv("NEMO_COLD_FINISH") == "1"

    def insertion(self, default, issued):
        if self.cold_finish and len(self.running) == 1 and not self.kv_holding_waiting:
            return cold_limit(self.running, self.waiting, default, issued)
        return finish_limit(self.running, default, issued)

    def _schedule_default_mode(self, has_pending_prefill, has_running_decode):
        if not has_pending_prefill or not has_running_decode:
            return super()._schedule_default_mode(has_pending_prefill, has_running_decode)
        policy = self._decode_interleave
        original = policy._decode_steps
        policy._decode_steps = self.insertion(original, policy._decode_run)
        try:
            return super()._schedule_default_mode(has_pending_prefill, has_running_decode)
        finally:
            policy._decode_steps = original


class CohortScheduler(FinishScheduler):
    """Vary decode steps between admissions using an ordered snapshot of the waiting queue."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.admission = Admission()

    def insertion(self, default, issued):
        fallback = super().insertion(default, issued)
        if self.kv_holding_waiting or fallback != default:
            self.admission = Admission()
            return fallback
        return self.admission.allowance(self.running, self.waiting, default, issued)


class ReserveScheduler(ReserveAdmissions, TTScheduler):
    """Include active decode rows in the prompt admission watermark."""
