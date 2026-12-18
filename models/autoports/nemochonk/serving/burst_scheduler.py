# SPDX-License-Identifier: Apache-2.0
"""Idle short-request admission via the TT plugin's scheduler extension."""

import os
import time

from vllm_tt_plugin.scheduler import TTScheduler, TTSchedulingMode

from .burst import BurstWindow, counter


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
