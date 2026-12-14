# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""How much DRAM a stretch of host code takes at its worst, by sampling the allocator from another thread.

    with DramPeak(mesh) as peak:
        runtime.capture_trace(caches)          # allocates and frees its temporaries
    peak.mb                                    # the most that was allocated above the level at entry, MB a chip

The sampler reads ``ttnn.get_memory_view`` (the host's allocator books; nothing is sent to a device) whenever the
interpreter lets it run: between the ops of the sampled code, not inside one. The figure is therefore a LOWER bound
of the true peak (an allocation made and freed inside one op call is not seen), good for comparing configurations
and for sizing with a margin, not for cutting the free DRAM to the megabyte.
"""

from __future__ import annotations

import sys
import threading

import ttnn


class DramPeak:
    def __init__(self, mesh, interval_s: float = 0.0005):
        self.mesh, self.interval_s = mesh, interval_s
        self.base = self.peak = self.samples = 0
        self._stop = threading.Event()
        self._thread = None
        self._switch = None

    def _allocated(self) -> int:
        v = ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM)
        return v.total_bytes_allocated_per_bank * v.num_banks

    def _run(self):
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, self._allocated())
                self.samples += 1
            except Exception:  # (a sampler must never be the reason a build fails)
                return
            self._stop.wait(self.interval_s)

    def __enter__(self):
        self.base = self.peak = self._allocated()
        self._switch = sys.getswitchinterval()
        sys.setswitchinterval(0.0002)  # (so that the sampler runs between two ops of the main thread)
        self._thread = threading.Thread(target=self._run, name="dram-peak", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(5.0)
        sys.setswitchinterval(self._switch)
        try:
            self.peak = max(self.peak, self._allocated())
        except Exception:
            pass
        return False

    @property
    def mb(self) -> int:
        return (self.peak - self.base) >> 20
