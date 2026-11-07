# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Trace capture lifecycle for sparse prefill bring-up."""

import ttnn


class PrefillCapture:
    def __init__(self, mesh):
        self.mesh = mesh
        self.trace_id = None
        self.output = None

    def capture(self, run):
        """Capture a previously compiled, fixed-shape device computation.

        The caller must ensure persistent inputs, replay-safe state,
        and stable addresses for all device buffers.
        """
        if self.trace_id is not None:
            raise RuntimeError("A prefill trace is already captured")

        trace_id = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        try:
            output = run()
        except BaseException:
            # Close capture before propagating failure.
            ttnn.end_trace_capture(self.mesh, trace_id, cq_id=0)
            ttnn.release_trace(self.mesh, trace_id)
            raise
        else:
            ttnn.end_trace_capture(self.mesh, trace_id, cq_id=0)

        self.trace_id = trace_id
        self.output = output
        return output

    @property
    def is_captured(self):
        return self.trace_id is not None

    def replay(self, blocking=False):
        if self.trace_id is None:
            raise RuntimeError("No prefill trace has been captured")
        ttnn.execute_trace(self.mesh, self.trace_id, cq_id=0, blocking=blocking)
        return self.output

    def release(self):
        if self.trace_id is not None:
            ttnn.release_trace(self.mesh, self.trace_id)
            self.trace_id = None
        self.output = None
