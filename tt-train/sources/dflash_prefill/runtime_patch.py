"""Adds the DFlash 2 tap export to tt-metal's ``TtPrefillRuntime`` from outside tt-metal.

``install()`` wraps three methods of the runtime class; with ``PREFILL_DFLASH_TAPS`` unset they behave exactly as
tt-metal's. With it set, on a traced one-chunk-per-forward runtime:

- ``capture_trace`` builds this stage's ``DFlashTapExport``, runs one warm forward so the tap ops are compiled before
  the capture (a capture cannot absorb a program-cache miss), and gates every later replay on the export's FIFO;
- ``_forward_traced`` wraps ``on_layer_hidden`` with the export's hook and sends the staged taps after the forward, so
  the send is part of what the capture records;
- the trace controller's ``replay`` waits on the export's gate before and records the transfer after;
- ``compile`` refuses an untraced runtime: only the traced forward exports taps;
- ``release_trace``, which the runner calls before closing the mesh, first closes the export: every transfer in
  flight is read and sent, and a pump failure is raised.
"""

from __future__ import annotations

import os

import ttnn
from loguru import logger

from .tap_export import DFlashTapExport, requested_tap_layers

_installed = False


def _stage() -> int:
    """This rank's pipeline stage: the prefill runner places one stage per rank, in rank order."""
    for var in ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "TT_MESH_ID"):
        if os.environ.get(var, "").strip():
            return int(os.environ[var])
    return 0


def install() -> None:
    global _installed
    if _installed or not requested_tap_layers():
        return
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    capture_trace, forward_traced = TtPrefillRuntime.capture_trace, TtPrefillRuntime._forward_traced
    release_trace, compile_ = TtPrefillRuntime.release_trace, TtPrefillRuntime.compile

    def _compile(self, kv_caches, *args, **kwargs):
        if not self.config.use_trace:
            raise RuntimeError("PREFILL_DFLASH_TAPS exports from the traced forward only: set PREFILL_USE_TRACE=1")
        return compile_(self, kv_caches, *args, **kwargs)

    def _forward_traced(self, kv_caches):
        export = getattr(self, "dflash_tap_export", None)
        if export is None:
            return forward_traced(self, kv_caches)
        inner = self._on_layer_hidden
        self._on_layer_hidden, staged = export.hook(inner)
        try:
            out = forward_traced(self, kv_caches)
        finally:
            self._on_layer_hidden = inner
        export.send(staged, self._trace_metadata_msg)
        if not self._dflash_capturing:
            export.issued_one(warmup=True)  # an eager warm forward: its transfer runs now, the pump drops it
        return out

    def _capture_trace(self, kv_caches):
        if self._trace_captured:
            return capture_trace(self, kv_caches)
        assert self.config.forward_chunks == 1, "PREFILL_DFLASH_TAPS does not support packed forwards"
        stage = _stage()
        assert (stage == 0) == self.config.is_first_rank, f"rank-derived stage {stage} disagrees with is_first_rank"
        export = DFlashTapExport.from_env(self, stage)
        self.dflash_tap_export = export
        if export is None:
            return capture_trace(self, kv_caches)
        # tt-metal's capture_trace warms the forward itself only when it has acks to compile; warm the tap ops here
        # when it won't. Every forward until begin_capture is a warm one.
        self._dflash_capturing = False
        if self._on_layer_complete is None and self._trace_d2h_service is None:
            self._forward_traced(kv_caches)
            ttnn.synchronize_device(self.mesh_device)
        controller = self._controller
        begin = controller.begin_capture

        def begin_capture(*args, **kwargs):
            self._dflash_capturing = True
            return begin(*args, **kwargs)

        controller.begin_capture = begin_capture
        try:
            capture_trace(self, kv_caches)
        finally:
            del controller.begin_capture
            self._dflash_capturing = False
        replay = controller.replay

        def gated_replay(*args, **kwargs):
            export.gate()
            out = replay(*args, **kwargs)
            export.issued_one(warmup=False)
            return out

        controller.replay = gated_replay
        logger.info(
            f"[dflash-taps] stage {export.stage}: trace captured with the tap export, {export.warmup} warm-up transfers"
        )

    def _release_trace(self):
        export = getattr(self, "dflash_tap_export", None)
        if export is None:
            return release_trace(self)
        self.dflash_tap_export = None
        try:
            export.close()
        finally:  # closing the mesh with the trace still captured segfaults, which would hide close()'s error
            release_trace(self)

    TtPrefillRuntime._forward_traced = _forward_traced
    TtPrefillRuntime.release_trace = _release_trace
    TtPrefillRuntime.compile = _compile
    TtPrefillRuntime.capture_trace = _capture_trace
    TtPrefillRuntime._dflash_capturing = False
    _installed = True
    logger.info(f"[dflash-taps] installed on TtPrefillRuntime: layers {requested_tap_layers()}")
