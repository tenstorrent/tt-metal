# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone Ph3 (relpf/pone/PLAN.md, track "tail"): P's hooks for the tail sink. P computes what rel7's prefill produced
for decode beyond the store's state: the drafter taps (mean of the 4 mHC streams at the inputs of layers 37 / 38 / 39
over the prompt's last 128 positions), the first token (rel7's head on P's last hidden row) and the ratio-2 sources'
prev_cs (the [kv | gate] projection row of the prompt's last token). The sink is rel7's tt/p_tail.PTail, installed by
the process that owns rel7's model; P's model calls it at two points, only while one is installed (none installed:
nothing runs, bit-identical to before):

    layer_in(layer, h, start, end)   TtDS41Model.layer, before layer ``layer`` runs on the chunk at ``start`` (``end``:
                                     the chunk's actual end, None = the whole chunk); ``h`` = the block's input (DevH:
                                     the chips' own rows under OWN_ROWS; a Skipped marker where DECODER_SKIP skips it)
    proj_rows(layer, p, start)       TtCompressor.__call__ of KV source ``layer``: the chunk's [kv | gate] projection
                                     [1, 1, S/SP, 2 hd] fp32 (the SP row's natural block, replicated over TP), before
                                     its pooling
    begin_chunk(start, chunk, last)  TtDS41Model.begin_chunk (the chunk's HOST half: eager, and before a traced chunk's
                                     replay), before any of the chunk's device work: a sink in trace mode (pone trace B,
                                     PONE_TAIL_TRACE=1) writes its per-chunk device data and does its bookkeeping here, so
                                     the two in-chunk hooks are device-only and position-independent. A sink without it:
                                     nothing is called.

A sink never frees, keeps or aliases ``h`` / ``p``: it copies what it needs into its own load-time buffers before it
returns. The first token reads the last layer's output, which the caller keeps (the runtime's keep_last_out).
Nothing here imports ttnn."""

from __future__ import annotations

_sink = None


def install(sink):
    """Install the tail sink (None: uninstall); returns the previous one."""
    global _sink
    prev, _sink = _sink, sink
    return prev


def active():
    return _sink


def layer_in(layer: int, h, start: int, end) -> None:
    s = _sink
    if s is not None:
        s.layer_in(layer, h, start, end)


def proj_rows(layer, p, start: int) -> None:
    s = _sink
    if s is not None and layer is not None:
        s.proj_rows(layer, p, start)


def begin_chunk(start: int, chunk: int, last) -> None:
    s = _sink
    if s is not None and hasattr(s, "begin_chunk"):
        s.begin_chunk(start, chunk, last)
