# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Splice stored image embeddings into Kimi-K3.1's token embeddings (Kimi-K3 shares the code).

Kimi's first rank embeds with DeepSeek's 1D ``TtParallelEmbedding``: the full vocabulary is on every
chip of the SP group, each chip looks up only its own positions, and there is no vocab reduce-scatter.
That is the ``by_position=True`` layout of ``MediaSplice`` (``models/demos/common/prefill/media/splice.py``).
Eager and traced forwards use that one class: ``stage`` on the host before the forward, ``apply`` inside
it. The image rows are the MoonViT-V2 encoder service's stored value (``kimi_k3_moonvit_v2/service/format.py``:
a 16-byte header, then ``n`` bf16 rows of width ``hidden``). Image is the only kind. The Mooncake reader,
or the stub reader (``PREFILL_MEDIA_STUB_EMBEDDINGS=1``), supplies them. Nothing here runs the vision encoder.

The runtime trusts the refs' positions, as MiniMax-M3's does: the runner checks each ref against its chunk's
bounds (``validate_media_refs``), and the engine that tokenized the prompt placed the placeholders. The token
ids reach the device over H2D, so the first rank has no host copy to check them against.

A chunk whose media cannot be served fails only that request when a sink is set (``serve_media_refs``,
the same path as MiniMax-M3). With no sink the error is raised, which is what ``media_rows_of`` does.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from models.demos.common.prefill.media.serve import fetch_media_values, serve_media_refs
from models.demos.common.prefill.media.splice import MediaSplice
from models.experimental.kimi_k3_moonvit_v2.service.format import Header, embeddings


def _decode_image_rows(key: bytes, buf, hidden: int):
    kind = Header.read(buf).kind
    if kind != "image":
        raise ValueError(f"media key {key.hex()} holds {kind!r}; Kimi prefill splices image rows only")
    # Copied out before the function returns: a reader's view may point into a buffer the next fetch overwrites.
    return np.copy(embeddings(buf, hidden))


def media_rows_of(reader, hidden: int, refs):
    """``rows_of(ref)`` for a caller with no failure sink.

    One fetch for the forward's keys. A per-key error, a value that is not image rows, or a row count
    other than the ref's is raised before any device work. A runtime with a sink uses ``MediaSplice.stage``
    instead, which drops only the failed chunks.
    """
    keys = list(dict.fromkeys(ref.media_key for ref in refs))
    failures: Counter = Counter()
    got = fetch_media_values(reader, keys, lambda key, buf: _decode_image_rows(key, buf, hidden), failures)
    # No chunks to report: sink is None, so the first error is raised here.
    served = serve_media_refs(refs, (), got, sink=None, failures=failures)
    return served.rows_of


def kimi_media_splice(
    mesh_device, *, hidden: int, sp: int, s_total: int, mesh_shape, sp_axis: int, tp_axis: int, reader
) -> MediaSplice:
    """The shared splice for one Kimi first rank, eager and traced. The table is allocated here."""
    return MediaSplice(
        mesh_device,
        hidden=hidden,
        sp=sp,
        s_total=s_total,
        mesh_shape=mesh_shape,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        reader=reader,
        decode=(lambda key, buf: _decode_image_rows(key, buf, hidden)) if reader is not None else None,
        by_position=True,
    )
