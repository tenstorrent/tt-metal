# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The decode model with the MTP layer beside its backbone: fused/model DecodeModel(tables=True, mtp=True), where the
draft pass now lives (decode_model.py "The draft pass": the layer as LayerState N of the same Stack, its sites, its
second head, ``read_hidden``, ``draft_pass``). This module keeps the name the tests and spec_loop.py use."""

from __future__ import annotations

from models.experimental.hy4_preview.fused.model.decode_model import DecodeModel

HIDDEN = 6144


class SpecDecodeModel(DecodeModel):
    def __init__(self, mesh_device, layers=78, streams_root=None, **kwargs):
        """layers: the backbone's. kwargs: DecodeModel's."""
        kwargs.setdefault("tables", True)
        super().__init__(mesh_device, layers=layers, mtp=True, mtp_streams=streams_root, **kwargs)
