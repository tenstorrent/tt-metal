# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""TTNN vision tower.

A frame group's activations live in L1, so the blocks (attention, MLP, encoder layer, encoder and
patch merger) consume their input to make room for the next. The single ops
(linear, LayerNorm, embeddings) do not, and neither do ``TtVisionModel`` and ``TtVisionTower``,
whose group inputs are reused.
"""
