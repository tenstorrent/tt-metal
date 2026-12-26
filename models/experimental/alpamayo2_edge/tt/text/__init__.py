# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""TTNN language model.

Modules do not consume their input, except ``TtTextMLP``, which frees its input as soon as fc1 has
read it. ``TtLanguageModel`` owns the residual stream and frees it between layers, so its ``prefill``
and ``decode`` consume theirs.
"""
