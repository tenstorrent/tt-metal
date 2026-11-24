# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""TTNN language model.

Modules do not consume their input; ``TtLanguageModel`` owns the residual stream and frees it
between layers, so its ``prefill`` and ``decode`` consume theirs.
"""
