# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gpt-oss's model-local RMS norm (op.py): ttnn.rms_norm's block-squared interleaved plan behind TT_LN_RMS_BLOCKSQ=1."""

from .op import rms_norm

__all__ = ["rms_norm"]
