# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Short-sequence (S512 prefill) fast configuration.

The bring-up default PrecisionConfig() stays the validated long-context path (to 262144 tokens).
`fast_s512()` turns on the measured, gated prefill levers one field at a time; each kept lever is
recorded with its gate and harness numbers in doc/prefill/.

  gdn_conv_kernel  GDN causal conv + silu as one model-local generic_op (bit-identical to stock)
"""

from __future__ import annotations

from models.demos.pplx_embed_v2_context.tt.config import PrecisionConfig


def fast_s512() -> PrecisionConfig:
    return PrecisionConfig(gdn_conv_kernel=True)
