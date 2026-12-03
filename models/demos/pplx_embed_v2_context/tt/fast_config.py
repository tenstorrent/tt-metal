# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Short-sequence (S512 prefill) fast configuration.

The bring-up default PrecisionConfig() stays the validated long-context path (to 262144 tokens).
`fast_s512()` turns on the measured, gated prefill levers one field at a time; each kept lever is
recorded with its gate and harness numbers in doc/prefill/.

  gdn_conv_kernel  GDN causal conv + silu as one model-local generic_op (bit-identical to stock)
  gdn_chunk=32     chunk_gated_delta_rule on flat token-major q/k/v with the in-kernel L2 norm: no
                   [B, S, 16, 128] re-layout (fp32 tile reshape padding 16 heads to 32 rows), no
                   rms_norm, no head-split transposes. Precision lever: the chunk-32 recurrence and
                   the norm of the bf16 q/k replace chunk 64 with an fp32 rms_norm (less accurate at
                   long context per P1a; S512 only, gated).
"""

from __future__ import annotations

from models.demos.pplx_embed_v2_context.tt.config import PrecisionConfig


def fast_s512() -> PrecisionConfig:
    return PrecisionConfig(gdn_conv_kernel=True, gdn_chunk=32)
