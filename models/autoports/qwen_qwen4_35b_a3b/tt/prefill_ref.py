# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Access to the fp32 reference (reference/model.py) from the ttnn python env, which has no transformers qwen4_moe:
the two HF gated-delta-rule functions model.py imports at module load are stubbed (prefill only uses qsa(), ple
helpers, rms1p, rope from it; the GDN goldens come from the golden files). No ttnn import here."""

from __future__ import annotations

import sys
import types


def model():
    try:
        from transformers.models import qwen4_moe  # noqa: F401
    except Exception:  # the ttnn env: stub the module model.py imports
        fake = types.ModuleType("transformers.models.qwen4_moe.modeling_qwen4_moe")
        fake.torch_chunk_gated_delta_rule = None
        fake.torch_recurrent_gated_delta_rule = None
        pkg = types.ModuleType("transformers.models.qwen4_moe")
        pkg.modeling_qwen4_moe = fake
        sys.modules.setdefault("transformers.models.qwen4_moe", pkg)
        sys.modules.setdefault("transformers.models.qwen4_moe.modeling_qwen4_moe", fake)
    from models.autoports.qwen_qwen4_35b_a3b.reference import model as M

    return M
