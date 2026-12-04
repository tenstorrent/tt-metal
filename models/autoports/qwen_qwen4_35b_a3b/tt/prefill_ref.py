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


def stats(a, b):
    """pcc, relative error, gain = <a, b> / <b, b> of device a vs reference b (finite entries)"""
    import torch

    a, b = a.double().flatten(), b.double().flatten()
    m = torch.isfinite(a) & torch.isfinite(b)
    a, b = a[m], b[m]
    pcc = torch.corrcoef(torch.stack([a, b]))[0, 1].item() if a.numel() > 1 else 1.0
    rel = ((a - b).norm() / b.norm().clamp_min(1e-30)).item()
    gain = ((a * b).sum() / (b * b).sum().clamp_min(1e-30)).item()
    return dict(pcc=pcc, rel=rel, gain=gain)
