# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU-side bring-up hooks for nemochonk_flash_422b_a24b_preview: the reference stage owns this file; implement jobs may not edit it (the goldens
and every test are computed from it).

reference(spec, layers, dtype), and optionally tokenizer(spec), hf_model(spec, num_layers), hf_layers(model).
The block-graph contract is in reference/_bringup_interface.py (vendored, do not edit). This package never imports
the framework (bringup_fw).
"""

import torch


def _hf_dir(spec) -> str:
    return str(spec.get("paths.hf"))


def reference(spec, layers=None, dtype=None):
    from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference

    return NemoChonkReference(spec, layers=layers, dtype=dtype or torch.float32, hf_dir=_hf_dir(spec))


def hf_model(spec, num_layers):
    """The checkpoint's own modeling code, loaded from the shards (reference/hf_oracle.py): fp32 when truncated for
    the per-layer parity (check_hf), bf16 for the full-model sanity."""
    from models.demos.nemochonk_flash_422b_a24b_preview.reference import hf_oracle

    return hf_oracle.load(_hf_dir(spec), num_layers, torch.float32 if num_layers else torch.bfloat16)


def hf_layers(model):
    from models.demos.nemochonk_flash_422b_a24b_preview.reference import hf_oracle

    return hf_oracle.decoder_layers(model)
