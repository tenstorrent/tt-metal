# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Export a TTML model or DCP checkpoint to external formats (HuggingFace safetensors, and future formats).

Format writers live in submodules (e.g. ``ttml.export.hf``) and consume two lower layers:
- ``ttml.distributed_checkpointing`` for canonical TP=1 host arrays (``canonical_parameters`` / ``iter_canonical``),
- ``ttml.models`` for each model's layout mapping (``hf_layout`` / ``HfTensors``).
"""

from .hf import (
    HF_CONFIG_FILES,
    WEIGHTS_INDEX_NAME,
    WEIGHTS_NAME,
    export_hf,
    export_hf_from_checkpoint,
    to_hf,
    to_hf_from_checkpoint,
    write_hf,
)

__all__ = [
    "HF_CONFIG_FILES",
    "WEIGHTS_INDEX_NAME",
    "WEIGHTS_NAME",
    "export_hf",
    "export_hf_from_checkpoint",
    "to_hf",
    "to_hf_from_checkpoint",
    "write_hf",
]
