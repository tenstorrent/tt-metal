# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace safetensors checkpoint format on top of ``ttml.distributed_checkpointing``.

Models declare their parameter-to-HF conversion contract via :class:`HfSpec` / :class:`HfTensors`
(``model.hf_spec()`` or ``model.hf_layout()``); this package applies those conversions to write HuggingFace model
directories from live models (:func:`export`) or offline from DCP checkpoints (:func:`export_from_checkpoint`).
"""

from ._spec import (
    BlockTransform,
    ConfigPatcher,
    HfSpec,
    HfTensor,
    HfTensors,
    check_canonical_shape,
    check_fused_layout,
    split_hf_tensors,
)
from ._writer import (
    HF_CONFIG_FILES,
    WEIGHTS_INDEX_NAME,
    WEIGHTS_NAME,
    HfLayoutProvider,
    HfSpecProvider,
    export,
    export_from_checkpoint,
    write,
)

__all__ = [
    "BlockTransform",
    "ConfigPatcher",
    "HF_CONFIG_FILES",
    "HfLayoutProvider",
    "HfSpec",
    "HfSpecProvider",
    "HfTensor",
    "HfTensors",
    "WEIGHTS_INDEX_NAME",
    "WEIGHTS_NAME",
    "check_canonical_shape",
    "check_fused_layout",
    "export",
    "export_from_checkpoint",
    "split_hf_tensors",
    "write",
]
