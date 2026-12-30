# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace safetensors format built on ``ttml.formats`` and ``ttml.distributed_checkpointing``'s public API.

Models declare their HuggingFace conversion spec as a ``@classmethod`` ``Model.hf_spec(config, parameter_names=None)``
returning an :class:`HfSpec`; this package owns validating (:func:`check`) and reading HuggingFace checkpoints into
live models (:func:`load`) and writing HuggingFace model directories from live models (:func:`export`) or offline from
DCP checkpoints (:func:`export_from_checkpoint`).
"""

from ._reader import HfCheckpoint, LoadResult, check, load, plan_load, resolve_hf_dir
from ._spec import (
    HF_DTYPE_NAMES,
    HF_FLOAT_DTYPES,
    ConfigPatcher,
    HfLoadPlan,
    HfSpec,
    HfSpecLike,
    HfSpecProvider,
    check_fused_layout,
    check_hf_config,
    check_parameter_coverage,
    embedding_rules,
    hf_config_get,
    parse_rope_config,
    read_hf_config,
    sync_hf_fields,
    sync_rope_config,
    sync_tie_word_embeddings,
)
from ._writer import (
    HF_CONFIG_FILES,
    WEIGHTS_INDEX_NAME,
    WEIGHTS_NAME,
    export,
    export_from_checkpoint,
    write,
)

__all__ = [
    "ConfigPatcher",
    "HF_CONFIG_FILES",
    "HF_DTYPE_NAMES",
    "HF_FLOAT_DTYPES",
    "HfCheckpoint",
    "HfLoadPlan",
    "HfSpec",
    "HfSpecLike",
    "HfSpecProvider",
    "LoadResult",
    "WEIGHTS_INDEX_NAME",
    "WEIGHTS_NAME",
    "check",
    "check_fused_layout",
    "check_hf_config",
    "check_parameter_coverage",
    "embedding_rules",
    "export",
    "export_from_checkpoint",
    "hf_config_get",
    "load",
    "parse_rope_config",
    "plan_load",
    "read_hf_config",
    "resolve_hf_dir",
    "sync_hf_fields",
    "sync_rope_config",
    "sync_tie_word_embeddings",
    "write",
]
