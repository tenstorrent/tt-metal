# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""External checkpoint and weight formats built on ``ttml.distributed_checkpointing``'s public canonical API.

Format-agnostic declarative conversion primitives (:class:`TensorRef`, :class:`GroupLayout`, :class:`WeightRule`,
:class:`FormatSpec`, and invertible :class:`TensorTransform` descriptors) and shared safetensors I/O helpers live here
so multiple formats (``ttml.formats.hf``, ``ttml.formats.peft``, and future formats or live weight-transfer executors)
share one bidirectional contract without importing one another's private modules.
"""

from ._io import (
    EXPORT_DTYPES,
    FLOAT_DTYPES,
    SAFETENSORS_DTYPE_TAGS,
    STORED_FLOAT_DTYPES,
    cast_for_export,
    check_rank_zero,
    choose_staging_parent,
    export_dtype,
    reject_json_constant,
    rule_agreement_sig,
    save_safetensors_streaming,
    staged_install,
    transform_sig,
    validate_out_dir,
    validate_str_collection,
)
from ._spec import (
    AddOffset,
    CombineKind,
    CustomTransform,
    FormatSpec,
    GroupLayout,
    PathLike,
    RopePermute,
    TensorRef,
    TensorTransform,
    Transpose,
    WeightRule,
    apply_to_target,
    apply_to_ttml,
    check_canonical_shape,
    resolve_root,
    validate_positive_int,
    validate_rules,
    validate_str_iterable,
)

__all__ = [
    "EXPORT_DTYPES",
    "FLOAT_DTYPES",
    "SAFETENSORS_DTYPE_TAGS",
    "STORED_FLOAT_DTYPES",
    "AddOffset",
    "CombineKind",
    "CustomTransform",
    "FormatSpec",
    "GroupLayout",
    "PathLike",
    "RopePermute",
    "TensorRef",
    "TensorTransform",
    "Transpose",
    "WeightRule",
    "apply_to_target",
    "apply_to_ttml",
    "cast_for_export",
    "check_canonical_shape",
    "check_rank_zero",
    "choose_staging_parent",
    "export_dtype",
    "reject_json_constant",
    "resolve_root",
    "rule_agreement_sig",
    "save_safetensors_streaming",
    "staged_install",
    "transform_sig",
    "validate_out_dir",
    "validate_positive_int",
    "validate_rules",
    "validate_str_collection",
    "validate_str_iterable",
]
