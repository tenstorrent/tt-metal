# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""External checkpoint and weight formats built on ``ttml.distributed_checkpointing``'s public canonical API.

Format-agnostic declarative conversion primitives (:class:`TensorRef`, :class:`GroupLayout`, :class:`WeightRule`,
:class:`FormatSpec`, and invertible :class:`TensorTransform` descriptors) live here so multiple formats (such as
``ttml.formats.hf`` and future formats or live weight-transfer executors) share one bidirectional contract.
"""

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
    "check_canonical_shape",
    "resolve_root",
    "validate_positive_int",
    "validate_rules",
    "validate_str_iterable",
]
