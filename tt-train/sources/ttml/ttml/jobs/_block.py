# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The base of every config block, shared strict field types, and how a block is read."""

from __future__ import annotations

import math
from typing import Annotated, Any, Mapping, Optional, TypeVar

import ml_dtypes
import numpy as np
from pydantic import BaseModel, BeforeValidator, ConfigDict, StrictBool, StrictInt, ValidationError, model_validator
from pydantic_core import PydanticUndefined

from ttml.common.utils import validate_finite_float, validate_non_empty_str

B = TypeVar("B", bound=BaseModel)


def check_finite_values(value: Any, path: str) -> None:
    """Recursively reject NaN/Inf floats (including NumPy and bfloat16 scalars) inside mappings and collections."""
    if isinstance(value, (float, np.floating, ml_dtypes.bfloat16)) and not math.isfinite(float(value)):
        raise ValueError(f"{path} must be finite, got {value!r}")
    if isinstance(value, Mapping):
        for k, v in value.items():
            check_finite_values(v, f"{path}.{k}")
    elif isinstance(value, (list, tuple, set, frozenset)):
        for idx, item in enumerate(value):
            check_finite_values(item, f"{path}[{idx}]")


def _non_empty_str(value: Any) -> str:
    try:
        return validate_non_empty_str(value, name="value")
    except (TypeError, ValueError) as error:
        raise ValueError(str(error)) from None


def _finite_float(value: Any) -> float:
    try:
        return validate_finite_float(value, name="value")
    except (TypeError, ValueError) as error:
        raise ValueError(str(error)) from None


NonEmptyStr = Annotated[str, BeforeValidator(_non_empty_str)]
OptionalNonEmptyStr = Optional[NonEmptyStr]
FiniteFloat = Annotated[float, BeforeValidator(_finite_float)]


class Block(BaseModel):
    """A pydantic model that refuses unknown fields and non-finite numbers, so a misspelled or invalid setting fails
    instead of training with its default."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, protected_namespaces=())


class DefaultedBlock(Block):
    """``Block`` where explicit YAML ``null`` on a known field with a non-``None`` default falls back to its default,
    matching ``train.py`` YAML conventions while still rejecting unknown keys set to ``null``."""

    @model_validator(mode="before")
    @classmethod
    def _null_as_default(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        has_default = {
            (f.alias or name)
            for name, f in cls.model_fields.items()
            if (f.default is not PydanticUndefined and f.default is not None) or f.default_factory is not None
        }
        return {k: v for k, v in data.items() if not (v is None and k in has_default)}


class EmptyOptions(Block):
    """Strict empty options schema for components that accept no ``options`` keys."""


def read_block(block: type[B], raw: Any, where: str) -> B:
    """*raw* read into *block*, checked field by field. The ``ValueError`` names each problem by its place in the
    config (*where*, then the field); an unknown key also gets the keys *block* takes."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where} must be a mapping, got {raw!r}")
    try:
        return block.model_validate(dict(raw))
    except ValidationError as error:
        problems = []
        for issue in error.errors():
            field = ".".join(str(part) for part in issue["loc"])
            problem = f"{where}.{field}" if field else where
            problem += f": {issue['msg'].removeprefix('Value error, ')}"
            if issue["type"] == "extra_forbidden" and len(issue["loc"]) == 1:
                allowed = ", ".join(f.alias or name for name, f in block.model_fields.items())
                problem += f" (it takes {allowed})" if allowed else " (it takes no fields)"
            problems.append(problem)
        raise ValueError("\n".join(problems)) from None


__all__ = [
    "Block",
    "DefaultedBlock",
    "EmptyOptions",
    "FiniteFloat",
    "NonEmptyStr",
    "OptionalNonEmptyStr",
    "StrictBool",
    "StrictInt",
    "check_finite_values",
    "read_block",
]
