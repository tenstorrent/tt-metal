# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The base of every config block and shared strict field types."""

from __future__ import annotations

import math
from typing import Annotated, Any

import numpy as np
from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, StrictBool, StrictInt


def _non_empty_str(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError("must be a non-empty string")
    return value


def _finite_float(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"must be a finite number, got {type(value).__name__}")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"must be finite, got {value!r}") from error
    if not math.isfinite(result):
        raise ValueError(f"must be finite, got {value!r}")
    return result


NonEmptyStr = Annotated[str, BeforeValidator(_non_empty_str)]
OptionalNonEmptyStr = Annotated[str | None, AfterValidator(lambda v: _non_empty_str(v) if v is not None else None)]
FiniteFloat = Annotated[float, BeforeValidator(_finite_float)]


class Block(BaseModel):
    """A pydantic model that refuses unknown fields and non-finite numbers, so a misspelled or invalid setting fails
    instead of training with its default."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


__all__ = ["Block", "FiniteFloat", "NonEmptyStr", "OptionalNonEmptyStr", "StrictBool", "StrictInt"]
