# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The base of every config block and shared strict field types."""

from __future__ import annotations

from typing import Annotated, Any, Optional

from pydantic import BaseModel, BeforeValidator, ConfigDict, StrictBool, StrictInt

from ttml.common.utils import validate_finite_float, validate_non_empty_str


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

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


__all__ = ["Block", "FiniteFloat", "NonEmptyStr", "OptionalNonEmptyStr", "StrictBool", "StrictInt"]
