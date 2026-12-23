# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The base of every config block, shared strict field types, and how a block is read."""

from __future__ import annotations

from typing import Annotated, Any, Mapping, Optional, TypeVar

from pydantic import BaseModel, BeforeValidator, ConfigDict, StrictBool, StrictInt, ValidationError

from ttml.common.utils import validate_finite_float, validate_non_empty_str

B = TypeVar("B", bound=BaseModel)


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
                allowed = ", ".join(block.model_fields)
                problem += f" (it takes {allowed})" if allowed else " (it takes no fields)"
            problems.append(problem)
        raise ValueError("\n".join(problems)) from None


__all__ = ["Block", "FiniteFloat", "NonEmptyStr", "OptionalNonEmptyStr", "StrictBool", "StrictInt", "read_block"]
