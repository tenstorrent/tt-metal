# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The base of every config block, and how one is read."""

from typing import Any, Mapping, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError

B = TypeVar("B", bound=BaseModel)


class Block(BaseModel):
    """A pydantic model that refuses unknown fields, so a misspelled or renamed setting fails instead of training with
    its default."""

    model_config = ConfigDict(extra="forbid")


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
                problem += f" (it takes {', '.join(block.model_fields)})"
            problems.append(problem)
        raise ValueError("\n".join(problems)) from None
