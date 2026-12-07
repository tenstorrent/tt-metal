# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The base of every config block."""

from pydantic import BaseModel, ConfigDict


class Block(BaseModel):
    """A pydantic model that refuses unknown fields, so a misspelled or renamed setting fails instead of training with
    its default."""

    model_config = ConfigDict(extra="forbid")
