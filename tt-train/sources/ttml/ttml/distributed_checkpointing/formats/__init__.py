# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""External checkpoint formats built on ``ttml.distributed_checkpointing``.

Models declare their format-specific conversions (e.g. ``hf_spec()`` / ``hf_layout()``); format submodules here own
reading and writing the external checkpoint files through DCP's canonical-array helpers.
"""

from . import hf

__all__ = ["hf"]
