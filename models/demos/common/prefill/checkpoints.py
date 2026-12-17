# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Provisioned checkpoint paths for prefill models."""

from pathlib import Path

_CHECKPOINTS = {
    ("deepseek-v4.1-flash", "1017"): Path("/mnt/weka/model-weights/llm/deepseek-ai/DeepSeek-V4.1-Flash-1017-1bae0e10"),
}


def resolve_checkpoint(model: str, version: str) -> Path:
    """Return the registered path. Unknown model/version pairs raise KeyError."""
    return _CHECKPOINTS[model, version]
