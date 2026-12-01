# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Replay of the official capture (`validation/capture_official.py`) in tt-metal's environment.

The capture lives outside the repository (`validation/cases.py` `capture_root`). Without it the tests that need it
skip, or fail when `ALPAMAYO_REQUIRE_DEVICE_TESTS=1`; a capture other than the pinned one always fails.
"""

import os
from functools import lru_cache
from pathlib import Path

import pytest
import torch

from models.experimental.alpamayo2_edge.common.config import num_layers_override
from models.experimental.alpamayo2_edge.validation import cases
from models.experimental.alpamayo2_edge.validation.manifest import MANIFEST, check_file, read_manifest

# SHA256 of the capture's manifest.json, which holds every file's SHA256; a new capture changes it here on purpose.
MANIFEST_SHA256 = "72809215d4e6e3f46a1254871e967c12dc2cd1f735b67b1abc21d08c7ff2cfa3"


def _missing(reason: str) -> None:
    if os.environ.get(cases.REQUIRE_ENV) == "1":
        pytest.fail(reason)
    pytest.skip(reason)


@lru_cache(maxsize=1)
def _manifest(root: Path) -> dict:
    return read_manifest(root, MANIFEST_SHA256)


@lru_cache(maxsize=4)
def _load(root: Path, name: str):
    return torch.load(check_file(root, _manifest(root), name), weights_only=True)


def load(name: str, weights: str | None = None):
    """A capture file: shared by every variant when `weights` is None, else the variant of `weights` at the depth
    `ALPAMAYO_NUM_LAYERS` gives."""
    root = cases.capture_root()
    if not (root / MANIFEST).is_file():
        _missing(f"no official capture at {root}; set ALPAMAYO_CAPTURE")
    if weights is not None:
        layers = num_layers_override()
        if layers not in cases.DEPTHS:
            pytest.skip(f"the official capture has no {layers}-layer variant")
        name = f"{cases.variant(weights, layers)}/{name}"
    return _load(root, name)
