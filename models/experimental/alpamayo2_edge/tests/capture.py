# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Replay of the official capture (`validation/capture_official.py`) in tt-metal's environment.

The capture lives outside the repository, at `ALPAMAYO_CAPTURE`. Without it the tests that need it skip; a capture
other than the pinned one fails.
"""

from functools import lru_cache

import pytest

from models.experimental.alpamayo2_edge.common.config import num_layers_override
from models.experimental.alpamayo2_edge.validation import cases
from models.experimental.alpamayo2_edge.validation.manifest import MANIFEST


# Two variants of every file a module reads stay loaded, so the parametrized tests do not reload them.
_load = lru_cache(maxsize=8)(cases.load_pinned)


def load(name: str, weights: str | None = None):
    """A capture file: shared by every variant when `weights` is None, else the variant of `weights` at the depth
    `ALPAMAYO_NUM_LAYERS` gives."""
    root = cases.capture_root()
    if root is None:
        pytest.skip(f"set {cases.CAPTURE_ENV} to the official capture (README, Testing)")
    if not (root / MANIFEST).is_file():
        pytest.skip(f"no official capture at {root}")
    if weights is not None:
        layers = num_layers_override()
        if layers not in cases.DEPTHS:
            pytest.skip(f"the official capture has no {layers}-layer variant")
        name = f"{cases.variant(weights, layers)}/{name}"
    return _load(root, name)
