# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import torch
from loguru import logger

# The golden data directory. Unset, tests compute their references inline and cache nothing, unless the
# caller passes its own default (the perf harness uses DEFAULT_HARNESS_GOLDEN_DIR).
TT_DIT_TEST_GOLDEN_CACHE_DIR = "TT_DIT_TEST_GOLDEN_CACHE_DIR"
DEFAULT_HARNESS_GOLDEN_DIR = Path("~/.cache/tt_dit/golden")


def golden_dir(default_dir: Path | None = None) -> Path | None:
    """TT_DIT_TEST_GOLDEN_CACHE_DIR if set, else `default_dir`; None means no golden cache."""
    val = os.environ.get(TT_DIT_TEST_GOLDEN_CACHE_DIR)
    if val:
        return Path(val).expanduser()
    return None if default_dir is None else Path(default_dir).expanduser()


def golden_path(commit_hash: str, test_name: str, param_id: str, *, default_dir: Path | None = None) -> Path | None:
    """Return the full path for a golden data file, or None if no directory is configured.

    Golden data is namespaced by the model ``commit_hash`` so that golden values produced
    against different model revisions do not collide.
    """
    root = golden_dir(default_dir)
    if root is None:
        return None
    return root / test_name / param_id / f"{commit_hash}.pt"


def load_golden(
    commit_hash: str, test_name: str, param_id: str, *, default_dir: Path | None = None
) -> dict[str, torch.Tensor] | None:
    """Load golden data from disk if it exists.

    Returns a dict of tensors if the file exists, None otherwise.
    """
    path = golden_path(commit_hash, test_name, param_id, default_dir=default_dir)
    if path is None or not path.exists():
        logger.warning(
            f"No golden data found for commit={commit_hash} test={test_name} param={param_id} (looked in {path})"
        )
        return None
    logger.info(f"Loading golden data from {path}")
    return torch.load(path, weights_only=True)


def save_golden(
    commit_hash: str, test_name: str, param_id: str, data: dict[str, torch.Tensor], *, default_dir: Path | None = None
) -> None:
    """Save golden data to disk. Only saves if a directory is configured.

    Written to a temporary file and renamed into place, so an interrupted run or two processes saving
    the same entry never leave a partial file behind.
    """
    path = golden_path(commit_hash, test_name, param_id, default_dir=default_dir)
    if path is None:
        logger.info(f"No golden path for {golden_dir(default_dir)} {commit_hash} {test_name} {param_id}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving golden data to {path}")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        torch.save(data, staging)
        os.replace(staging, path)
    except BaseException:
        staging.unlink(missing_ok=True)
        raise
