# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import os
import re
from contextlib import contextmanager
from pathlib import Path

import pytest


@contextmanager
def _expect_error(expected_exception, match=None):
    try:
        yield
    except expected_exception as exception:
        if match is not None and re.search(match, str(exception)) is None:
            raise AssertionError(f"Exception message did not match {match!r}: {exception}") from exception
    else:
        raise AssertionError(f"Expected {expected_exception} to be raised")


@pytest.fixture
def expect_error():
    return _expect_error


SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920"
)
STAMP = Path(os.environ.get("PROGRAM", "/home/ttuser/ssinghal/qwen4_program")) / "ckpt_id.json"


@pytest.fixture(scope="session")
def checkpoint_dir() -> Path:
    """The real snapshot: ``QWEN4_CHECKPOINT`` or the local HF cache snapshot; the test is skipped when absent."""

    root = Path(os.environ.get("QWEN4_CHECKPOINT", SNAPSHOT))
    if not (root / "model.safetensors.index.json").is_file():
        pytest.skip(f"Qwen4-35B-A3B checkpoint not found at {root} (set QWEN4_CHECKPOINT)")
    return root


@pytest.fixture(scope="session")
def checkpoint(checkpoint_dir):
    from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint

    return Qwen4Checkpoint(checkpoint_dir)


@pytest.fixture(scope="session")
def real_config(checkpoint):
    return checkpoint.config


@pytest.fixture(scope="session")
def stamp_path() -> Path:
    if not STAMP.is_file():
        pytest.skip(f"no program checkpoint stamp at {STAMP}")
    return STAMP
