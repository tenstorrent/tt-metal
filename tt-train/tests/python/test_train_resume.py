# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint discovery of `sources/examples/train`, on header-only checkpoints."""

import sys
from pathlib import Path

import pytest

from ttml.checkpointing import save_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sources" / "examples" / "train"))

import checkpointing  # noqa: E402


def _save(path, step):
    save_checkpoint(str(path), header={"step": step, "model_config": None})


@pytest.mark.parametrize("final_step, expected", [(10, "model_step_20.pkl"), (20, "model_final.pkl")])
def test_latest_checkpoint_is_the_one_with_the_highest_step(tmp_path, final_step, expected):
    _save(tmp_path / "model_final.pkl", final_step)
    _save(tmp_path / "model_step_20.pkl", 20)

    assert checkpointing.find_latest_checkpoint(str(tmp_path), "model") == str(tmp_path / expected)


@pytest.mark.parametrize("content", [None, b"", b"not a checkpoint"])
def test_resume_from_an_unreadable_checkpoint_stops(tmp_path, content, expect_error):
    path = tmp_path / "model_step_5.pkl"
    if content is not None:
        path.write_bytes(content)

    with expect_error(SystemExit, "cannot resume from"):
        checkpointing.resolve_resume(str(path), "", "model")


def test_resume_without_a_checkpoint_starts_fresh(tmp_path):
    assert checkpointing.resolve_resume("", str(tmp_path), "model") == (None, None, None)
