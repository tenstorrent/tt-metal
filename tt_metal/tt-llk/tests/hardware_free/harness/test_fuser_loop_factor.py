# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from fuser.config_parser import LOOP_FACTOR_ENV, FuserConfigSchema, resolve_loop_factor
from helpers.perf.schema import KEY_COLUMNS, LOOP_FACTOR_COLUMN


def test_default_is_kept_without_env(monkeypatch):
    monkeypatch.delenv(LOOP_FACTOR_ENV, raising=False)
    assert resolve_loop_factor(16) == 16
    assert resolve_loop_factor(4) == 4


def test_env_beats_yaml_and_default(monkeypatch):
    monkeypatch.setenv(LOOP_FACTOR_ENV, "2")
    assert resolve_loop_factor(16) == 2
    assert resolve_loop_factor(4) == 2


def test_empty_env_is_unset(monkeypatch):
    monkeypatch.setenv(LOOP_FACTOR_ENV, "")
    assert resolve_loop_factor(16) == 16


@pytest.mark.parametrize("bad", ["0", "-3", "x", "1.5"])
def test_invalid_env_is_rejected(monkeypatch, bad):
    monkeypatch.setenv(LOOP_FACTOR_ENV, bad)
    try:
        resolve_loop_factor(16)
    except ValueError:
        return
    raise AssertionError(f"{LOOP_FACTOR_ENV}={bad!r} was accepted")


def test_schema_default_is_16():
    assert FuserConfigSchema.model_fields["loop_factor"].default == 16


def test_loop_factor_is_in_the_result_key():
    assert LOOP_FACTOR_COLUMN in KEY_COLUMNS
