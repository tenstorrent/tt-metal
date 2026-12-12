# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest
from fuser.config_parser import LOOP_FACTOR_ENV, FuserConfigSchema, resolve_loop_factor
from fuser.sweep import validated_fuser_configs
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


def _reduce_column_configs():
    definition = FuserConfigSchema.load_definition("fpu_reduce_column")
    configs = [c for _, c in validated_fuser_configs("fpu_reduce_column", definition)]
    assert configs
    return configs


def test_built_fuser_config_takes_the_env(monkeypatch):
    monkeypatch.setenv(LOOP_FACTOR_ENV, "2")
    assert {c.global_config.loop_factor for c in _reduce_column_configs()} == {2}


def test_built_fuser_config_keeps_16_without_env(monkeypatch):
    monkeypatch.delenv(LOOP_FACTOR_ENV, raising=False)
    assert {c.global_config.loop_factor for c in _reduce_column_configs()} == {16}


def test_variant_id_follows_the_loop_factor(monkeypatch):
    variant_ids = set()
    for factor in ("2", "16"):
        monkeypatch.setenv(LOOP_FACTOR_ENV, factor)
        config = _reduce_column_configs()[0]
        config.generate_variant_hash()
        variant_ids.add(config.variant_id)
    assert len(variant_ids) == 2


def test_variant_id_follows_the_code_shift(monkeypatch):
    from helpers.test_config import TestConfig

    monkeypatch.delenv(LOOP_FACTOR_ENV, raising=False)
    variant_ids = set()
    for shift in (0, 4):
        monkeypatch.setattr(TestConfig, "CODE_SHIFT", shift)
        config = _reduce_column_configs()[0]
        config.generate_variant_hash()
        variant_ids.add(config.variant_id)
    assert len(variant_ids) == 2
