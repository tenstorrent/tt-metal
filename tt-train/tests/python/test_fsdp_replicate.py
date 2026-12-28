# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for FSDP replicate patterns and their config; no device needed."""

from __future__ import annotations

import re

import pytest

from ttml.common.config import DeviceConfig
from ttml.fsdp import _matching_replicate_patterns


@pytest.mark.parametrize(
    "name, patterns, expected",
    [
        # A pattern can match anywhere in the name.
        ("self_attn.q_norm.weight", ["q_norm.weight"], ["q_norm.weight"]),
        ("self_attn.q_norm.weight", [r"(q|k)_norm\.weight$"], [r"(q|k)_norm\.weight$"]),
        ("self_attn.q_norm.weight", [r"^self_attn\."], [r"^self_attn\."]),
        # Anchors apply to the whole name.
        ("self_attn.q_norm.weight", [r"^q_norm"], []),
        ("mlp.up_proj.weight", ["q_norm.weight", "k_norm.weight"], []),
        # All matching patterns are returned.
        ("self_attn.k_norm.weight", ["k_norm", "norm"], ["k_norm", "norm"]),
    ],
)
def test_matching_replicate_patterns(name, patterns, expected):
    assert _matching_replicate_patterns(name, [re.compile(p) for p in patterns]) == expected


def test_device_config_fsdp_replicate_params_defaults_to_empty():
    assert DeviceConfig({"device_config": {"enable_fsdp": True}}).fsdp_replicate_params == []


def test_device_config_fsdp_fused_linear_defaults_to_enable_fsdp():
    assert DeviceConfig({"device_config": {"enable_fsdp": True}}).fsdp_fused_linear is True
    assert DeviceConfig({"device_config": {"enable_fsdp": False}}).fsdp_fused_linear is False


def test_device_config_fsdp_fused_linear_parsed():
    assert DeviceConfig({"device_config": {"enable_fsdp": True, "fsdp_fused_linear": False}}).fsdp_fused_linear is False
    assert DeviceConfig({"device_config": {"enable_fsdp": True, "fsdp_fused_linear": True}}).fsdp_fused_linear is True


def test_device_config_fsdp_fused_linear_needs_fsdp(expect_error):
    with expect_error(ValueError, "fsdp_fused_linear needs enable_fsdp"):
        DeviceConfig({"device_config": {"fsdp_fused_linear": True}})


def test_device_config_sp_fused_linear_defaults_to_enable_sp():
    assert DeviceConfig({"device_config": {"enable_sp": True}}).sp_fused_linear is True
    assert DeviceConfig({"device_config": {"enable_sp": False}}).sp_fused_linear is False


def test_device_config_sp_fused_linear_parsed():
    assert DeviceConfig({"device_config": {"enable_sp": True, "sp_fused_linear": False}}).sp_fused_linear is False
    assert DeviceConfig({"device_config": {"enable_sp": True, "sp_fused_linear": True}}).sp_fused_linear is True


def test_device_config_sp_fused_linear_needs_sp(expect_error):
    with expect_error(ValueError, "sp_fused_linear needs enable_sp"):
        DeviceConfig({"device_config": {"sp_fused_linear": True}})


def test_device_config_fsdp_replicate_params_parsed():
    cfg = DeviceConfig({"device_config": {"fsdp_replicate_params": ["q_norm.weight", "k_norm.weight"]}})
    assert cfg.fsdp_replicate_params == ["q_norm.weight", "k_norm.weight"]


@pytest.mark.parametrize(
    "bad, error, message",
    [
        ("q_norm.weight", TypeError, "must be a list of regex patterns"),
        (3, TypeError, "must be a list of regex patterns"),
        ({"q_norm.weight": True}, TypeError, "must be a list of regex patterns"),
        (["q_norm.weight", 3], TypeError, "patterns must be strings"),
        (["q_norm("], ValueError, "invalid pattern"),
        # Patterns that match the empty string match every parameter.
        ([""], ValueError, "matches the empty string"),
        (["q_norm|"], ValueError, "matches the empty string"),
    ],
)
def test_device_config_fsdp_replicate_params_rejects_bad_patterns(bad, error, message, expect_error):
    with expect_error(error, message):
        DeviceConfig({"device_config": {"fsdp_replicate_params": bad}})
