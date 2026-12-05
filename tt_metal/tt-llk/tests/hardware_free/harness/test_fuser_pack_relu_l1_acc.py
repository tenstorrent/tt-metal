# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Quasar fused pack emits the relu and L1 accumulation config calls independently."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python_tests"))

from fuser.quasar.packer import common  # noqa: E402
from helpers.format_config import DataFormat  # noqa: E402
from helpers.llk_params import (  # noqa: E402
    DestAccumulation,
    L1Accumulation,
    PackerReluType,
)


def _config(relu_used, l1_acc_used):
    return SimpleNamespace(
        pack_relu_used=relu_used,
        pack_l1_acc_used=l1_acc_used,
        dest_acc=DestAccumulation.No,
        sentinel=SimpleNamespace(_pack_src=DataFormat.Float16_b),
    )


def _node(relu, l1_acc):
    return SimpleNamespace(
        pack_relu=relu, relu_threshold=0.0, pack_l1_accumulation=l1_acc
    )


def _emit(config, node):
    return (
        common.relu_config(config, None, node),
        common.l1_accumulation_config(config, None, node),
    )


def test_relu_only_emits_no_l1_acc_call():
    relu, l1_acc = _emit(
        _config(True, False), _node(PackerReluType.ZeroRelu, L1Accumulation.No)
    )
    assert "_llk_pack_relu_config_" in relu
    assert l1_acc == ""


def test_l1_acc_only_emits_no_relu_call():
    relu, l1_acc = _emit(
        _config(False, True), _node(PackerReluType.NoRelu, L1Accumulation.Yes)
    )
    assert relu == ""
    assert "_llk_pack_set_l1_acc_" in l1_acc


def test_both_emit_both_calls():
    relu, l1_acc = _emit(
        _config(True, True), _node(PackerReluType.ZeroRelu, L1Accumulation.Yes)
    )
    assert "_llk_pack_relu_config_" in relu
    assert "_llk_pack_set_l1_acc_" in l1_acc


def test_neither_emits_nothing():
    assert _emit(
        _config(False, False), _node(PackerReluType.NoRelu, L1Accumulation.No)
    ) == ("", "")
