# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The sparse prefill MoE is on by default (host): the run-config switch and the MoE config it feeds."""

from types import SimpleNamespace

import pytest

from models.demos.qwen38_flash_next.tt.moe import MoEConfig
from models.demos.qwen38_flash_next.tt.run_config import SPARSE_PREFILL_ENV, RunConfig


@pytest.mark.parametrize(("value", "expected"), [(None, True), ("1", True), ("0", False)])
def test_switch_defaults_on(value, expected):
    environ = {} if value is None else {SPARSE_PREFILL_ENV: value}
    assert RunConfig.from_env(environ).sparse_prefill is expected


def _args(**kw):
    return SimpleNamespace(
        dim=2560,
        moe_num_experts=512,
        moe_top_k=10,
        moe_intermediate_size=640,
        moe_shared_intermediate_size=640,
        moe_norm_topk_prob=True,
        **kw,
    )


def test_moe_config_follows_the_args():
    assert MoEConfig.from_args(_args(moe_sparse_prefill=True)).sparse_prefill
    assert not MoEConfig.from_args(_args(moe_sparse_prefill=False)).sparse_prefill
    assert not MoEConfig.from_args(_args()).sparse_prefill  # args built without the switch (tests): dense
