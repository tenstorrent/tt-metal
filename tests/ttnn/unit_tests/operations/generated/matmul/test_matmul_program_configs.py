# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tests of matmul's `program_config` argument: the unified, 2D and Reuse configs.

- every config is a hint. Of either home of the config classes (tt-metal's Quasar matmul's, and `ttnn.<name>`
  where the general matmul has one), the result is bit-identical to the call without a config;
- under a 2D or a Reuse config and a sharded config without a shard spec, the shards are the config's
  `[per_core_M * 32, per_core_N * 32]`;
- the families that do not run on Quasar (the DRAM-sharded configs, a 1D config with `gather_in0=True`) are
  refused by name.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.matmul.matmul_test_utils import (
    HIFI4,
    program_config,
    quasar_config_classes,
    random_operands,
    read_untilized,
    reference,
)
from tests.ttnn.utils_for_testing import assert_with_pcc
from ttnn.operations.generated.matmul import matmul
from ttnn.operations.generated.matmul.axes import CONFIG_CLASSES

# Fields as the tests of tt-metal's Quasar matmul give them; a deliberately unhelpful grid (1 x 1) for the legacy
# ones, which the op must ignore.
_FIELDS = {
    "unified": {},
    "2d": dict(
        compute_with_storage_grid_size=(1, 1),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=2,
        out_block_h=2,
        out_block_w=2,
        per_core_M=2,
        per_core_N=2,
        transpose_mcast=False,
        fused_activation=None,
    ),
    "reuse": dict(
        compute_with_storage_grid_size=(1, 1),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=2,
        per_core_M=1,
        per_core_N=2,
    ),
}


def _families():
    """(family, class) for every class of the three families this build has, in both homes of the classes."""
    found = []
    for family in _FIELDS:
        name = CONFIG_CLASSES[family]
        for home, where in ((quasar_config_classes(), "quasar"), (ttnn, "ttnn")):
            cls = getattr(home, name, None) if home is not None else None
            if cls is not None:
                found.append(pytest.param(family, cls, id=f"{family}-{where}"))
    return found


def _make(cls, fields):
    fields = dict(fields)
    if "compute_with_storage_grid_size" in fields:
        fields["compute_with_storage_grid_size"] = ttnn.CoreCoord(*fields["compute_with_storage_grid_size"])
    return cls(**fields)


@pytest.mark.parametrize("family, cls", _families())
def test_config_is_a_hint(device, family, cls):
    """The config changes nothing in the result: bit-identical to the call without one."""
    ta, tb, a, b = random_operands(device, (1, 1, 128, 128), (1, 1, 128, 96), seed=3)
    plain = ttnn.to_torch(matmul(a, b, compute_kernel_config=HIFI4))
    hinted = ttnn.to_torch(matmul(a, b, compute_kernel_config=HIFI4, program_config=_make(cls, _FIELDS[family])))
    assert torch.equal(plain, hinted)
    assert_with_pcc(reference(ta, tb), hinted.float(), 0.998)


@pytest.mark.parametrize(
    "family, how, per_core, cores",
    [
        ("2d", "block", (1, 2), 8),  # 128 x 128 result: 4 x 4 tiles in shards of 1 x 2 tiles, 2 across x 4 down
        ("reuse", "height", (1, 4), 4),  # 4 shards of one tile row each
    ],
)
def test_auto_shards_from_config(device, family, how, per_core, cores):
    ta, tb, a, b = random_operands(device, (1, 1, 128, 64), (1, 1, 64, 128), seed=4)
    fields = dict(_FIELDS[family], per_core_M=per_core[0], per_core_N=per_core[1])
    config = program_config(family, **fields)
    out = matmul(a, b, memory_config=getattr(ttnn, f"L1_{how.upper()}_SHARDED_MEMORY_CONFIG"), program_config=config)
    spec = out.memory_config().shard_spec
    assert tuple(spec.shape) == (per_core[0] * 32, per_core[1] * 32)
    assert spec.grid.num_cores() == cores
    assert_with_pcc(reference(ta, tb), read_untilized(out), 0.99)


@pytest.mark.parametrize(
    "family, fields",
    [
        ("dram_sharded", dict(in0_block_w=1, per_core_M=1, per_core_N=1)),
        (
            "1d",
            dict(
                compute_with_storage_grid_size=(1, 1),
                in0_block_w=1,
                out_subblock_h=1,
                out_subblock_w=1,
                per_core_M=1,
                per_core_N=4,
                fuse_batch=True,
                mcast_in0=False,
                gather_in0=True,
            ),
        ),
    ],
)
def test_refused_by_name(device, family, fields, expect_error):
    """The op reads these as the program configs "dram_sharded" and "1d_gather_in0", which it does not support."""
    _, _, a, b = random_operands(device, (1, 1, 32, 64), (1, 1, 64, 128))
    with expect_error(NotImplementedError, f"matmul: program_config='{family}"):
        matmul(a, b, program_config=program_config(family, **fields))
