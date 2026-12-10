# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The op's regimes by name, and the knob that pins one.

`split=` names a regime of `SPLIT_NAMES`; the program builder (`blocking`) then ranks only that regime's candidates
and reports the same name. A regime that cannot take the call is refused with ValueError. Each test pins one regime,
runs the op's program, and checks the result against torch.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.matmul.matmul_test_utils import (
    put,
    random_operands,
    read,
    reference,
    run_program,
    sharded_memory_config,
)
from tests.ttnn.utils_for_testing import assert_with_pcc
from ttnn.operations.generated.matmul import matmul
from ttnn.operations.generated.matmul import matmul_program_artifacts as P
from ttnn.operations.generated.matmul.matmul import prepare


def _width(shard):
    """Width shards of this shape on the first two cores of the grid's first row."""
    return sharded_memory_config(ttnn.ShardStrategy.WIDTH, shard, cores=(2, 1))


def _call(device, case):
    """(torch a, torch b, device a, device b, keyword arguments of the op)."""
    # every operand in DRAM: the per-NEO, shared and multicast regimes and a K split can take it
    if case == "dram_64x256x64":
        ta, tb, a, b = random_operands(device, (1, 1, 64, 256), (1, 1, 256, 64))
        return ta, tb, a, b, {}
    # Llama's small-grid call: a and the result width-sharded on 2 cores, b in DRAM (the resident and lean regimes
    # can take it)
    torch.manual_seed(0)
    ta, tb = torch.randn(1, 1, 32, 64, dtype=torch.bfloat16), torch.randn(1, 1, 64, 128, dtype=torch.bfloat16)
    a = put(ta, device, memory_config=_width((32, 32)))
    b = put(tb, device)
    return ta, tb, a, b, {"memory_config": _width((32, 64)), "dtype": ttnn.bfloat16}


def _blocking(a, b, call, split=None):
    """The blocking the program builder gives the call the entry point prepared, free or pinned to a regime."""
    return P.blocking(
        a, b, call["output"], bool(call["config"].fp32_dest_acc_en), activation=call["activation"], split=split
    )


def _run(a, b, call, split):
    """The op's program for the prepared call, pinned to a regime."""
    return run_program(a, b, call["output"], call["config"], activation=call["activation"], split=split)


@pytest.mark.parametrize("split", list(P.SPLIT_NAMES))
@pytest.mark.parametrize("case", ["dram_64x256x64", "llama_sharded"])
def test_pinned_split(device, case, split, expect_error):
    ta, tb, a, b, kwargs = _call(device, case)
    call = prepare(a, b, **kwargs)
    try:
        k = _blocking(a, b, call, split)
    except ValueError as exc:
        assert split in str(exc), exc
        with expect_error(ValueError, "cannot take the call"):
            _run(a, b, call, split)
        return
    assert k["split"] == split
    assert_with_pcc(reference(ta, tb), read(_run(a, b, call, split)), 0.999)


@pytest.mark.parametrize("case", ["dram_64x256x64", "llama_sharded"])
def test_pick_is_named(device, case):
    """Free of a pin, the op runs a regime of SPLIT_NAMES, and pinning that regime names the same one."""
    ta, tb, a, b, kwargs = _call(device, case)
    call = prepare(a, b, **kwargs)
    k = _blocking(a, b, call)
    assert k["split"] in P.SPLIT_NAMES
    assert _blocking(a, b, call, k["split"])["split"] == k["split"]
    assert_with_pcc(reference(ta, tb), read(matmul(a, b, **kwargs)), 0.999)
