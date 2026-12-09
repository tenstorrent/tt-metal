# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the aten_softmax pre-migration suite: inputs, the reference check and the route fixture.

The reference and the tolerances are the golden suite's own (``eval/golden_tests/aten_softmax/helpers.py``):
torch's ATen op in float64 over x's values, rounded once to x's dtype; float32 within rtol 4e-6, bfloat16 within one
ULP with at least 99% of the elements exact; -inf inputs give exactly 0 (or -inf in log_softmax); the output's tile
padding all zeros. Device inputs carry NaN in their tile padding, so a kernel that reads padding as data fails.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch
import ttnn

from eval.golden_tests.aten_softmax.helpers import (  # type: ignore
    check_softmax,
    create_ttnn_input_tensor,
    make_input,
    pytorch_aten_softmax,
)

F32, BF16, TILE = ttnn.float32, ttnn.bfloat16, ttnn.TILE_LAYOUT
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
_TORCH_DTYPE = {F32: torch.float32, BF16: torch.bfloat16}
_ACCEPTANCE_MODULE = "aten_softmax_pre_migration_acceptance"


def acceptance_module():
    """``test_acceptance.py`` loaded once under its own name, so other files of the suite call the operation through
    the same driver-written route fixture (``aten_softmax_op``)."""
    module = sys.modules.get(_ACCEPTANCE_MODULE)
    if module is None:
        spec = importlib.util.spec_from_file_location(
            _ACCEPTANCE_MODULE, Path(__file__).resolve().with_name("test_acceptance.py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[_ACCEPTANCE_MODULE] = module
        spec.loader.exec_module(module)
    return module


def masked_input(shape, dtype, dim, *, whole_rows, seed=0):
    """3 * randn with -inf masks along `dim` (an attention mask on any dim): each row keeps a seeded prefix of 1..n
    elements and is -inf after it (a cache's unused slots). With `whole_rows`, every fifth row is all -inf (a fully
    masked query: safe_softmax's zeros; torch's softmax and log_softmax give NaN there, so only safe_softmax uses it).
    """
    g = torch.Generator().manual_seed(seed)
    x = 3 * torch.randn(tuple(shape), generator=g, dtype=torch.float64)
    y = x.movedim(dim, -1).contiguous()
    n = y.shape[-1]
    rows = y.reshape(-1, n)
    keep = torch.randint(1, n + 1, (rows.shape[0], 1), generator=g)
    rows = torch.where(torch.arange(n).reshape(1, -1) < keep, rows, float("-inf"))
    if whole_rows:
        rows[::5] = float("-inf")
    return rows.reshape(y.shape).movedim(-1, dim).contiguous().to(_TORCH_DTYPE[dtype])


def build_input(shape, dtype, dim, mode, values="randn", seed=0, kv_len=None):
    """x on the host: the golden make_input ("randn", "large", "ties", "causal", "neg_inf_rows"; all but "randn" along
    the last dim) or "masked" (masked_input, along any dim)."""
    if values == "masked":
        return masked_input(shape, dtype, dim, whole_rows=mode == "safe_softmax", seed=seed)
    return make_input(shape, dtype, values=values, dim=dim, kv_len=kv_len, seed=seed)


def to_device(x, device, dtype, memory_config=None):
    """x on the device, TILE, interleaved at `memory_config` (DRAM by default), its tile padding NaN."""
    return create_ttnn_input_tensor(x, device, dtype=dtype, layout=TILE, memory_config=memory_config or DRAM)


def check_output(out, x, dim, mode, dtype, *, memory_config=None, tx=None):
    """The golden check (shape, dtype, TILE, values, specials, zero padding), then placement: a device tensor at
    `memory_config` (DRAM interleaved when None), in a buffer of its own when `tx` (the input) is given."""
    expected = pytorch_aten_softmax(x, dim, mode)
    check_softmax(out, expected, x=x, dim=dim, mode=mode, dtype=dtype, expected_layout=TILE)
    want = memory_config or DRAM
    assert ttnn.is_tensor_storage_on_device(out), "the output must be a device tensor"
    assert out.memory_config() == want, f"output memory_config {out.memory_config()} != {want}"
    if tx is not None and tx.memory_config().buffer_type == out.memory_config().buffer_type:
        assert out.buffer_address() != tx.buffer_address(), "the output must not overwrite the input's buffer"


def check_input_untouched(tx, x):
    """The input's logical values are as uploaded (the op never writes x)."""
    back = ttnn.to_torch(tx)
    assert back.dtype == x.dtype and torch.equal(back.reshape(x.shape), x), "the op changed its input"


def entries(device):
    return device.num_program_cache_entries()


def reset_program_cache(device):
    """A known cache state: empty, caching on."""
    device.enable_program_cache()
    device.clear_program_cache()
    assert entries(device) == 0
