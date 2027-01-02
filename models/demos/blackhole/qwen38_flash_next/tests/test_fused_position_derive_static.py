# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device contract of ``position_derive``'s staging: at every resident allocated context, the L1 stage each kernel
lays out (its ``stage_bytes`` chain, evaluated from the kernel source) fits in the CB its program declares, and
``stage_bytes`` / ``lanes_stage_bytes`` are the kernels' sizes."""

from __future__ import annotations

import ast
import operator
import re

import pytest

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa
from models.demos.blackhole.qwen38_flash_next.ttnn.builder import RESIDENT_QSA_CACHE_CAPACITIES
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import position_derive as pd
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.BitAnd: operator.and_}


def _kernel_stage_bytes(kernel: str, blocks: int) -> int:
    """The kernel's ``stage_bytes``: its ``constexpr uint32_t`` chain evaluated at ``blocks`` compressed blocks."""

    source = re.sub(r"//[^\n]*", "", (fp.REPO_ROOT / kernel).read_text())
    chain = dict(re.findall(r"constexpr uint32_t (\w+)\s*=\s*([^;]+);", source))
    named = {"blocks": blocks, "slots": qsa.SPARSE_INDEX_CAPACITY, "rope_dim": pd.ROPE_DIM}

    def value(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in named:
                return named[node.id]
            return value(ast.parse(re.sub(r"\b(\d+)u\b", r"\1", chain[node.id].strip()), mode="eval").body)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            return ~value(node.operand) & 0xFFFFFFFF
        return OPERATORS[type(node.op)](value(node.left), value(node.right))

    return value(ast.Name("stage_bytes"))


class _Tensor:
    """What the wrappers read from their tensors (and from the mesh) before the launch."""

    def __init__(self, shape, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
        self.shape, self.dtype, self.layout = tuple(shape), dtype, layout

    def device(self):
        return self

    def compute_with_storage_grid_size(self):
        return ttnn.CoreCoord(pd.LANE_COLUMNS, pd.TILE // pd.LANE_COLUMNS)

    def buffer_address(self) -> int:
        return 0

    def tensor_topology(self):
        return None


def _declared_stage_bytes(monkeypatch, blocks: int) -> dict[str, int]:
    """The stage CB bytes the two forms' programs declare at ``blocks``: the wrappers run on fake tensors and their
    program descriptors are kept instead of launched."""

    launched = []
    monkeypatch.setattr(pd, "prepare", lambda mesh, blocks: [_Tensor((1,), ttnn.bfloat16) for _ in range(3)])
    monkeypatch.setattr(fp, "allocate", lambda shape, dtype, layout, mesh, *args: _Tensor(shape, dtype, layout))
    monkeypatch.setattr(fp, "accessor_args", lambda tensor: [])
    monkeypatch.setattr(fp, "run_program", lambda tensors, descriptor, meta=None: launched.append(descriptor))
    scalar, row = _Tensor((1, 1, 1, 1), ttnn.uint32), _Tensor((1, 1, 1, pd.TILE), ttnn.uint32)
    table = _Tensor((1, 1, blocks * qsa.COMPRESS_RATIO, pd.ROPE_DIM), ttnn.bfloat16)
    pd.position_derive(scalar, table, table, blocks=blocks, rope_shift=scalar)
    pd.position_derive_lanes(row, row, table, table, blocks=blocks, lanes=8, rope_shift_row=row)
    assert len(launched) == 2 and all(len(descriptor.cbs) == 1 for descriptor in launched)
    return {kernel: descriptor.cbs[0].total_size for kernel, descriptor in zip((pd.KERNEL, pd.LANES_KERNEL), launched)}


@pytest.mark.parametrize("allocated_context", RESIDENT_QSA_CACHE_CAPACITIES)
@pytest.mark.parametrize("kernel", [pd.KERNEL, pd.LANES_KERNEL], ids=["derive", "derive_lanes"])
def test_the_stage_fits_the_declared_cb(kernel, allocated_context, monkeypatch):
    blocks = allocated_context // qsa.COMPRESS_RATIO
    stage, declared = _kernel_stage_bytes(kernel, blocks), _declared_stage_bytes(monkeypatch, blocks)[kernel]
    assert stage <= declared, f"{kernel} stages {stage} bytes in a {declared}-byte CB at context {allocated_context}"


@pytest.mark.parametrize("allocated_context", RESIDENT_QSA_CACHE_CAPACITIES)
def test_stage_bytes_are_the_kernels(allocated_context):
    blocks = allocated_context // qsa.COMPRESS_RATIO
    assert pd.stage_bytes(blocks) == _kernel_stage_bytes(pd.KERNEL, blocks)
    assert pd.lanes_stage_bytes(blocks) == _kernel_stage_bytes(pd.LANES_KERNEL, blocks)
