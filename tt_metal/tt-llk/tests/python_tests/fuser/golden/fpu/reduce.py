# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import torch
from helpers.chip_architecture import ChipArchitecture
from helpers.llk_params import ReducePool

from ..state import tile_dimensions
from .reduce_common import dense_reduce_tile, reduce_tile


def reduce_golden(call, state, node, operation, config):
    dimensions = tile_dimensions(node.src_a.tile_shape)
    tensor_a, tensor_b = state.source_registers.pop_operands(dimensions)
    reduced = reduce_tile(tensor_a, tensor_b, config, operation, node)
    if config.architecture == ChipArchitecture.QUASAR:
        reduced = dense_reduce_tile(
            reduced, node.fpu.reduce_dim, tile_dimensions(operation.tile_shape)
        )
    if call.dest not in state.dest.written_tiles:
        state.dest.set(call.dest, reduced)
    elif node.fpu.reduce_pool == ReducePool.Max:
        state.dest.set(call.dest, torch.maximum(state.dest.get(call.dest), reduced))
    else:
        state.dest.set(call.dest, state.dest.get(call.dest) + reduced)
