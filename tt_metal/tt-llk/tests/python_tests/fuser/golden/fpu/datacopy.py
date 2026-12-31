# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import torch
from helpers.golden_generators import DataCopyGolden, get_golden_generator
from helpers.llk_params import AccToDest, BroadcastType

from ..state import tile_dimensions


def datacopy_golden(call, state, node, operation, config):
    dimensions = tile_dimensions(operation.tile_shape)
    for tile in call.tiles:
        tensor_a, tensor_b = state.source_registers.pop()
        source = tensor_b if node.broadcast_type != BroadcastType.None_ else tensor_a
        if source is None:
            source = torch.zeros(dimensions)
        result = get_golden_generator(DataCopyGolden)(
            source,
            node.src_a.data_format if node.unpack_to_dest.value else node.src_format,
            num_faces=operation.tile_shape.total_num_faces(),
            input_dimensions=dimensions,
            face_r_dim=operation.tile_shape.face_r_dim,
            tile_shape=operation.tile_shape,
        )
        result = result.reshape(dimensions)
        if node.acc_to_dest == AccToDest.Yes:
            result = result + state.dest.get(tile.dest)
        state.dest.set(tile.dest, result)
