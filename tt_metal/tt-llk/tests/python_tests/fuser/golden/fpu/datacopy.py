# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import torch
from helpers.chip_architecture import ChipArchitecture
from helpers.format_config import DataFormat
from helpers.golden_generators import DataCopyGolden, get_golden_generator
from helpers.llk_params import BroadcastType

from ..state import tile_dimensions


def keeps_subnormals(node, config, data_format) -> bool:
    # Quasar's Src zero flags clamp a subnormal only where the unpacker writes SrcA/SrcB
    # ("Src Reg Zero Flags", Tensix NEO spec), so a same-format unpack to Dest keeps it.
    return (
        config.architecture == ChipArchitecture.QUASAR
        and node.unpack_to_dest.value
        and data_format in (DataFormat.Float16_b, DataFormat.Float32)
        and node.src_a is not None
        and node.src_a.data_format == data_format
    )


def datacopy_golden(call, state, node, operation, config):
    dimensions = tile_dimensions(operation.tile_shape)
    data_format = (
        node.src_a.data_format if node.unpack_to_dest.value else node.src_format
    )
    # The Dst format decides: a conversion on the way to Dest is not a same-format unpack.
    keep_subnormals = keeps_subnormals(node, config, node.dest_format)
    for tile in call.tiles:
        tensor_a, tensor_b = state.source_registers.pop()
        source = tensor_b if node.broadcast_type != BroadcastType.None_ else tensor_a
        if source is None:
            source = torch.zeros(dimensions)
        result = get_golden_generator(DataCopyGolden)(
            source,
            data_format,
            num_faces=operation.tile_shape.total_num_faces(),
            input_dimensions=dimensions,
            face_r_dim=operation.tile_shape.face_r_dim,
            tile_shape=operation.tile_shape,
        )
        if keep_subnormals:
            unflushed = source.flatten()[: result.numel()].to(result.dtype)
            subnormal = (unflushed != 0) & (
                unflushed.abs() < torch.finfo(unflushed.dtype).tiny
            )
            result = torch.where(subnormal, unflushed, result)
        state.dest.set(tile.dest, result.reshape(dimensions))
