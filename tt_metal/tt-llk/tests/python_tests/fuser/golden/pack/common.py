# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from helpers.chip_architecture import ChipArchitecture
from helpers.format_config import DataFormat
from helpers.golden_generators import PackGolden
from helpers.llk_params import (
    DestAccumulation,
    L1Accumulation,
    PackerReluType,
    ReduceDimension,
)


def relu_threshold_format(config, pack_node) -> DataFormat:
    # A BH 32-bit Dst packed as FP16 goes through ReLU before its exponent is narrowed, so the threshold is BF16 bits
    if (
        config.architecture == ChipArchitecture.BLACKHOLE
        and config.dest_acc == DestAccumulation.Yes
        and pack_node.pack_src_format == DataFormat.Float16
    ):
        return DataFormat.Float16_b
    return pack_node.pack_src_format


def prepare_tile(src, state, pack_node, operation, config):
    tile = state.dest.get(src)
    reduce_dim = operation.reduce_dim
    if reduce_dim in (ReduceDimension.Row, ReduceDimension.Scalar):
        tile[:, 1:] = 0
    if reduce_dim in (ReduceDimension.Column, ReduceDimension.Scalar):
        tile[1:, :] = 0
    if pack_node.pack_relu != PackerReluType.NoRelu:
        threshold_format = relu_threshold_format(config, pack_node)
        relu_config = PackGolden.generate_relu_config(
            pack_node.pack_relu, pack_node.relu_threshold, threshold_format
        )
        tile = PackGolden.apply_relu(tile, relu_config, threshold_format)
    return tile


def append_tile(src, out, state, pack_node, operation, config):
    tile = prepare_tile(src, state, pack_node, operation, config)
    shape = pack_node.output.tile_shape
    packed = (
        tile.reshape(
            shape.num_faces_r_dim,
            shape.face_r_dim,
            shape.num_faces_c_dim,
            shape.face_c_dim,
        )
        .permute(0, 2, 1, 3)
        .flatten()
    )
    offset = out * shape.total_tile_size()
    if pack_node.pack_l1_accumulation == L1Accumulation.Yes:
        state.output.setdefault(offset, []).append(packed)
    else:
        state.output[offset] = [packed]
