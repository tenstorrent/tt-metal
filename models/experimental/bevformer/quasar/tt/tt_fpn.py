# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""FPN neck for BEVFormer.

Lateral 1x1 convs, a top-down upsample-and-add, then the output convs. Extra
convs, when the reference FPN has them, run on the last (coarsest) output.
"""

import ttnn
from models.experimental.bevformer.quasar.tt.tt_host_fallback import index, qttnn
from models.experimental.bevformer.quasar.tt.tt_common import TTConv2D, signpost


def _to_dram(out):
    """An output conv's level, interleaved in DRAM. A level that fits L1 comes out in conv2d's
    shards; the levels live through the whole detector, and one left in L1 shrinks what the
    encoder's attention can stage there."""
    if not out.is_sharded():
        return out
    moved = qttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(out)
    return moved


class TTConvModule:
    """One FPN convolution.

    Accumulates in an fp32 destination register. The call returns the output tensor only; the
    top-down pass reads a lateral conv's input height and width, which a 1x1 conv keeps.
    """

    def __init__(
        self,
        conv_args,
        conv_pth,
        device=None,
        act_block_h=None,
        dealloc_act=True,
        dram_activation=False,
        dram_conv_slices=None,
        weights_dtype=ttnn.bfloat16,
        input_dtype=ttnn.bfloat16,
        input_layout=ttnn.TILE_LAYOUT,
        output_layout=ttnn.TILE_LAYOUT,
    ):
        self.conv = TTConv2D(
            conv_args.conv,
            conv_pth.conv,
            device=device,
            weights_dtype=weights_dtype,
            dealloc_act=dealloc_act,
            fp32_dest_acc_en=True,
            act_block_h=act_block_h,
            dram_activation=dram_activation,
            dram_conv_slices=dram_conv_slices,
            input_dtype=input_dtype,
            input_layout=input_layout,
            output_layout=output_layout,
        )

    def __call__(self, x):
        x = self.conv(x)
        return x[0]


class TTFPN:
    """Feature pyramid over the backbone levels, built from ``create_fpn_parameters``' ``params``,
    whose ``tt_kwargs`` holds the memory and precision arguments below, the ones the weights were
    prepared for.

    ``input_dtypes`` are the dtypes of the backbone levels the FPN reads, in order.
    ``dram_activation_levels`` lists the pyramid levels whose lateral and output convs
    keep their activations in DRAM, for levels too large for L1; their 3x3 convs run in
    ``dram_conv_slices`` width slices, or ``output_conv_dram_conv_slices[level]`` (0: height slices,
    as many as conv2d picks) for a level's output conv, with act_block_h ``output_conv_act_block_h``. ``weights_dtype``
    is the convs' weight dtype.
    """

    def __init__(self, params, device, input_dtypes):
        conv_args, conv_pth = params.conv_args, params
        config = params.tt_kwargs
        dram_activation_levels = config["dram_activation_levels"]
        dram_conv_slices = config["dram_conv_slices"]
        output_conv_dram_conv_slices = config["output_conv_dram_conv_slices"]
        output_conv_act_block_h = config["output_conv_act_block_h"]
        weights_dtype = config["weights_dtype"]
        # With per_camera the convs are built for one camera and __call__ runs the cameras one by one.
        self.per_camera = config.get("per_camera", False)
        assert conv_args.add_extra_convs == "on_output", f"extra convs {conv_args.add_extra_convs!r} are not supported"
        self.lateral_convs = []
        self.fpn_convs = []
        self.relu_before_extra_convs = conv_args.relu_before_extra_convs
        num_levels = len(conv_args.lateral_convs)
        assert len(input_dtypes) == num_levels, f"{num_levels} levels, got {len(input_dtypes)} input dtypes"
        # Each level keeps its input's dtype through its lateral conv and the top-down add.
        # The top-down pass turns every level but the lowest to ROW_MAJOR for the upsample, and
        # the lowest goes to ROW_MAJOR for its output conv: the DRAM-sliced convs reshape their
        # input to NHWC and their output back, which in TILE copies a tensor whose width is not a
        # tile multiple.
        output_conv_layouts = [ttnn.ROW_MAJOR_LAYOUT] * num_levels
        output_conv_dtypes = [ttnn.bfloat16] * num_levels
        for i in range(num_levels):
            self.lateral_convs.append(
                TTConvModule(
                    conv_args.lateral_convs[i],
                    conv_pth.fpn.lateral_convs[str(i)],
                    device=device,
                    dram_activation=i in dram_activation_levels,
                    dram_conv_slices=dram_conv_slices,
                    weights_dtype=weights_dtype,
                    input_dtype=input_dtypes[i],
                )
            )
        for i in range(num_levels):
            in_dram = i in dram_activation_levels
            self.fpn_convs.append(
                TTConvModule(
                    conv_args.fpn_convs[i],
                    conv_pth.fpn.fpn_convs[str(i)],
                    device=device,
                    act_block_h=output_conv_act_block_h if in_dram else None,
                    dram_activation=in_dram,
                    dram_conv_slices=output_conv_dram_conv_slices.get(i, dram_conv_slices),
                    weights_dtype=weights_dtype,
                    input_dtype=output_conv_dtypes[i],
                    input_layout=output_conv_layouts[i],
                    output_layout=ttnn.ROW_MAJOR_LAYOUT,
                )
            )
        for i in range(num_levels, len(conv_args.fpn_convs)):
            self.fpn_convs.append(
                TTConvModule(
                    conv_args.fpn_convs[i],
                    conv_pth.fpn.fpn_convs[str(i)],
                    device=device,
                    dealloc_act=False,
                    weights_dtype=weights_dtype,
                    input_dtype=output_conv_dtypes[-1],
                    input_layout=ttnn.ROW_MAJOR_LAYOUT,
                )
            )

    def __call__(self, input_tensor):
        if not self.per_camera:
            return self._forward(input_tensor)
        # Each level is (1, 1, N*H*W, C); a camera's rows are its H*W consecutive rows.
        level_rows = [conv.conv.input_height * conv.conv.input_width for conv in self.lateral_convs]
        num_cams = input_tensor[0].shape[-2] // level_rows[0]
        if num_cams == 1:
            # ttnn.concat would return the lone camera's levels themselves, which the deallocation below frees.
            return tuple(self._forward(list(input_tensor)))
        cameras = []
        for camera in range(num_cams):
            levels = [
                qttnn.slice(level, [0, 0, camera * rows, 0], [1, 1, (camera + 1) * rows, level.shape[-1]])
                for level, rows in zip(input_tensor, level_rows)
            ]
            cameras.append(self._forward(levels))
        for level in input_tensor:
            ttnn.deallocate(level)
        outs = []
        for level in zip(*cameras):
            outs.append(qttnn.concat(list(level), dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG))
            for camera_level in level:
                ttnn.deallocate(camera_level)
        return tuple(outs)

    def _forward(self, input_tensor):
        signpost(header="TTNN FPN Forward Start")
        laterals = []
        for i, lateral_conv in enumerate(self.lateral_convs):
            output = lateral_conv(input_tensor[i])
            ttnn.deallocate(input_tensor[i])
            laterals.append(output)

        outs = []
        used_backbone_levels = len(laterals)

        for i in range(used_backbone_levels - 1, 0, -1):
            laterals[i] = qttnn.to_layout(laterals[i], ttnn.ROW_MAJOR_LAYOUT)
            # A lateral conv is 1x1, so its output has its input level's size.
            level = self.lateral_convs[i].conv
            lower_level = self.lateral_convs[i - 1].conv
            laterals_reshaped = qttnn.reshape(
                laterals[i], (level.batch_size, level.input_height, level.input_width, laterals[i].shape[-1])
            )
            laterals_upsample = qttnn.upsample(laterals_reshaped, 2)
            # The reference interpolates to the lower level's exact size; a 2x upsample
            # overshoots it by one row or column wherever that level's size is odd.
            laterals_sliced = index(laterals_upsample)[:, : lower_level.input_height, : lower_level.input_width, :]
            laterals_sliced = qttnn.reshape(
                laterals_sliced,
                [
                    1,
                    1,
                    laterals_sliced.shape[0] * laterals_sliced.shape[1] * laterals_sliced.shape[2],
                    laterals_sliced.shape[-1],
                ],
            )

            laterals_sliced = qttnn.to_memory_config(laterals_sliced, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            # Added in ROW_MAJOR, the layout the upsample emits and the output conv reads: the lower
            # lateral untilizes once, where a TILE add would tilize the upsample and untilize the sum.
            lower = qttnn.to_layout(laterals[i - 1], ttnn.ROW_MAJOR_LAYOUT)
            laterals[i - 1] = qttnn.add(lower, laterals_sliced)
        # Every level leaves L1 before the first output conv, whose circular buffers would clash
        # with a level still there.
        laterals = [qttnn.to_memory_config(lateral, memory_config=ttnn.DRAM_MEMORY_CONFIG) for lateral in laterals]
        for i in range(used_backbone_levels):
            lateral = qttnn.to_layout(laterals[i], ttnn.ROW_MAJOR_LAYOUT)
            # Every backbone level comes out ROW_MAJOR (a single-slice DRAM conv runs on the L1 path
            # for it, TTConv2D): its consumer splits the cameras in ROW_MAJOR anyway
            # (TTPerceptionTransformer.camera_features), and the extra conv reshapes the last level
            # to NHWC, which in TILE copies it, as its width is not a tile multiple.
            # The extra conv's weights are prepared for an interleaved DRAM input.
            outs.append(_to_dram(self.fpn_convs[i](lateral)))
        for i in range(used_backbone_levels, len(self.fpn_convs)):
            extra_source = outs[-1]
            if i > used_backbone_levels and self.relu_before_extra_convs:
                extra_source = qttnn.relu(extra_source)
            # An extra conv reads ROW_MAJOR and emits TILE, so a second one takes the first's output
            # untilized.
            if extra_source.layout != ttnn.ROW_MAJOR_LAYOUT:
                extra_source = qttnn.to_layout(extra_source, ttnn.ROW_MAJOR_LAYOUT)
            outs.append(_to_dram(self.fpn_convs[i](extra_source)))
        signpost(header="TTNN FPN Forward End")
        return tuple(outs)
