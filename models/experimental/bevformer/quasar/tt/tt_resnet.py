# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Bottleneck ResNet backbone for BEVFormer: ResNet101 with a modulated deformable conv2 in
layer3 and layer4, or ResNet50 without one, as ``model_config`` selects.
Each BatchNorm is already folded into the conv before it.
"""

import math

import ttnn
from models.experimental.bevformer.quasar.tt.tt_host_fallback import qttnn
from models.experimental.bevformer.quasar.tt.tt_common import (
    quasar_ops,
    TTConv2D,
    conv_output_size,
    dst_tiles,
    grid_height_sharded,
    grid_shard_tiles,
    is_pointwise,
    largest_divisor,
    reduced_grid,
    signpost,
)
from models.experimental.bevformer.quasar.tt.tt_modulated_deform_conv import TTModulatedDeformConv2dDevice


class TTModulatedDeformConv2dPack:
    """DCNv2 conv together with the conv that predicts its offsets and mask.

    The geometry (stride, padding, dilation, input shape) comes from ``conv_args.conv_offset``,
    which shares it with the deformable conv.
    """

    def __init__(
        self,
        conv_args,
        conv_pth,
        device,
        input_dtype=ttnn.bfloat16,
        relu=False,
        weights_dtype=ttnn.bfloat16,
        sharded_input=False,
    ):
        """``weights_dtype`` is the offset conv's; ``sharded_input`` gives the DCN and the offset
        conv one height-sharded L1 input."""
        offset_args = conv_args.conv_offset
        # __call__ reshapes the input to the output's (B, H, W), which holds only at stride 1.
        # The DCN variants' caffe-style ResNet puts every stride on conv1 or the downsample shortcut.
        assert tuple(offset_args.stride) == (1, 1), f"DCN supports stride 1 only, got {offset_args.stride}"
        self.batch_size = offset_args.batch_size

        kernel_size = offset_args.kernel_size[0]
        self.device_dcn = TTModulatedDeformConv2dDevice(
            weight=conv_pth.weight,
            bias=conv_pth.bias,
            kernel_size=kernel_size,
            stride=tuple(offset_args.stride),
            padding=tuple(offset_args.padding),
            dilation=tuple(offset_args.dilation),
            device=device,
            input_shape=(offset_args.batch_size, offset_args.input_height, offset_args.input_width),
            relu=relu,
        )

        # The DCN's input, height-sharded over the grid in whole 32-row blocks where that pays
        # (``sharded_input``): the op gives each core the output rows of its own shard, so
        # most bilinear corners are in its own L1 and the rest in a neighbour's, instead of spread
        # over every core's. conv_offset then reads that same shard, so the block input reaches L1
        # once, as TILE, and is untilized there. Otherwise the DCN reads an interleaved L1 copy and
        # conv_offset a ROW_MAJOR one in DRAM.
        self.input_memory_config = None
        conv_offset_memory_config = ttnn.DRAM_MEMORY_CONFIG
        # A reduced grid's L1 holds neither a camera's whole input for conv_offset nor the DCN's L1
        # copy of it: conv_offset runs in the DRAM slices conv2d chooses, and the DCN reads its
        # input and offsets from DRAM.
        self.reduced_grid = reduced_grid(device)
        if sharded_input:
            rows = offset_args.batch_size * offset_args.input_height * offset_args.input_width
            self.input_memory_config = grid_height_sharded(
                device, grid_shard_tiles(device, rows), offset_args.in_channels
            )
            conv_offset_memory_config = self.input_memory_config

        # conv_offset emits DCNv2's offsets, in pixels and (y, x) order, then the mask logits, the
        # order the DCN op takes, and in ROW_MAJOR, the layout it reads. Its output is bfloat16
        # whatever the input dtype, since the offsets set the sampling positions. Offsets can
        # reach tens of pixels, and accumulating in a bfloat16 destination register errs by up to
        # a few of them, so the register is fp32. The partial sums conv2d writes back between
        # reduction blocks stay bfloat16 (packer_l1_acc is off): fp32 partial sums gain no
        # accuracy here. On the shared L1 input conv2d sizes its activation blocks to the whole
        # shard, and their buffers then overrun the L1 that input holds; one tile row at a time fits.
        self.conv_offset = TTConv2D(
            offset_args,
            conv_pth.conv_offset,
            device=device,
            weights_dtype=weights_dtype,
            fp32_dest_acc_en=True,
            input_dtype=input_dtype,
            input_layout=ttnn.ROW_MAJOR_LAYOUT,
            input_memory_config=conv_offset_memory_config,
            act_block_h=None if self.input_memory_config is None else ttnn.TILE_SIZE,
            dram_activation=self.reduced_grid,
            dram_conv_slices=0 if self.reduced_grid else None,
            output_dtype=ttnn.bfloat16,
            output_layout=ttnn.ROW_MAJOR_LAYOUT,
        )

    def __call__(self, x, memory_config=ttnn.DRAM_MEMORY_CONFIG):
        """``x`` is a (1, 1, B*H*W, C_in) tensor in conv2d's layout. Returns the
        (1, 1, B*H_out*W_out, C_out) output, also in conv2d's layout, interleaved in ``memory_config``,
        and its height and width."""
        if self.input_memory_config is not None:
            x = qttnn.to_memory_config(x, self.input_memory_config)
            if x.layout != ttnn.ROW_MAJOR_LAYOUT:
                x = qttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
            x_dcn = x
        else:
            # One untilize feeds both conv_offset and the DCN: conv2d reshapes its input
            # between flat and NHWC, which in TILE copies whenever the width is not a tile multiple.
            x = qttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
            # The DCN's reads are many small scattered sticks, which L1 serves far faster than
            # DRAM; conv_offset's weights are prepared for a DRAM input, so only the DCN gets the
            # L1 copy.
            x_dcn = x if self.reduced_grid else qttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
        offset_mask, out_h, out_w = self.conv_offset(x)
        if self.reduced_grid:
            # conv2d's DRAM path emits TILE when it runs one slice, whatever layout it was asked for.
            offset_mask = qttnn.to_layout(
                qttnn.to_memory_config(offset_mask, ttnn.DRAM_MEMORY_CONFIG), ttnn.ROW_MAJOR_LAYOUT
            )
        else:
            # conv2d's L1 path returns its output sharded, and the DCN op takes offset_mask only
            # interleaved; in L1, which serves the op's small per-row reads faster than DRAM.
            offset_mask = qttnn.sharded_to_interleaved(offset_mask, ttnn.L1_MEMORY_CONFIG)
        offset_mask = qttnn.reshape(offset_mask, (self.batch_size, out_h, out_w, offset_mask.shape[-1]))

        # At stride 1 the input has the output's height and width.
        x_nhwc = qttnn.reshape(x_dcn, (self.batch_size, out_h, out_w, x.shape[-1]))
        out = self.device_dcn(x_nhwc, offset_mask, memory_config)
        ttnn.deallocate(x_nhwc)
        ttnn.deallocate(offset_mask)
        return out, out_h, out_w


class TTResLayer:
    """One ResNet layer (layer1 .. layer4), one bottleneck per block in ``conv_pth``.

    ``input_dtype``, ``input_layout`` and ``dram_input`` describe the layer input, which
    only the first block reads. The other arguments go to every block, except with ``cameras``.

    With ``cameras``, the layer runs its blocks on that many cameras at a time with every activation
    in L1 (TTCameraBottleneck): each group's rows of the DRAM input go into L1, pass through every
    block there, and only the layer's output returns to DRAM. A strided first block runs on the whole
    batch first (``whole_first_block``) when its group would take more than
    CAMERA_INPUT_MAX_SHARD_BYTES per core of input and the copies made beside it
    (``_group_input_too_large``).
    Only that whole first block takes the DRAM, slicing, sharding, act_block_h and dtype arguments;
    the per-camera blocks size their own (TTCameraBottleneck) and emit bfloat16. Such a layer takes
    the weights of a DRAM layer.
    """

    CAMERA_INPUT_MAX_SHARD_BYTES = 512 * 1024

    def __init__(
        self,
        conv_args,
        conv_pth,
        device,
        dram_activation=False,
        dram_input=False,
        dram_conv_slices=None,
        block_sharded=False,
        fp32_acc=False,
        dcn_sharded_input=False,
        conv2_act_block_h=None,
        weights_dtype=ttnn.bfloat16,
        input_dtype=ttnn.bfloat16,
        input_layout=ttnn.TILE_LAYOUT,
        cameras=None,
    ):
        num_blocks = len(conv_pth)
        self.layer = []
        self.cameras = cameras
        self.whole_first_block = None
        if cameras is not None:
            if self._group_input_too_large(conv_args[0], cameras, device):
                self.whole_first_block = TTBottleneck(
                    conv_args[0],
                    conv_pth[0],
                    device,
                    dram_activation=dram_activation,
                    dram_input=dram_input,
                    dram_conv_slices=dram_conv_slices,
                    block_sharded=block_sharded,
                    fp32_acc=fp32_acc,
                    dcn_sharded_input=dcn_sharded_input,
                    conv2_act_block_h=conv2_act_block_h,
                    weights_dtype=weights_dtype,
                    input_dtype=input_dtype,
                    input_layout=input_layout,
                )
            start = 0 if self.whole_first_block is None else 1
            assert num_blocks > start, "a whole first block needs a per-camera block after it"
            first = conv_args[start].conv1
            assert first.batch_size % cameras == 0, f"{first.batch_size} cameras do not split into groups of {cameras}"
            self.batch_size = first.batch_size
            self.camera_rows = first.input_height * first.input_width
            self.in_channels = first.in_channels
            for j in range(start, num_blocks):
                self.layer.append(
                    TTCameraBottleneck(
                        conv_args[j],
                        conv_pth[j],
                        device,
                        cameras=cameras,
                        fp32_acc=fp32_acc,
                        dcn_sharded_input=dcn_sharded_input,
                        weights_dtype=weights_dtype,
                    )
                )
            if self.whole_first_block is None and self.layer[0].stride == (1, 1):
                assert (
                    input_layout == ttnn.TILE_LAYOUT
                ), "an unstrided per-camera block takes TILE rows into its linears"
            last = self.layer[-1]
            self.output_layout = self.group_output_layout(cameras, last.height, last.width)
            self.output_dtype = ttnn.bfloat16
            return
        for j in range(num_blocks):
            first = j == 0
            self.layer.append(
                TTBottleneck(
                    conv_args[j],
                    conv_pth[j],
                    device,
                    dram_activation=dram_activation,
                    dram_input=dram_input and first,
                    dram_conv_slices=dram_conv_slices,
                    block_sharded=block_sharded,
                    fp32_acc=fp32_acc,
                    dcn_sharded_input=dcn_sharded_input,
                    conv2_act_block_h=conv2_act_block_h,
                    weights_dtype=weights_dtype,
                    input_dtype=input_dtype if first else self.layer[-1].output_dtype,
                    input_layout=input_layout if first else ttnn.TILE_LAYOUT,
                )
            )
        self.output_layout = ttnn.TILE_LAYOUT
        self.output_dtype = self.layer[-1].output_dtype

    @staticmethod
    def group_output_layout(cameras, height, width):
        """The layout a layer emits whose blocks output ``height x width`` per camera: TILE, but
        ROW_MAJOR when it runs ``cameras`` at a time and a group's rows are not whole tiles
        (run_per_camera)."""
        if cameras is None or cameras * height * width % ttnn.TILE_SIZE == 0:
            return ttnn.TILE_LAYOUT
        return ttnn.ROW_MAJOR_LAYOUT

    @classmethod
    def _group_input_too_large(cls, block_args, cameras, device):
        """Whether a group's input to the strided first block with ``block_args``, with what the block
        holds beside it at the input's resolution, exceeds CAMERA_INPUT_MAX_SHARD_BYTES per core in
        bfloat16: the subsample is a second copy of the input, and with the stride on conv2 conv1's
        output is there too (TTCameraBottleneck)."""
        stride_conv = TTCameraBottleneck.stride_conv(block_args)
        if stride_conv is None:
            return False
        conv1 = block_args.conv1
        channels = conv1.in_channels + (conv1.out_channels if stride_conv == "conv2" else 0)
        shard_tiles = grid_shard_tiles(device, cameras * conv1.input_height * conv1.input_width)
        return shard_tiles * ttnn.TILE_SIZE * channels * 2 > cls.CAMERA_INPUT_MAX_SHARD_BYTES

    def __call__(self, x, subsample=None):
        """``subsample``: see TTBottleneck; it goes to the first block."""
        if self.cameras is not None:
            return self.run_per_camera([self], x, first_subsample=subsample)
        x = self.layer[0](x, subsample=subsample)
        for block in self.layer[1:]:
            x = block(x)
        return x

    @staticmethod
    def run_per_camera(layers, x, group_input=None, first_subsample=None, next_conv1=None):
        """Consecutive per-camera ``layers`` with one group size on the DRAM batch ``x``, a group of
        cameras at a time: its rows go into L1, pass through every block of every layer there, and
        the last layer's output is written back into one DRAM batch. ``group_input``, given a group's
        index, returns its input already in L1 instead, and ``x`` is then None. Apart from that
        output, DRAM sees only a whole first block, a group whose rows start inside a tile row
        (``slice_group``) and a DCN without a sharded input.

        Each group writes its rows straight into the batch (``slice_write``) rather than the groups
        being concatenated afterwards, which would copy the whole batch once more. A group whose rows
        are whole tiles writes its TILE shards as they are. A tiled write must start on a tile row,
        so groups whose rows are not whole tiles write ROW_MAJOR instead, untilized in L1, and the
        layer then emits ROW_MAJOR; that batch suits a first block strided on conv1, which subsamples
        ROW_MAJOR, and an FPN lateral, which tilizes its DRAM input itself, while a first block
        strided on conv2 tilizes each group for conv1.

        ``first_subsample`` goes to a whole first block (TTBottleneck). With ``next_conv1``, the
        strided 1x1 conv1 of the next layer's first block, each group also takes that block's
        subsample of its output while it is in L1, and the run returns ``(output, subsample)``, the
        subsample ROW_MAJOR in DRAM; taken from the output in DRAM, it would untilize and read the
        whole batch again."""
        first = layers[0]
        assert all(layer.cameras == first.cameras for layer in layers), "chained layers share a group size"
        assert all(layer.whole_first_block is None for layer in layers[1:]), "only a run's first layer reads DRAM"
        if first.whole_first_block is not None:
            x = first.whole_first_block(x, subsample=first_subsample)
        elif group_input is None and first.layer[0].stride == (1, 1):
            # Unless the first block subsamples them, the groups go straight into its linears, which
            # take TILE.
            assert x.layout == ttnn.TILE_LAYOUT, f"an unstrided per-camera run takes a TILE input, got {x.layout}"
        rows = first.cameras * first.camera_rows
        # A group that starts inside a tile row makes the slice untilize, slice and tilize again, with
        # temporaries the size of the group; those go through DRAM, and one copy brings the group
        # into L1.
        aligned = rows % ttnn.TILE_SIZE == 0

        def slice_group(group):
            y = qttnn.slice(
                x,
                [0, 0, group * rows, 0],
                [1, 1, (group + 1) * rows, first.in_channels],
                memory_config=first.layer[0].input_memory_config if aligned else ttnn.DRAM_MEMORY_CONFIG,
            )
            if aligned:
                return y
            staged = qttnn.to_memory_config(y, first.layer[0].input_memory_config)
            ttnn.deallocate(y)
            return staged

        num_groups = first.batch_size // first.cameras
        out = subsample = None
        for group in range(num_groups):
            y = (group_input or slice_group)(group)
            for layer in layers:
                for block in layer.layer:
                    y = block(y)
            group_rows, channels = y.shape[2], y.shape[3]
            tiled = layers[-1].output_layout == ttnn.TILE_LAYOUT
            assert tiled == (group_rows % ttnn.TILE_SIZE == 0), f"{group_rows} rows per group"
            if not tiled:
                # Untilized from L1 interleaved, which handles rows that end inside a tile row.
                staged = qttnn.sharded_to_interleaved(y, ttnn.L1_MEMORY_CONFIG)
                ttnn.deallocate(y)
                y = qttnn.to_layout(staged, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
                ttnn.deallocate(staged)
            if out is None:
                out = ttnn.empty(
                    (1, 1, num_groups * group_rows, channels),
                    dtype=y.dtype,
                    layout=ttnn.TILE_LAYOUT if tiled else ttnn.ROW_MAJOR_LAYOUT,
                    device=y.device(),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            qttnn.slice_write(
                y, out, [0, 0, group * group_rows, 0], [1, 1, (group + 1) * group_rows, channels], [1, 1, 1, 1]
            )
            if next_conv1 is None:
                ttnn.deallocate(y)
                continue
            # Once the group is written out, the subsample takes its place in L1.
            group_sub = TTResLayer._subsample_group(y, next_conv1, first.cameras)
            sub_rows = group_sub.shape[2]
            if subsample is None:
                subsample = ttnn.empty(
                    (1, 1, num_groups * sub_rows, channels),
                    dtype=group_sub.dtype,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=group_sub.device(),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            qttnn.slice_write(
                group_sub,
                subsample,
                [0, 0, group * sub_rows, 0],
                [1, 1, (group + 1) * sub_rows, channels],
                [1, 1, 1, 1],
            )
            ttnn.deallocate(group_sub)
        return out if next_conv1 is None else (out, subsample)

    @staticmethod
    def _subsample_group(y, conv1, cameras):
        """``cameras`` cameras of ``conv1``'s input ``y``, ``(1, 1, cameras*H*W, C)`` in L1, at its
        stride, ROW_MAJOR in L1; ``y`` is freed. Sharded tiles go through a 1x1 max pool at that
        stride, which picks the pixels in the shards; ROW_MAJOR rows, already interleaved, through
        a strided slice, which copies whole channel rows."""
        if y.is_sharded():
            return qttnn.max_pool2d(
                input_tensor=pool_rows(y),
                batch_size=cameras,
                input_h=conv1.input_height,
                input_w=conv1.input_width,
                channels=y.shape[-1],
                kernel_size=[1, 1],
                stride=list(conv1.stride),
                padding=[0, 0],
                dilation=[1, 1],
                ceil_mode=False,
                deallocate_input=True,
                output_layout=ttnn.ROW_MAJOR_LAYOUT,
            )
        nhwc = (cameras, conv1.input_height, conv1.input_width, y.shape[-1])
        sub = qttnn.slice(
            qttnn.reshape(y, nhwc),
            [0, 0, 0, 0],
            list(nhwc),
            [1, *conv1.stride, 1],
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        ttnn.deallocate(y)
        return qttnn.reshape(sub, (1, 1, cameras * conv1.output_height * conv1.output_width, nhwc[-1]))


def pool_rows(x):
    """``x``, a height-sharded L1 tensor, untilized in its shards for a max pool: given TILE
    rows, the pool's halo untilizes them itself and deadlocks on some shard sizes (small's layer2
    input, 58880 x 256 over the grid). ``x`` is freed and the rows move to the top of L1, which
    leaves the halo its room below them."""
    if x.layout != ttnn.ROW_MAJOR_LAYOUT:
        rows = qttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(x)
        x = rows
    return qttnn.reallocate(x)


def _for_cameras(args, cameras):
    """A copy of the conv args ``args`` with its batch set to ``cameras``."""
    group = type(args)(args)
    group["batch_size"] = cameras
    return group


def _tree_for_cameras(args, cameras):
    """A copy of the module args tree ``args`` with every module's batch set to ``cameras``."""
    if isinstance(args, dict):
        tree = type(args)({key: _tree_for_cameras(value, cameras) for key, value in args.items()})
        if "batch_size" in tree:
            tree["batch_size"] = cameras
        return tree
    if isinstance(args, (list, tuple)):
        return type(args)(_tree_for_cameras(value, cameras) for value in args)
    return args


class TTCameraBottleneck:
    """A bottleneck on ``cameras`` cameras at a time, every tensor in L1.

    The whole-batch block (TTBottleneck) moves each of its tensors through DRAM, several times over in
    its width slices and layout changes, which bounds it by DRAM bandwidth. A few cameras'
    activations fit in L1, so here they stay there: every tensor is height-sharded over the grid
    with the same rows per core, the 1x1 convs run as linears on those shards, conv2 as an L1
    conv2d or the DCN (TTModulatedDeformConv2dPack, built for the group), and the residual add
    writes into conv3's output. A strided block, a layer's first, shares its stride between the
    downsample and one of two convs (``stride_conv``). On the 1x1 conv1 (caffe style), the block
    subsamples its input in L1 first, and conv1 and the downsample both read that subsample. On the
    3x3 conv2 (pytorch style), conv2d strides itself and only the downsample reads the subsample.
    ``conv_pth`` holds a DRAM layer's weights (``create_resnet_parameters``): Linear
    weights for the 1x1 convs.
    """

    @staticmethod
    def stride_conv(block_args):
        """The conv of the block with the conv args ``block_args`` that carries its stride: "conv1",
        "conv2" or None for an unstrided block."""
        conv1 = block_args.conv1
        conv2 = block_args.conv2.conv_offset if "conv_offset" in block_args.conv2 else block_args.conv2
        strided = [name for name, conv in (("conv1", conv1), ("conv2", conv2)) if tuple(conv.stride) != (1, 1)]
        assert len(strided) <= 1, "the stride is on conv1 or on conv2"
        return strided[0] if strided else None

    def __init__(
        self,
        conv_args,
        conv_pth,
        device,
        cameras=1,
        fp32_acc=False,
        dcn_sharded_input=False,
        weights_dtype=ttnn.bfloat16,
    ):
        conv1_args = conv_args.conv1
        self.with_dcn = "conv_offset" in conv_pth.conv2
        conv2_geometry = conv_args.conv2.conv_offset if self.with_dcn else conv_args.conv2
        self.stride_on = self.stride_conv(conv_args)
        self.conv2_stride = tuple(conv2_geometry.stride)
        self.stride = tuple(conv1_args.stride) if self.stride_on == "conv1" else self.conv2_stride
        if "downsample" in conv_pth:
            assert tuple(conv_args.downsample[0].stride) == self.stride, "the downsample takes the block's stride"
        else:
            assert self.stride == (1, 1), f"a block without a downsample runs at stride 1, got {self.stride}"
        self.device = device
        self.cameras = cameras
        self.in_channels = conv1_args.in_channels
        self.input_height, self.input_width = conv1_args.input_height, conv1_args.input_width
        self.conv2_height, self.conv2_width = conv2_geometry.input_height, conv2_geometry.input_width
        assert tuple(conv2_geometry.dilation) == (1, 1), f"conv2 runs at dilation 1, got {conv2_geometry.dilation}"
        self.height, self.width = conv_output_size(
            self.conv2_height,
            self.conv2_width,
            conv2_geometry.kernel_size,
            conv2_geometry.stride,
            conv2_geometry.padding,
        )
        self.grid = device.compute_with_storage_grid_size()
        self.input_shard_tiles = grid_shard_tiles(device, cameras * self.input_height * self.input_width)
        self.conv2_shard_tiles = grid_shard_tiles(device, cameras * self.conv2_height * self.conv2_width)
        self.shard_tiles = grid_shard_tiles(device, cameras * self.height * self.width)
        self.fp32_acc = fp32_acc
        # HiFi2: LoFi multiplies only the top 4 mantissa bits of a bfloat16 srcA operand.
        self.compute_config = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            fp32_dest_acc_en=fp32_acc,
            packer_l1_acc=False,
            math_approx_mode=True,
        )
        relu = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)
        self.input_memory_config = self._sharded(self.in_channels, self.input_shard_tiles)
        # conv1 emits conv2's input, which has more rows than the block output when conv2 is strided.
        self.conv1 = self._linear(conv_args.conv1, conv_pth.conv1, relu, self.conv2_shard_tiles)
        self.conv3 = self._linear(conv_args.conv3, conv_pth.conv3, None, self.shard_tiles)
        self.downsample = (
            self._linear(conv_args.downsample[0], conv_pth.downsample, None, self.shard_tiles)
            if "downsample" in conv_pth
            else None
        )

        if self.with_dcn:
            dcn_args = type(conv_args.conv2)(conv_args.conv2)
            dcn_args["conv_offset"] = _for_cameras(conv2_geometry, cameras)
            # The BatchNorm is folded into the DCN weights; the ReLU runs inside the DCN op.
            self.dcn = TTModulatedDeformConv2dPack(
                dcn_args,
                conv_pth.conv2,
                device,
                input_dtype=ttnn.bfloat16,
                relu=True,
                weights_dtype=weights_dtype,
                sharded_input=dcn_sharded_input,
            )
            return

        self.conv2_channels = (conv2_geometry.in_channels, conv2_geometry.out_channels)
        self.conv2_weight, self.conv2_bias = conv_pth.conv2.weight, conv_pth.conv2.bias
        self.conv2_kernel, self.conv2_padding = tuple(conv2_geometry.kernel_size), tuple(conv2_geometry.padding)
        # The input shard is conv2d's to use as it is, and freed once the halo has read it.
        self.conv2_config = ttnn.Conv2dConfig(
            weights_dtype=weights_dtype,
            shard_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            deallocate_activation=True,
            reshard_if_not_optimal=False,
            activation=relu,
            # conv2_act_block_h divides the block's output shard, which conv2d's own split of a
            # strided conv2's output rows does not follow; conv2d picks the act block itself there.
            act_block_h_override=self.conv2_act_block_h() if self.conv2_stride == (1, 1) else 0,
            # Single-buffered: tiny's double-buffered bfloat16 layer3 weight blocks overflow Blackhole's
            # L1 beside its three-camera group.
            enable_weights_double_buffer=False,
            # No split reader: its reader and writer share address-source buffers on one core, which
            # Quasar's single-producer single-consumer dataflow buffers forbid.
            force_split_reader=False,
        )
        # conv2d prepares its weights on the host on its first call, for the input it sees; making
        # that call here keeps the forward free of host work.
        warmup = qttnn.to_memory_config(
            qttnn.zeros(
                (1, 1, cameras * self.conv2_height * self.conv2_width, self.conv2_channels[0]),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            self._sharded(self.conv2_channels[0], self.conv2_shard_tiles),
        )
        ttnn.deallocate(self._conv2(warmup))

    # Act blocks up to this many tile rows fit L1 beside the block's identity and the single-buffered
    # bfloat16 weights at base's one-camera layer1 and layer2 shapes; taller ones are unverified.
    CONV2_MAX_ACT_BLOCK_TILES = 9

    def conv2_act_block_h(self):
        """A non-DCN conv2's act_block_h: the tallest block up to CONV2_MAX_ACT_BLOCK_TILES that
        splits the shard evenly, which reads the shard in the fewest blocks."""
        return largest_divisor(self.shard_tiles, self.CONV2_MAX_ACT_BLOCK_TILES) * ttnn.TILE_SIZE

    def _sharded(self, channels, shard_tiles=None):
        """The block's layout: the group's rows height-sharded over the grid, ``shard_tiles`` tile
        rows per core, the block's own by default."""
        return grid_height_sharded(self.device, self.shard_tiles if shard_tiles is None else shard_tiles, channels)

    # Weight tiles a linear multicasts per inner block: every core holds that block, in0_block_w by
    # the whole output width, which for layer3's 1024-channel conv3 and downsample next to the
    # group's activations would outgrow L1.
    LINEAR_WEIGHT_BLOCK_TILES = 64
    # Inner blocks wider than this measured no faster.
    LINEAR_MAX_IN0_BLOCK_W = 16
    # Bytes per core for the partial sums of an output block, kept while the inner dimension takes
    # more than one block; layer3's conv3 runs beside the DCN's tensors.
    LINEAR_PARTIALS_BYTES = 256 * 1024

    def _linear(self, conv, params, activation, shard_tiles):
        """A 1x1 conv as a linear on the group's rows, ``shard_tiles`` tile rows per core: each core
        multiplies its rows in as few output blocks as its partial sums allow, so each weight block it
        receives serves those rows; one tile row at a time, it would take the weights again per row.
        The inner dimension goes in the widest blocks, up to LINEAR_MAX_IN0_BLOCK_W, whose weights fit
        LINEAR_WEIGHT_BLOCK_TILES, with the weights multicast."""
        in_t, out_t = conv.in_channels // ttnn.TILE_SIZE, conv.out_channels // ttnn.TILE_SIZE
        max_subblock = dst_tiles(self.fp32_acc)
        in0_block_w = max(
            w
            for w in range(1, min(in_t, self.LINEAR_MAX_IN0_BLOCK_W) + 1)
            if in_t % w == 0 and w * out_t <= self.LINEAR_WEIGHT_BLOCK_TILES
        )
        partial_tile_bytes = ttnn.TILE_SIZE * ttnn.TILE_SIZE * (4 if self.fp32_acc else 2)
        out_block_h = max(
            h
            for h in range(1, shard_tiles + 1)
            if shard_tiles % h == 0
            and (in0_block_w == in_t or h * out_t * partial_tile_bytes <= self.LINEAR_PARTIALS_BYTES)
        )
        # The widest subblock that tiles the output block, then as tall as the rest of the limit allows.
        subblock_w = largest_divisor(out_t, max_subblock)
        subblock_h = largest_divisor(out_block_h, max_subblock // subblock_w)
        program_config = quasar_ops.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=(self.grid.x, self.grid.y),
            in0_block_w=in0_block_w,
            out_subblock_h=subblock_h,
            out_subblock_w=subblock_w,
            out_block_h=out_block_h,
            out_block_w=out_t,
            per_core_M=shard_tiles,
            per_core_N=out_t,
            fuse_batch=True,
            fused_activation=activation,
            mcast_in0=False,
        )
        weight = qttnn.to_device(params.weight, self.device)
        bias = None if params.bias is None else qttnn.to_device(params.bias, self.device)
        memory_config = self._sharded(conv.out_channels, shard_tiles)
        return lambda x: qttnn.linear(
            x,
            weight,
            bias=bias,
            program_config=program_config,
            compute_kernel_config=self.compute_config,
            memory_config=memory_config,
        )

    def _conv2(self, x):
        if self.with_dcn:
            if self.dcn.input_memory_config is None:
                # Without a sharded input the DCN's offset conv reads conv1's output from DRAM.
                staged = qttnn.sharded_to_interleaved(x, ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(x)
            else:
                # conv1's linear keeps its shards on the cores that hold rows, which can be fewer than
                # the grid the DCN takes. The DCN's circular buffers fill L1 from the bottom up to the
                # lowest tensor in it, so its ROW_MAJOR input moves to the top of L1 once the TILE
                # copies, x among them, are freed.
                tiled = qttnn.to_memory_config(x, self.dcn.input_memory_config)
                staged = qttnn.to_layout(tiled, ttnn.ROW_MAJOR_LAYOUT)
                ttnn.deallocate(tiled)
                ttnn.deallocate(x)
                staged = qttnn.reallocate(staged)
            # The group's output fits L1 next to the DCN's buffers, and the DCN writes it faster there.
            y, _, _ = self.dcn(staged, ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(staged)
            return y
        y, [self.conv2_weight, self.conv2_bias] = qttnn.conv2d(
            input_tensor=x,
            weight_tensor=self.conv2_weight,
            bias_tensor=self.conv2_bias,
            device=self.device,
            in_channels=self.conv2_channels[0],
            out_channels=self.conv2_channels[1],
            input_height=self.conv2_height,
            input_width=self.conv2_width,
            batch_size=self.cameras,
            kernel_size=self.conv2_kernel,
            stride=self.conv2_stride,
            padding=self.conv2_padding,
            conv_config=self.conv2_config,
            compute_config=self.compute_config,
            memory_config=self._sharded(self.conv2_channels[1]),
            return_weights_and_bias=True,
        )
        return y

    def _subsample(self, x):
        """The block input at the block's stride, in the block's layout: a 1x1 max pool at that
        stride, which picks the pixels in the shards, where a strided slice needs the rows
        interleaved. The pool reads ROW_MAJOR (pool_rows)."""
        sub = qttnn.max_pool2d(
            input_tensor=pool_rows(x),
            batch_size=self.cameras,
            input_h=self.input_height,
            input_w=self.input_width,
            channels=self.in_channels,
            kernel_size=[1, 1],
            stride=list(self.stride),
            padding=[0, 0],
            dilation=[1, 1],
            ceil_mode=False,
            deallocate_input=True,
            output_layout=ttnn.TILE_LAYOUT,
        )
        layout = self._sharded(self.in_channels)
        if sub.memory_config() != layout:
            moved = qttnn.to_memory_config(sub, layout)
            ttnn.deallocate(sub)
            sub = moved
        # At the top of L1, as a block's output is: the downsample's and conv1's circular buffers fill
        # L1 from the bottom up to it.
        return qttnn.reallocate(sub)

    def __call__(self, x):
        if self.stride_on == "conv2":
            # conv1 runs before the downsample, as it reads the whole input and the subsample frees
            # it. conv1 takes TILE; a group that starts inside a tile row arrives ROW_MAJOR
            # (TTResLayer.run_per_camera), which the subsample takes as it is.
            tiled = x if x.layout == ttnn.TILE_LAYOUT else qttnn.to_layout(x, ttnn.TILE_LAYOUT)
            y = self.conv1(tiled)
            if tiled is not x:
                ttnn.deallocate(tiled)
            sub = self._subsample(x)
            identity = self.downsample(sub)
            ttnn.deallocate(sub)
        else:
            if self.stride_on == "conv1":
                x = self._subsample(x)
            # The downsample first, while L1 holds only the block input: its output and conv3's are the
            # block's two wide tensors, and freeing a narrow one between them would split the room
            # the second needs.
            identity = x if self.downsample is None else self.downsample(x)
            y = self.conv1(x)
            if self.downsample is not None:
                ttnn.deallocate(x)
        y = self._conv2(y)
        out = self.conv3(y)
        ttnn.deallocate(y)
        qttnn.add(out, identity, activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)], output_tensor=out)
        ttnn.deallocate(identity)
        # The output, the next block's input, sits wherever L1 had room among this block's
        # tensors; moved to the top of the now free L1, it leaves the next block's circular
        # buffers, which fill L1 from the bottom, room below it.
        return qttnn.reallocate(out)


class TTBottleneck:
    """One bottleneck block.

    Every conv's shape and stride come from ``conv_args``, recorded from one forward of
    the reference model. The block's conv2 is DCNv2 when ``conv_pth.conv2`` has an offset
    conv, and the block has a downsample shortcut when ``conv_pth`` has one.

    ``input_dtype`` and ``input_layout`` describe the block input; the dtype and layout
    each conv sees follow from them. ``dram_activation`` keeps the activations of conv1,
    a non-DCN conv2, conv3 and the downsample in DRAM, slicing the spatial convs into
    ``dram_conv_slices`` width slices; a DCN conv2 is unaffected. ``dram_input`` only
    covers the convs that read the block input, for a block fed by a DRAM layer whose own
    activations fit in L1. ``block_sharded`` block-shards a non-DCN conv2, and a downsample that
    runs as conv2d.
    ``fp32_acc`` turns on fp32 destination accumulation (``fp32_dest_acc_en``) for conv1, a
    non-DCN conv2, conv3 and the downsample; a DCN conv2 always has it
    (TTModulatedDeformConv2dPack). ``conv2_act_block_h`` is a non-DCN conv2's act_block_h
    override and ``weights_dtype`` every conv's weight dtype but the DCN's own.
    """

    @staticmethod
    def dram_convs(dram_activation=False, dram_input=False):
        """The convs whose activations are in DRAM, so that a 1x1 one among them runs as a matmul
        and takes ``model_preprocessing``'s Linear weight. A DCN conv2 ignores it."""
        convs = {"conv1", "conv2", "conv3", "downsample"} if dram_activation else set()
        return convs | {"conv1", "downsample"} if dram_input else convs

    def __init__(
        self,
        conv_args,
        conv_pth,
        device,
        dram_activation=False,
        dram_input=False,
        dram_conv_slices=None,
        block_sharded=False,
        fp32_acc=False,
        dcn_sharded_input=False,
        conv2_act_block_h=None,
        weights_dtype=ttnn.bfloat16,
        input_dtype=ttnn.bfloat16,
        input_layout=ttnn.TILE_LAYOUT,
    ):
        self.with_dcn = "conv_offset" in conv_pth.conv2
        dram_convs = self.dram_convs(dram_activation, dram_input)
        self.is_downsample = "downsample" in conv_pth
        # A layer's first block opens with a strided 1x1 conv1 and downsample on the block input.
        # In DRAM both run as linears over the input subsampled at their shared stride, so the
        # block takes that subsample once, and tilizes it once, for the two.
        self.shared_subsample = (
            self.is_downsample
            and {"conv1", "downsample"} <= dram_convs
            and is_pointwise(conv_args.conv1)
            and is_pointwise(conv_args.downsample[0])
            and tuple(conv_args.conv1.stride) == tuple(conv_args.downsample[0].stride) != (1, 1)
        )

        # A sliced DRAM conv2 reads and writes ROW_MAJOR, where conv2d's reshapes to NHWC and back
        # are free; in TILE both copy the tensor, as the widths are not tile multiples. conv3, a
        # 1x1 linear, tilizes its input itself.
        self.row_major_conv2 = not self.with_dcn and "conv2" in dram_convs

        # conv2d and ttnn.linear keep their input's dtype, and the DCN branch emits bfloat16.
        conv2_dtype = input_dtype
        conv3_dtype = ttnn.bfloat16 if self.with_dcn else input_dtype
        self.output_dtype = conv3_dtype

        self.conv1 = TTConv2D(
            conv_args.conv1,
            conv_pth.conv1,
            device=device,
            weights_dtype=weights_dtype,
            fp32_dest_acc_en=fp32_acc,
            activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU),
            dram_activation="conv1" in dram_convs,
            dram_conv_slices=dram_conv_slices,
            input_dtype=input_dtype,
            input_layout=input_layout,
        )

        if not self.with_dcn:
            self.conv2 = TTConv2D(
                conv_args.conv2,
                conv_pth.conv2,
                device=device,
                weights_dtype=weights_dtype,
                fp32_dest_acc_en=fp32_acc,
                activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU),
                is_blk=block_sharded,
                act_block_h=conv2_act_block_h,
                dealloc_act=True,
                dram_activation="conv2" in dram_convs,
                dram_conv_slices=dram_conv_slices,
                input_dtype=conv2_dtype,
                input_layout=ttnn.ROW_MAJOR_LAYOUT if self.row_major_conv2 else ttnn.TILE_LAYOUT,
                output_layout=ttnn.ROW_MAJOR_LAYOUT if self.row_major_conv2 else ttnn.TILE_LAYOUT,
            )
        else:
            # The BatchNorm is folded into the DCN weights (create_resnet_parameters); the ReLU
            # runs inside the DCN's last matmul or bias add.
            self.conv2 = TTModulatedDeformConv2dPack(
                conv_args.conv2,
                conv_pth.conv2,
                device,
                input_dtype=conv2_dtype,
                relu=True,
                weights_dtype=weights_dtype,
                sharded_input=dcn_sharded_input,
            )

        self.conv3 = TTConv2D(
            conv_args.conv3,
            conv_pth.conv3,
            device=device,
            weights_dtype=weights_dtype,
            fp32_dest_acc_en=fp32_acc,
            activation=None,
            dealloc_act=True,
            dram_activation="conv3" in dram_convs,
            dram_conv_slices=dram_conv_slices,
            input_dtype=conv3_dtype,
            l1_output=True,
        )

        if self.is_downsample:
            self.downsample = TTConv2D(
                conv_args.downsample[0],
                conv_pth.downsample,
                device=device,
                weights_dtype=weights_dtype,
                fp32_dest_acc_en=fp32_acc,
                activation=None,
                is_blk=block_sharded,
                dram_activation="downsample" in dram_convs,
                dram_conv_slices=dram_conv_slices,
                input_dtype=input_dtype,
                input_layout=input_layout,
            )

    def __call__(self, x_identity, subsample=None):
        """``subsample``, for a block with ``shared_subsample``: the block input already subsampled at
        conv1's stride, ROW_MAJOR in DRAM, which spares taking it from the whole input here."""
        if self.shared_subsample:
            if subsample is None:
                subsample = self.conv1.subsample(x_identity)
            x_identity = qttnn.to_layout(subsample, ttnn.TILE_LAYOUT)
            if subsample.layout != ttnn.TILE_LAYOUT:
                ttnn.deallocate(subsample)
        x, _, _ = self.conv1(x_identity, subsampled=self.shared_subsample)

        x = qttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)
        if self.row_major_conv2:
            # conv1, a 1x1 conv in DRAM along with conv2, runs as ttnn.linear, which emits TILE.
            x = qttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        x, _, _ = self.conv2(x)
        if reduced_grid(self.conv1.device):
            # A reduced grid's L1 holds the downsample's buffers only without conv2's output.
            x = qttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)
        # Before conv3, whose output may stay in L1 for the add and would crowd the downsample's.
        if self.is_downsample:
            x_identity, _, _ = self.downsample(x_identity, subsampled=self.shared_subsample)
        x_identity = qttnn.to_memory_config(x_identity, ttnn.DRAM_MEMORY_CONFIG)
        x, _, _ = self.conv3(x)
        if not self.conv3.output_in_l1:
            x = qttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)
        out = qttnn.add(
            x,
            x_identity,
            dtype=self.output_dtype,
            activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)],
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(x)
        ttnn.deallocate(x_identity)
        return out


class TTResNet:
    """Bottleneck ResNet built from ``create_resnet_parameters``' ``params``.

    ``params.conv_args`` holds what one forward of the reference model records: the conv shapes and
    strides, the max pool, each layer's block count and which blocks are DCNv2. ``params.tt_kwargs``
    holds the memory and precision arguments below, the ones the weights were prepared for.

    ``out_indices`` and every ``*_stages`` argument index the four ResNet layers (0 is layer1).
    ``dram_activation_stages`` lists the layers
    whose activations are kept in DRAM, for layers whose convs do not fit in L1: their
    spatial convs run in ``dram_conv_slices`` width slices and their 1x1 convs as a DRAM matmul.
    A layer that follows one of them and is not listed itself reads its input from DRAM the same
    way. ``camera_groups`` maps a layer to the cameras it runs at a time in L1 (TTResLayer).
    ``block_sharded_stages`` lists the layers whose non-DCN conv2s, and conv2d downsamples, are
    block sharded, ``fp32_acc_stages`` the layers whose convs accumulate in an
    fp32 destination register (see TTBottleneck), and ``dcn_sharded_input_stages`` the layers
    whose DCNs take a height-sharded L1 input (TTModulatedDeformConv2dPack). The stem runs in L1 one
    camera at a time, each camera straight into layer1, so layer1 runs one camera at a time
    (``camera_groups[0] == 1``); each camera's image is its own DRAM tensor
    (``camera_memory_config``).
    ``stem_act_block_h`` and ``conv2_act_block_h`` are the stem conv's and the whole-batch non-DCN
    conv2s' act_block_h overrides, None for conv2d's own (a per-camera conv2 sizes its own,
    TTCameraBottleneck.conv2_act_block_h), and ``weights_dtype`` the convs' weight dtype.
    ``model_config.tt_resnet_kwargs`` gives the configured variant's values, and
    ``model_config.RESNET_KWARGS["out_indices"]`` its ``out_indices``.
    """

    num_layers = 4

    def __init__(self, params, device, out_indices=(0, 1, 2, 3)):
        conv_args, conv_pth = params.conv_args, params["res_model"]
        stage_config = dict(params.tt_kwargs)
        stem_act_block_h = stage_config.pop("stem_act_block_h")
        # With per_camera every conv is built for one camera and __call__ runs the whole network one
        # camera at a time, the stem through DRAM: a reduced grid's L1 holds neither a camera's
        # convert_to_hwc output nor a slice of the whole batch's activations (tt_resnet_kwargs).
        self.per_camera = stage_config.pop("per_camera", False)
        self.num_cameras = conv_args.conv1.batch_size
        if self.per_camera:
            conv_args = _tree_for_cameras(conv_args, 1)
        weights_dtype = stage_config["weights_dtype"]
        self.out_indices = out_indices
        self.maxpool_args = conv_args.maxpool

        # The max pool emits TILE: layer1's first block feeds its input to two linears, conv1 and
        # the downsample, which would each tilize a ROW_MAJOR one. Each layer then takes the layout
        # the one before emits (TTResLayer.output_layout).
        layer_input_dtype = ttnn.bfloat16
        layer_input_layout = ttnn.TILE_LAYOUT
        self.output_dtypes = []
        self.res_layers = []
        for i in range(self.num_layers):
            res_layer = TTResLayer(
                conv_args=conv_args[f"layer{i+1}"],
                conv_pth=conv_pth[f"layer{i+1}"],
                device=device,
                **self.layer_kwargs(i, **stage_config),
                input_dtype=layer_input_dtype,
                input_layout=layer_input_layout,
            )
            self.res_layers.append(res_layer)
            layer_input_dtype = res_layer.output_dtype
            layer_input_layout = res_layer.output_layout
            if i in out_indices:
                self.output_dtypes.append(layer_input_dtype)

        if self.per_camera:
            self.conv1 = self.dram_stem_conv(conv_args.conv1, conv_pth.conv1, device, weights_dtype, stem_act_block_h)
            return
        first = self.res_layers[0]
        assert first.cameras == 1 and first.whole_first_block is None, "the stem runs with layer1, one camera at a time"
        self.conv1 = self.stem_conv(conv_args.conv1, conv_pth.conv1, device, weights_dtype, stem_act_block_h)
        self.stem_input_memory_config = self.conv1.input_memory_config

    @classmethod
    def stem_conv(cls, conv, conv_pth, device, weights_dtype, act_block_h):
        """The stem conv ``conv`` with its weights ``conv_pth`` on one camera, ReLU fused: it reads
        convert_to_hwc's output as ``stem_hwc_memory_config`` lays it out, its channels padded."""
        stem_conv = _for_cameras(conv, 1)
        stem_conv["in_channels"] = cls.stem_hwc_channels(device, stem_conv.in_channels)
        return TTConv2D(
            stem_conv,
            conv_pth,
            device=device,
            weights_dtype=weights_dtype,
            activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU),
            act_block_h=act_block_h,
            dealloc_act=True,
            input_dtype=ttnn.bfloat16,
            input_layout=ttnn.ROW_MAJOR_LAYOUT,
            input_memory_config=cls.stem_hwc_memory_config(conv, device),
            # conv2d would reshard convert_to_hwc's shards to its own split of the output; on
            # these, it skips the copy.
            reshard_input=False,
        )

    @classmethod
    def dram_stem_conv(cls, conv, conv_pth, device, weights_dtype, act_block_h):
        """The per_camera stem conv: ``stem_conv``'s, ReLU fused, on one camera's padded HWC pixels
        in DRAM, TILE, in the height slices conv2d chooses."""
        stem_conv = _for_cameras(conv, 1)
        stem_conv["in_channels"] = cls.stem_hwc_channels(device, stem_conv.in_channels)
        return TTConv2D(
            stem_conv,
            conv_pth,
            device=device,
            weights_dtype=weights_dtype,
            activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU),
            act_block_h=act_block_h,
            dealloc_act=True,
            dram_activation=True,
            dram_conv_slices=0,
            input_dtype=ttnn.bfloat16,
            input_layout=ttnn.TILE_LAYOUT,
        )

    @staticmethod
    def layer_kwargs(
        i,
        dram_activation_stages=(),
        dram_conv_slices=None,
        block_sharded_stages=(),
        fp32_acc_stages=(),
        dcn_sharded_input_stages=(),
        conv2_act_block_h=None,
        weights_dtype=ttnn.bfloat16,
        camera_groups=None,
    ):
        """The per-layer arguments of layer ``i`` (0 is layer1); a layer after a DRAM layer reads
        its input from DRAM."""
        camera_groups = camera_groups or {}
        assert set(camera_groups) <= set(dram_activation_stages), "a per-camera layer takes a DRAM layer's weights"
        return dict(
            cameras=camera_groups.get(i),
            dram_activation=i in dram_activation_stages,
            dram_input=i not in dram_activation_stages and i - 1 in dram_activation_stages,
            dram_conv_slices=dram_conv_slices,
            block_sharded=i in block_sharded_stages,
            fp32_acc=i in fp32_acc_stages,
            dcn_sharded_input=i in dcn_sharded_input_stages,
            conv2_act_block_h=conv2_act_block_h,
            weights_dtype=weights_dtype,
        )

    @staticmethod
    def block_dram_convs(i, j, dram_activation_stages):
        """``TTBottleneck.dram_convs`` of block ``j`` of layer ``i`` for TTResNet's
        ``dram_activation_stages``; only a layer's first block reads the layer input."""
        layer = TTResNet.layer_kwargs(i, dram_activation_stages)
        return TTBottleneck.dram_convs(layer["dram_activation"], layer["dram_input"] and j == 0)

    @staticmethod
    def stem_hwc_channels(device, channels):
        """The images' ``channels`` as convert_to_hwc pads each bfloat16 pixel's: to the L1
        alignment. The stem conv's weights are zero-padded to as many (``create_resnet_parameters``)."""
        per_row = ttnn.get_l1_alignment(device) // 2
        return math.ceil(channels / per_row) * per_row

    @staticmethod
    def camera_memory_config(device, channels, height, width):
        """One camera's ``(1, 1, channels, height * width)`` image as TTResNet reads it: width
        sharded over the most DRAM banks that split it evenly, as convert_to_hwc takes it and as
        the host writes a sharded tensor correctly."""
        pixels = height * width
        # The allocator caps any sharded buffer, DRAM too, at one shard per compute core.
        grid = device.compute_with_storage_grid_size()
        banks = largest_divisor(pixels, min(device.dram_grid_size().x, grid.x * grid.y))
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(
                ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))}),
                [channels, pixels // banks],
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )

    @classmethod
    def stem_hwc_memory_config(cls, conv, device):
        """convert_to_hwc's output for one camera of the stem conv ``conv``'s input: height sharded
        in L1 over the most cores that split it evenly in whole tiles, as convert_to_hwc takes it."""
        rows = conv.input_height * conv.input_width
        grid = device.compute_with_storage_grid_size()
        assert rows % ttnn.TILE_SIZE == 0, f"convert_to_hwc shards {rows} pixels in whole tiles"
        cores = largest_divisor(rows // ttnn.TILE_SIZE, grid.x * grid.y)
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                ttnn.num_cores_to_corerangeset(cores, grid, True),
                (rows // cores, cls.stem_hwc_channels(device, conv.in_channels)),
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )

    def __call__(self, images):
        """``images`` one tensor per camera, each ``(1, 1, 3, H * W)`` bfloat16 ROW_MAJOR in DRAM as
        ``camera_memory_config`` lays it out; they stay the caller's."""
        assert len(images) == self.num_cameras, f"one image per camera, got {len(images)}"
        if self.per_camera:
            return self._per_camera_forward(images)
        signpost(header="TTNN ResNet Forward Start")
        return self._run_layers(None, group_input=lambda camera: self._stem_camera(images[camera]))

    def _per_camera_forward(self, images):
        """The per_camera forward: each camera's ``image`` through the whole network, its levels
        then concatenated in DRAM camera after camera."""
        levels = []
        for image in images:
            signpost(header="TTNN ResNet Forward Start")
            levels.append(self._run_layers(self._dram_stem(image), group_input=None))
        if len(levels) == 1:
            # ttnn.concat returns a lone input itself, which the deallocation below would free.
            return tuple(levels[0])
        outs = []
        for level in zip(*levels):
            outs.append(qttnn.concat(list(level), dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG))
            for camera_level in level:
                ttnn.deallocate(camera_level)
        return tuple(outs)

    def _dram_stem(self, image):
        """One camera's ``image`` through the per_camera stem, in DRAM, into layer1's flattened rows."""
        signpost(header="ResNet Stem Start")
        # conv2d's DRAM slicing fetches a ROW_MAJOR input one pixel at a time, a TILE one in tiles.
        # The (channels, pixels) image is tilized and transposed to HWC, then its channels are
        # zero-padded as convert_to_hwc pads them, which the stem conv's weights expect; padded
        # before the transpose, a row of pixels would not fit a reduced grid's L1.
        channels = image.shape[2]
        interleaved = qttnn.to_memory_config(image, ttnn.DRAM_MEMORY_CONFIG)
        x = qttnn.to_layout(interleaved, ttnn.TILE_LAYOUT)
        ttnn.deallocate(interleaved)
        transposed = qttnn.transpose(x, 2, 3)
        ttnn.deallocate(x)
        hwc = qttnn.pad(
            transposed,
            [(0, 0), (0, 0), (0, 0), (0, self.stem_hwc_channels(transposed.device(), channels) - channels)],
            0.0,
        )
        ttnn.deallocate(transposed)
        y, height, width = self.conv1(hwc)
        ttnn.deallocate(hwc)
        pool = self.maxpool_args
        x = qttnn.max_pool2d(
            input_tensor=y,
            batch_size=1,
            input_h=height,
            input_w=width,
            channels=y.shape[-1],
            kernel_size=[pool.kernel_size, pool.kernel_size],
            stride=[pool.stride, pool.stride],
            padding=[pool.padding, pool.padding],
            dilation=[pool.dilation, pool.dilation],
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ceil_mode=False,
            dram_slice_config=ttnn.Op2DSliceConfig(slice_type=ttnn.Op2DDRAMSliceHeight, num_slices=0),
            output_layout=ttnn.TILE_LAYOUT,
            config_tensor_in_dram=True,
        )
        ttnn.deallocate(y)
        # The pool returns NHWC through DRAM slicing; layer1 reads flattened rows.
        x = qttnn.reshape(x, (1, 1, x.shape[0] * x.shape[1] * x.shape[2], x.shape[-1]))
        signpost(header="ResNet Stem End")
        return x

    def _stem_camera(self, image):
        """One camera's ``image`` through the stem in L1, into layer1's first block's layout."""
        hwc = qttnn.convert_to_hwc(image, memory_config=self.stem_input_memory_config, dtype=ttnn.bfloat16)
        y, height, width = self.conv1(hwc)
        # The conv's output sits wherever L1 had room among its buffers; at the top of the freed L1
        # it leaves the pool's halo room below it.
        y = qttnn.reallocate(y)
        pool = self.maxpool_args
        # The input is freed once the halo has read it, which leaves the pool room for its output.
        pooled = qttnn.max_pool2d(
            input_tensor=pool_rows(y),
            batch_size=1,
            input_h=height,
            input_w=width,
            channels=y.shape[-1],
            kernel_size=[pool.kernel_size, pool.kernel_size],
            stride=[pool.stride, pool.stride],
            padding=[pool.padding, pool.padding],
            dilation=[pool.dilation, pool.dilation],
            ceil_mode=False,
            deallocate_input=True,
            output_layout=ttnn.TILE_LAYOUT,
        )
        layout = self.res_layers[0].layer[0].input_memory_config
        if pooled.memory_config() == layout:
            return pooled
        out = qttnn.to_memory_config(pooled, layout)
        ttnn.deallocate(pooled)
        return out

    def _shared_subsample_conv1(self, i):
        """The strided conv1 of layer ``i``'s first block when that block takes a shared subsample of
        its input (TTBottleneck.shared_subsample), else None."""
        if i >= self.num_layers:
            return None
        layer = self.res_layers[i]
        block = layer.whole_first_block if layer.cameras is not None else layer.layer[0]
        return block.conv1 if isinstance(block, TTBottleneck) and block.shared_subsample else None

    def _run_layers(self, x, group_input):
        """The layers, ``group_input`` feeding the first, per-camera, run (TTResLayer.run_per_camera)
        in place of a DRAM input ``x``."""
        outs = []
        subsample = None
        i = 0
        while i < self.num_layers:
            # Consecutive per-camera layers with one group size run together, so the activations
            # between them stay in L1, up to the first whose output is a level.
            cameras = self.res_layers[i].cameras
            j = i
            while (
                cameras is not None
                and j not in self.out_indices
                and j + 1 < self.num_layers
                and self.res_layers[j + 1].cameras == cameras
                and self.res_layers[j + 1].whole_first_block is None
            ):
                j += 1
            # A run of chained layers is one region, named by its span; the stem runs per camera
            # inside the first.
            span = f"Layer{i + 1}" if i == j else f"Layer{i + 1}-{j + 1}"
            region = f"ResNet {'Stem-' if i == 0 else ''}{span}"
            signpost(header=f"{region} Start")
            next_conv1 = self._shared_subsample_conv1(j + 1) if cameras is not None else None
            if cameras is not None:
                x = TTResLayer.run_per_camera(
                    self.res_layers[i : j + 1],
                    x,
                    group_input if i == 0 else None,
                    first_subsample=subsample,
                    next_conv1=next_conv1,
                )
            else:
                x = self.res_layers[i](x, subsample=subsample)
            subsample = None
            if next_conv1 is not None:
                x, subsample = x
            signpost(header=f"{region} End")
            if j in self.out_indices:
                outs.append(x)
            i = j + 1
        signpost(header="TTNN ResNet Forward End")
        return tuple(outs)
