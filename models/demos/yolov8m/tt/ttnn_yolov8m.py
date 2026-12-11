# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

import json
import math

import ttnn
from models.common.utility_functions import is_wormhole_b0
from models.demos.yolov8m.tt.tt_yolov8m_utils import ttnn_decode_bboxes
from models.experimental.yolo_common.yolo_utils import determine_num_cores, get_core_grid_from_num_cores

SHARDED_CONCAT_L1_FALLBACK_THRESHOLD_BYTES = 0  # Force DRAM path for 640x640 (only 12 cores, not 64)

# Resolution-dependent memory config: L1 for 640x640, DRAM for larger resolutions.
# Set by TtDetectionModel.__init__ before the forward pass.
_DETECT_MEM_CONFIG = ttnn.DRAM_MEMORY_CONFIG  # default; overridden at model init

# Device-dependent sharded-concat grid: 8x8=64 cores (WH) or 12x10=120 cores (BH).
# Set by TtDetectionModel.__init__ before the forward pass.
_SPPF_CORE_GRID = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))})
_SPPF_NUM_CORES = 64

with open("models/demos/yolov8m/tt/configs.json", "r") as file:
    configs = json.load(file)

conv_config = configs["conv_config"]
sppf_configs = configs["sppf_configs"]
c2f_configs = configs["c2f_configs"]
detect_config = configs["detect_config"]

# YOLOv8m (depth_multiple=0.67, width_multiple=0.75, max_channels=768):
# C2f repeats are round(3*0.67)=2 and round(6*0.67)=4 (vs 3/6 for YOLOv8l).
C2F_DEPTH = {
    "model.2": 2,
    "model.4": 4,
    "model.6": 4,
    "model.8": 2,
    "model.12": 2,
    "model.15": 2,
    "model.18": 2,
    "model.21": 2,
}
# Detect-head input channels (P3, P4, P5).
DETECT_CH = (192, 384, 576)


def to_row_major_if_needed(tensor):
    if tensor.get_layout() != ttnn.ROW_MAJOR_LAYOUT:
        return ttnn.to_layout(tensor, ttnn.ROW_MAJOR_LAYOUT)
    return tensor


def sharded_concat_sppf(input_tensors, num_cores=None, dim=3):  # expected input tensors to be in fp16, RM, same (h*w)
    if num_cores is None:
        num_cores = _SPPF_NUM_CORES
    if _DETECT_MEM_CONFIG == ttnn.L1_MEMORY_CONFIG:
        # L1 sharded path (fast, used for 640x640)
        shard_height = (input_tensors[0].shape[2] + num_cores - 1) // num_cores
        input_sharded_memory_configs = []
        for i in range(len(input_tensors)):
            input_sharded_memory_config = ttnn.create_sharded_memory_config(
                (shard_height, input_tensors[i].shape[-1]),
                core_grid=_SPPF_CORE_GRID,
                strategy=ttnn.ShardStrategy.HEIGHT,
                use_height_and_width_as_shard_shape=True,
            )
            input_sharded_memory_configs.append(input_sharded_memory_config)
        sharded_inputs = [
            ttnn.to_memory_config(tensor, config) for tensor, config in zip(input_tensors, input_sharded_memory_configs)
        ]
        total_width = sum(tensor.shape[-1] for tensor in input_tensors)
        out_sharded_memory_config = ttnn.create_sharded_memory_config(
            (shard_height, total_width),
            core_grid=_SPPF_CORE_GRID,
            strategy=ttnn.ShardStrategy.HEIGHT,
            use_height_and_width_as_shard_shape=True,
        )
        output = ttnn.concat(sharded_inputs, dim, memory_config=out_sharded_memory_config)
        output = ttnn.sharded_to_interleaved(output, memory_config=ttnn.L1_MEMORY_CONFIG)
        return output

    # DRAM interleaved path (for larger resolutions)
    dram_tensors = []
    for tensor in input_tensors:
        if tensor.is_sharded():
            dram_tensors.append(ttnn.sharded_to_interleaved(tensor, ttnn.DRAM_MEMORY_CONFIG))
        else:
            dram_tensors.append(ttnn.to_memory_config(tensor, ttnn.DRAM_MEMORY_CONFIG))
    output = ttnn.concat(dram_tensors, dim, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    output = ttnn.sharded_to_interleaved(output, memory_config=ttnn.L1_MEMORY_CONFIG)
    return output


def sharded_concat(input_tensors, num_cores=None, dim=3, skip_s2i=False):
    if num_cores is None:
        num_cores = _SPPF_NUM_CORES

    def concat_via_dram_interleaved():
        dram_tensors = []
        for tensor in input_tensors:
            if tensor.is_sharded():
                dram_tensors.append(ttnn.sharded_to_interleaved(tensor, ttnn.DRAM_MEMORY_CONFIG))
            else:
                dram_tensors.append(ttnn.to_memory_config(tensor, ttnn.DRAM_MEMORY_CONFIG))
        return ttnn.concat(dram_tensors, dim, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    # Calculate output tensor size to determine memory strategy
    total_width = sum(tensor.shape[-1] for tensor in input_tensors)
    height = input_tensors[0].shape[2]
    shard_height = (height + num_cores - 1) // num_cores

    # Estimate memory needed per shard (2 bytes for bfloat16).
    # This must be per-core shard size, not full tensor height.
    memory_per_shard = shard_height * total_width * 2

    # Use DRAM if tensor is too large for L1
    if memory_per_shard > SHARDED_CONCAT_L1_FALLBACK_THRESHOLD_BYTES:
        output = concat_via_dram_interleaved()
        if not skip_s2i:
            output = ttnn.sharded_to_interleaved(output, ttnn.L1_MEMORY_CONFIG)
        return output

    # Original sharded logic for smaller tensors
    target_grid = _SPPF_CORE_GRID
    sharded_inputs = []
    for i in range(len(input_tensors)):
        cfg = ttnn.create_sharded_memory_config(
            (shard_height, input_tensors[i].shape[-1]),
            core_grid=target_grid,
            strategy=ttnn.ShardStrategy.HEIGHT,
            use_height_and_width_as_shard_shape=True,
        )
        sharded_inputs.append(ttnn.to_memory_config(input_tensors[i], cfg))

    out_sharded_memory_config = ttnn.create_sharded_memory_config(
        (shard_height, total_width),
        core_grid=target_grid,
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )

    output = ttnn.concat(sharded_inputs, dim, memory_config=out_sharded_memory_config)

    if not skip_s2i:
        output = ttnn.sharded_to_interleaved(output, memory_config=ttnn.L1_MEMORY_CONFIG)

    return output


class TtConv:
    def __init__(
        self,
        device,
        parameters,
        path,
        input_params,
        groups=1,
        dilation=1,
        act_block_h=False,
        block_shard=None,
        bfloat8=True,
        change_shard=False,
        deallocate_activation=False,
        output_layout=ttnn.TILE_LAYOUT,
        is_fused=True,
        is_detect_cv2=False,
        width_shard=False,
        act_blocks=32,
        enable_act_double_buffer=True,
        reshard_if_not_optimal=False,
        batch_size=1,
        slice_config=None,
        block_core_grid=None,
    ):
        self.device = device
        self.parameters = parameters
        self.path = path
        self.input_params = input_params
        self.block_core_grid = block_core_grid
        self.groups = groups
        self.dilation = dilation
        self.act_block_h = act_block_h
        self.block_shard = block_shard
        self.bfloat8 = bfloat8
        self.change_shard = change_shard
        self.deallocate_activation = deallocate_activation
        self.output_layout = output_layout
        self.is_fused = is_fused
        self.is_detect_cv2 = is_detect_cv2
        self.width_shard = width_shard
        self.act_blocks = act_blocks
        self.enable_act_double_buffer = enable_act_double_buffer
        self.reshard_if_not_optimal = reshard_if_not_optimal
        self.batch_size = batch_size
        self.slice_config = slice_config
        self.conv_config = self._initialize_conv_config()
        self.compute_config = self._initialize_compute_config()
        self.weights, self.bias = self.parameters[path]

    def _initialize_conv_config(self):
        self.output_dtype = ttnn.bfloat16
        shard_layout = None if self.slice_config is not None else ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        conv_config = ttnn.Conv2dConfig(
            weights_dtype=ttnn.bfloat16,
            activation=None if self.is_detect_cv2 else ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU),
            shard_layout=shard_layout,
            act_block_w_div=1,
            transpose_shards=False,
            deallocate_activation=False,
            enable_act_double_buffer=self.enable_act_double_buffer,
            # 640 (L1-resident graph): double-buffer weights so the next weight block streams in while the
            # current one is multiplied (40x40 192->192 3x3: 35.5 -> 32.4 us, bit-exact).
            enable_weights_double_buffer=_DETECT_MEM_CONFIG == ttnn.L1_MEMORY_CONFIG,
            output_layout=self.output_layout,
            reallocate_halo_output=False,
            reshard_if_not_optimal=self.reshard_if_not_optimal,
            # slice_config=self.slice_config,
        )

        if self.deallocate_activation:
            conv_config.deallocate_activation = self.deallocate_activation

        # if self.change_shard:
        #     conv_config.shard_layout = None

        if self.act_block_h:
            conv_config.act_block_h_override = self.act_blocks

        if self.block_shard:
            conv_config.shard_layout = ttnn.TensorMemoryLayout.BLOCK_SHARDED

        if self.block_core_grid is not None:
            # Explicit block-sharded grid (reshards a height-sharded input itself).
            conv_config.shard_layout = ttnn.TensorMemoryLayout.BLOCK_SHARDED
            conv_config.reshard_if_not_optimal = True
            conv_config.core_grid = self.block_core_grid
            conv_config.override_sharding_config = True

        if self.width_shard:
            conv_config.shard_layout = ttnn.TensorMemoryLayout.WIDTH_SHARDED

        if self.bfloat8:
            conv_config.weights_dtype = ttnn.bfloat8_b
            self.output_dtype = ttnn.bfloat8_b

        return conv_config

    def _initialize_compute_config(self):
        return ttnn.init_device_compute_kernel_config(
            self.device.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=not is_wormhole_b0(),  # BH has 1.5MB L1 vs WH 1MB — safe to accumulate in L1
        )

    def __call__(self, x):
        if x.shape[1] != 1:
            input_height = x.shape[1]
            input_width = x.shape[2]
        else:
            input_height = int(math.sqrt(x.shape[2]) // self.batch_size)
            input_width = int(math.sqrt(x.shape[2]) // self.batch_size)
        [x, [out_height, out_width], [self.weights, self.bias]] = ttnn.conv2d(
            input_tensor=x,
            weight_tensor=self.weights,
            in_channels=x.shape[-1],
            out_channels=self.input_params[3],
            device=self.device,
            bias_tensor=self.bias,
            kernel_size=(self.input_params[0], self.input_params[0]),
            stride=(self.input_params[1], self.input_params[1]),
            padding=(self.input_params[2], self.input_params[2]),
            dilation=(self.dilation, self.dilation),
            batch_size=self.batch_size,
            input_height=input_height,
            input_width=input_width,
            conv_config=self.conv_config,
            compute_config=self.compute_config,
            groups=self.groups,
            memory_config=None,
            return_weights_and_bias=True,
            return_output_dim=True,
            dtype=self.output_dtype,
            slice_config=self.slice_config
            if self.slice_config is not None
            else (ttnn.Conv2dL1FullSliceConfig if _DETECT_MEM_CONFIG == ttnn.L1_MEMORY_CONFIG else None),
        )

        if self.is_detect_cv2:
            x = ttnn.sharded_to_interleaved(x, ttnn.L1_MEMORY_CONFIG)
            return x, out_height, out_width

        return x, out_height, out_width


class TtBottleneck:
    def __init__(
        self,
        device,
        parameters,
        path,
        shortcut,
        change_shard,
        input_params,
        act_block_h=False,
        block_shard=False,
        deallocate_activation=False,
        output_layout=ttnn.TILE_LAYOUT,
        tilize=False,
        bottleneck_slice_config_cv1=None,
        bottleneck_slice_config_cv2=None,
        block_core_grid=None,
    ):
        self.device = device
        self.path = path
        self.tilize = tilize
        self.shortcut = shortcut
        self.block_shard = block_shard
        self.cv1 = TtConv(
            device,
            parameters,
            f"{self.path}.cv1",
            input_params,
            change_shard=change_shard,
            block_shard=self.block_shard,
            deallocate_activation=deallocate_activation,
            output_layout=output_layout,
            slice_config=bottleneck_slice_config_cv1,
            block_core_grid=block_core_grid,
        )
        self.cv2 = TtConv(
            device,
            parameters,
            f"{self.path}.cv2",
            input_params,
            act_block_h=act_block_h,
            change_shard=change_shard,
            block_shard=self.block_shard,
            deallocate_activation=deallocate_activation,
            slice_config=bottleneck_slice_config_cv2,
            block_core_grid=block_core_grid,
        )

    def __call__(self, x, ensure_dram=False):
        if ensure_dram and _DETECT_MEM_CONFIG != ttnn.L1_MEMORY_CONFIG:
            if x.is_sharded():
                x = ttnn.sharded_to_interleaved(x, ttnn.DRAM_MEMORY_CONFIG)
            else:
                x = ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)
        cv1, out_h, out_w = self.cv1(x)
        cv2, out_h, out_w = self.cv2(cv1)  # pass cv1
        ttnn.deallocate(cv1)

        if self.tilize:
            x = ttnn.to_layout(x, ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG, dtype=ttnn.bfloat8_b)

        # return ttnn.add(x, cv2, memory_config=ttnn.L1_MEMORY_CONFIG) if self.shortcut else cv2
        return ttnn.add(x, cv2) if self.shortcut else cv2


class TtC2f:
    def __init__(
        self,
        device,
        parameters,
        path,
        n=1,
        shortcut=False,
        change_shard=None,
        input_params=None,
        act_block_h=False,
        bfloat8=True,
        block_shard=False,
        deallocate_activation=False,
        output_layout=ttnn.ROW_MAJOR_LAYOUT,
        slice_config=None,
        bottleneck_slice_config_cv1=None,
        bottleneck_slice_config_cv2=None,
        bottleneck_slice_cv1_list=[],
        bottleneck_slice_cv2_list=[],
        cv2_slice_config=None,
        bottleneck_block_core_grid=None,
    ):
        self.device = device
        self.parameters = parameters
        self.path = path
        self.n = n
        self.shortcut = shortcut
        self.change_shard = change_shard
        self.input_params = input_params
        self.act_block_h = act_block_h
        self.bfloat8 = bfloat8
        self.block_shard = block_shard
        self.deallocate_activation = deallocate_activation
        self.output_layout = output_layout
        self.slice_config = slice_config
        self.bottleneck_slice_config_cv1 = bottleneck_slice_config_cv1
        self.bottleneck_slice_config_cv2 = bottleneck_slice_config_cv2
        self.bottleneck_slice_cv1_list = bottleneck_slice_cv1_list
        self.bottleneck_slice_cv2_list = bottleneck_slice_cv2_list
        self.cv2_slice_config = cv2_slice_config
        self.bottleneck_block_core_grid = bottleneck_block_core_grid
        self.cv1_a = TtConv(
            device,
            self.parameters,
            f"{self.path}.cv1_a",
            input_params=self.input_params[3],
            bfloat8=self.bfloat8,
            change_shard=self.change_shard,
            deallocate_activation=self.deallocate_activation,
            output_layout=self.output_layout,
            slice_config=self.slice_config,
        )

        self.cv1_b = TtConv(
            device,
            self.parameters,
            f"{self.path}.cv1_b",
            input_params=self.input_params[4],
            bfloat8=self.bfloat8,
            change_shard=self.change_shard,
            deallocate_activation=self.deallocate_activation,
            output_layout=self.output_layout,
            slice_config=self.slice_config,
        )

        self.cv2 = TtConv(
            self.device,
            self.parameters,
            f"{self.path}.cv2",
            input_params=self.input_params[1],
            bfloat8=self.bfloat8,
            block_shard=self.block_shard if self.cv2_slice_config is None else False,
            change_shard=self.change_shard,
            deallocate_activation=self.deallocate_activation,
            slice_config=self.cv2_slice_config,
        )

        # Default bottleneck slice config: None for 640x640 (baseline), DRAM 1-slice otherwise
        _bn_default_sc = (
            None
            if _DETECT_MEM_CONFIG == ttnn.L1_MEMORY_CONFIG
            else ttnn.Conv2dSliceConfig(slice_type=ttnn.Conv2dDRAMSliceHeight, num_slices=1)
        )

        self.bottleneck_modules = []
        for i in range(self.n):
            self.tilize = i == 0
            self.bottleneck_modules.append(
                TtBottleneck(
                    self.device,
                    self.parameters,
                    f"{self.path}.m.{i}",
                    self.shortcut,
                    self.change_shard,
                    input_params=self.input_params[2],
                    act_block_h=self.act_block_h,
                    block_shard=self.block_shard,
                    deallocate_activation=self.deallocate_activation,
                    tilize=self.tilize,
                    bottleneck_slice_config_cv1=self.bottleneck_slice_config_cv1
                    if i in self.bottleneck_slice_cv1_list
                    else _bn_default_sc,
                    block_core_grid=self.bottleneck_block_core_grid,
                    bottleneck_slice_config_cv2=self.bottleneck_slice_config_cv2
                    if i in self.bottleneck_slice_cv2_list
                    else _bn_default_sc,
                )
            )

    def __call__(self, x, reshard_bottleneck_input=False):
        cv1_a, out_h_a, out_w_a = self.cv1_a(x)
        cv1_b, out_h_b, out_w_b = self.cv1_b(x)

        if self.slice_config is not None:
            # Ensure outputs are in DRAM for DRAM slicing
            if not cv1_a.memory_config() == ttnn.DRAM_MEMORY_CONFIG:
                cv1_a = ttnn.to_memory_config(cv1_a, ttnn.DRAM_MEMORY_CONFIG)
            if not cv1_b.memory_config() == ttnn.DRAM_MEMORY_CONFIG:
                cv1_b = ttnn.to_memory_config(cv1_b, ttnn.DRAM_MEMORY_CONFIG)
        elif reshard_bottleneck_input:
            cv1_a = ttnn.to_memory_config(cv1_a, ttnn.L1_MEMORY_CONFIG)
            cv1_b = ttnn.to_memory_config(cv1_b, ttnn.L1_MEMORY_CONFIG)

        y = [cv1_a, cv1_b]

        for i in range(self.n):
            z = self.bottleneck_modules[i](y[-1], ensure_dram=reshard_bottleneck_input)
            if (not self.shortcut) and reshard_bottleneck_input:
                z = ttnn.to_memory_config(z, ttnn.L1_MEMORY_CONFIG)
            y.append(z)

        total_width = sum(tensor.shape[-1] for tensor in y)

        if not reshard_bottleneck_input:
            if y[0].is_sharded():
                input_sharded_memory_config = y[0].memory_config()
                input_sharded_spec = input_sharded_memory_config.shard_spec
                shard_height = input_sharded_spec.shape[0]
                ref_grid = input_sharded_spec.grid
                input_sharded_memory_layout = str(input_sharded_memory_config.memory_layout)
                if "HEIGHT" in input_sharded_memory_layout:
                    out_sharded_memory_config_strategy = ttnn.ShardStrategy.HEIGHT
                elif "BLOCK" in input_sharded_memory_layout:
                    out_sharded_memory_config_strategy = ttnn.ShardStrategy.BLOCK
                elif "WIDTH" in input_sharded_memory_layout:
                    out_sharded_memory_config_strategy = ttnn.ShardStrategy.WIDTH

                for idx in range(1, len(y)):
                    if y[idx].is_sharded() and y[idx].memory_config().shard_spec.grid != ref_grid:
                        reshard_cfg = ttnn.create_sharded_memory_config(
                            (shard_height, y[idx].shape[-1]),
                            core_grid=ref_grid,
                            strategy=out_sharded_memory_config_strategy,
                            use_height_and_width_as_shard_shape=True,
                        )
                        y[idx] = ttnn.to_memory_config(y[idx], reshard_cfg)

                out_sharded_memory_config = ttnn.create_sharded_memory_config(
                    (shard_height, total_width),
                    core_grid=ref_grid,
                    strategy=out_sharded_memory_config_strategy,
                    use_height_and_width_as_shard_shape=True,
                )
                x = ttnn.concat(y, -1, memory_config=out_sharded_memory_config)
            else:
                # Handle DRAM tensors (no sharding)
                x = ttnn.concat(y, -1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        else:
            x = ttnn.concat(y, -1, memory_config=ttnn.L1_MEMORY_CONFIG)

        for i in range(len(y)):
            ttnn.deallocate(y[i])
        x, out_h, out_w = self.cv2(x)
        return x, out_h, out_w


class TtSppf:
    def __init__(self, device, parameters, path, input_params, batch_size):
        self.device = device
        self.parameters = parameters
        self.path = path
        self.input_params = input_params
        self.batch_size = batch_size

        self.cv1 = TtConv(
            device, parameters, f"{path}.cv1", input_params=input_params[0], change_shard=True, block_shard=True
        )
        self.cv2 = TtConv(
            device, parameters, f"{path}.cv2", input_params=input_params[1], change_shard=True, block_shard=True
        )

    def __call__(self, x):
        cv1, out_h, out_w = self.cv1(x)
        cv1 = ttnn.to_memory_config(cv1, ttnn.L1_MEMORY_CONFIG)
        cv1 = to_row_major_if_needed(cv1)
        y = [cv1]

        for i in range(3):
            output = ttnn.max_pool2d(
                input_tensor=y[-1],
                batch_size=self.batch_size,
                input_h=out_h,
                input_w=out_w,
                channels=y[-1].shape[-1],
                kernel_size=[5, 5],
                stride=[1, 1],
                padding=[2, 2],
                dilation=[1, 1],
            )
            y.append(output)

        x = sharded_concat_sppf(y)
        for i in range(len(y)):
            ttnn.deallocate(y[i])

        x, out_h, out_w = self.cv2(x)
        return x, out_h, out_w


class TtDetectCv2:
    def __init__(
        self,
        device,
        parameters,
        path,
        input_params,
        block_shard=False,
        conv0_num_slices=1,
        conv1_num_slices=1,
        conv2_num_slices=1,
    ):
        self.device = device
        self.parameters = parameters
        self.path = path
        self.input_params = input_params

        def _detect_slice_config(num_slices):
            if num_slices <= 1 and _DETECT_MEM_CONFIG == ttnn.L1_MEMORY_CONFIG:
                return None  # baseline: no slice_config for 640x640
            elif num_slices <= 1:
                return ttnn.Conv2dL1FullSliceConfig
            else:
                return ttnn.Conv2dSliceConfig(slice_type=ttnn.Conv2dDRAMSliceHeight, num_slices=num_slices)

        self.conv0 = TtConv(
            device,
            parameters,
            f"{path}.0",
            input_params=input_params[0],
            bfloat8=True,
            block_shard=block_shard,
            slice_config=_detect_slice_config(conv0_num_slices),
        )
        self.conv1 = TtConv(
            device,
            parameters,
            f"{path}.1",
            input_params=input_params[1],
            bfloat8=True,
            block_shard=block_shard,
            slice_config=_detect_slice_config(conv1_num_slices),
        )
        # Final 1x1 (box-distribution / class logits) in bf16: bf8 logits dominate the box error
        # (DFL softmax over 16 bins) on real images.
        self.conv2 = TtConv(
            device,
            parameters,
            path,
            input_params=input_params[2],
            bfloat8=False,
            is_fused=False,
            change_shard=True,
            block_shard=block_shard,
            is_detect_cv2=True,
            slice_config=_detect_slice_config(conv2_num_slices),
        )

    def __call__(self, x):
        # DRAM slicing (large resolutions) needs DRAM input; at 640 the head inputs are already
        # L1-resident, and a DRAM round trip per branch only adds copy + reshard ops.
        if _DETECT_MEM_CONFIG != ttnn.L1_MEMORY_CONFIG and x.memory_config().buffer_type != ttnn.BufferType.DRAM:
            if x.is_sharded():
                x = ttnn.sharded_to_interleaved(x, ttnn.DRAM_MEMORY_CONFIG)
            else:
                x = ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)
        x, out_h, out_w = self.conv0(x)
        x, out_h, out_w = self.conv1(x)
        x, out_h, out_w = self.conv2(x)
        return x, out_h, out_w


class TtDFL:
    def __init__(self, device, parameters, path, input_params, num_slices=1):
        self.device = device
        self.parameters = parameters
        self.path = path
        self.input_params = input_params
        if num_slices <= 1 and _DETECT_MEM_CONFIG == ttnn.L1_MEMORY_CONFIG:
            _dfl_sc = None
        elif num_slices <= 1:
            _dfl_sc = ttnn.Conv2dL1FullSliceConfig
        else:
            _dfl_sc = ttnn.Conv2dSliceConfig(slice_type=ttnn.Conv2dDRAMSliceHeight, num_slices=num_slices)

        # bf16 (not bf8) output: DFL distances feed the box decode directly.
        self.conv = TtConv(
            device,
            parameters,
            path,
            input_params,
            bfloat8=False,
            is_fused=False,
            change_shard=False,
            slice_config=_dfl_sc,
        )

    def __call__(self, x, c1=16):
        b, _, a = x.shape
        x = ttnn.reshape(x, (b, 4, c1, a), memory_config=_DETECT_MEM_CONFIG)
        x = ttnn.softmax(x, dim=2, memory_config=_DETECT_MEM_CONFIG)
        x = ttnn.permute(x, (0, 1, 3, 2), memory_config=_DETECT_MEM_CONFIG)
        x, h, w = self.conv(x)
        x = ttnn.sharded_to_interleaved(x, memory_config=_DETECT_MEM_CONFIG)
        x = ttnn.permute(x, (0, 3, 1, 2))
        x = ttnn.reshape(x, (x.shape[0], 1, 4, int(x.shape[3] / 4)))
        x = ttnn.reshape(x, (x.shape[0], x.shape[1] * x.shape[2], x.shape[3]))
        return x


class TtDetect:
    def __init__(
        self,
        device,
        parameters,
        path,
        input_params,
        nc=80,
        ch=(320, 640, 640),
        num_slices=1,
        detect_cv2_conv0_slices=None,
        detect_cv3_conv0_slices=None,
        detect_cv3_conv1_slices=None,
    ):
        self.device = device
        self.parameters = parameters
        self.path = path
        self.input_params = input_params
        self.nc = nc
        self.ch = ch
        self.detect_cv2_modules = []
        self.detect_cv3_modules = []

        # Default slice functions (DRAM multi-slice for large resolutions)
        if detect_cv2_conv0_slices is None:
            detect_cv2_conv0_slices = lambda i: 4 if i in [0, 1] else 1
        if detect_cv3_conv0_slices is None:
            detect_cv3_conv0_slices = lambda i: 4 if i in [0, 1] else 1
        if detect_cv3_conv1_slices is None:
            detect_cv3_conv1_slices = lambda i: 4 if i == 0 else 1

        nl = len(self.ch)
        block_shard = False
        for i in range(nl):
            cv2_params = input_params["cv2_params"][i]["input_params"]
            cv3_params = input_params["cv3_params"][i]["input_params"]

            self.detect_cv2_modules.append(
                TtDetectCv2(
                    device,
                    parameters,
                    f"{path}.cv2.{i}",
                    input_params=cv2_params,
                    block_shard=block_shard,
                    conv0_num_slices=detect_cv2_conv0_slices(i),
                    conv1_num_slices=1,
                    conv2_num_slices=1,
                )
            )
            self.detect_cv3_modules.append(
                TtDetectCv2(
                    device,
                    parameters,
                    f"{path}.cv3.{i}",
                    input_params=cv3_params,
                    block_shard=block_shard,
                    conv0_num_slices=detect_cv3_conv0_slices(i),
                    conv1_num_slices=detect_cv3_conv1_slices(i),
                    conv2_num_slices=1,
                )
            )

        self.dfl_module = TtDFL(
            device,
            parameters,
            f"{path}.dfl",
            input_params=input_params["dfl_params"]["input_params"],
            num_slices=num_slices,
        )

    def _build_fused_constants(self, reg_max, n_extra=0):
        """Constant matrices for the fused 640 DFL + box decode (built once, outside any trace).

        n_extra > 0 (YOLOv8m-seg mask coefficients) appends that many output columns after the classes.
        """
        import torch

        def host(t):
            if self.device.get_num_devices() > 1:
                t = ttnn.get_device_tensors(t)[0]
            return ttnn.to_torch(t).float()

        anchors = host(self.parameters["anchors"]).reshape(2, -1)  # [2, A] grid-unit anchor centers
        strides = host(self.parameters["strides"]).reshape(-1)  # [A]
        n_anchor, nc, reg = anchors.shape[1], self.nc, reg_max
        no_out = 4 + nc + n_extra
        w_bins, w_ones = torch.zeros(4 * reg, 4), torch.zeros(4 * reg, 4)
        for k in range(4):  # box channel = side * reg + bin; sides l, t, r, b
            w_bins[k * reg : (k + 1) * reg, k] = torch.arange(reg, dtype=torch.float32)
            w_ones[k * reg : (k + 1) * reg, k] = 1.0
        # (l, t, r, b) -> (cx - ax, cy - ay, w, h), placed in output columns 0..3
        decode = torch.zeros(4, no_out)
        decode[0, 0], decode[2, 0], decode[1, 1], decode[3, 1] = -0.5, 0.5, -0.5, 0.5
        decode[0, 2] = decode[2, 2] = decode[1, 3] = decode[3, 3] = 1.0
        offset = torch.zeros(1, 1, n_anchor, no_out)  # (ax * s, ay * s) in columns 0..1
        offset[0, 0, :, 0] = anchors[0] * strides
        offset[0, 0, :, 1] = anchors[1] * strides
        place_cls = torch.zeros(nc, no_out)  # class scores -> columns 4..
        place_cls[:, 4 : 4 + nc] = torch.eye(nc)
        place_extra = None
        if n_extra:
            place_extra = torch.zeros(n_extra, no_out)
            place_extra[:, 4 + nc :] = torch.eye(n_extra)
        mapper = ttnn.ReplicateTensorToMesh(self.device) if self.device.get_num_devices() > 1 else None

        def dev(t):
            return ttnn.from_torch(
                t,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.device,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                mesh_mapper=mapper,
            )

        self._fused = {
            "w_bins": dev(w_bins),
            "w_ones": dev(w_ones),
            "decode": dev(decode),
            "stride": dev(strides.reshape(1, 1, n_anchor, 1)),
            "offset": dev(offset),
            "place_cls": dev(place_cls),
            "place_extra": dev(place_extra) if n_extra else None,
            "n_extra": n_extra,
        }
        # Small matmuls: exact-ish accumulation (identity placement of class scores must not lose bits).
        self._fused_mm_cfg = ttnn.init_device_compute_kernel_config(
            self.device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )

    def _fused_dfl_decode(self, box, cls, reg_max, extra=None):
        """640 DFL + dist2bbox + stride + sigmoid(cls) + output concat as ~10 tile-aligned ops.

        box [1, 1, A, 4*reg] logits, cls [1, 1, A, nc] logits (anchors along rows). Equivalent to
        Ultralytics: softmax over bins -> expectation (exp(x) @ bins / exp(x) @ ones), dist2bbox(xywh) and
        * stride via one [4, 4+nc] matmul + per-anchor offset, class scores placed by an identity matmul.
        Replaces the reshape/softmax/permute/1x1-conv DFL, split/decode and the non-tile-aligned
        [4 | nc] concat. Returns [1, 4 + nc, A]; with ``extra`` [1, 1, A, k] (seg mask coefficients),
        those are placed after the classes -> [1, 4 + nc + k, A].
        """
        n_extra = extra.shape[-1] if extra is not None else 0
        if not hasattr(self, "_fused") or self._fused["n_extra"] != n_extra:
            self._build_fused_constants(reg_max, n_extra)
        f, cfg, mem = self._fused, self._fused_mm_cfg, _DETECT_MEM_CONFIG
        e = ttnn.exp(box, memory_config=mem)
        num = ttnn.matmul(e, f["w_bins"], memory_config=mem, compute_kernel_config=cfg)
        den = ttnn.matmul(e, f["w_ones"], memory_config=mem, compute_kernel_config=cfg)
        ttnn.deallocate(e)
        dist = ttnn.div(num, den, memory_config=mem)  # [1, 1, A, 4] expected l, t, r, b
        ttnn.deallocate(num)
        ttnn.deallocate(den)
        out = ttnn.matmul(dist, f["decode"], memory_config=mem, compute_kernel_config=cfg)
        ttnn.deallocate(dist)
        out = ttnn.multiply(out, f["stride"], memory_config=mem)
        out = ttnn.add(out, f["offset"], memory_config=mem)
        scores = ttnn.sigmoid(cls, memory_config=mem)
        placed = ttnn.matmul(scores, f["place_cls"], memory_config=mem, compute_kernel_config=cfg)
        ttnn.deallocate(scores)
        out = ttnn.add(out, placed, memory_config=mem)  # [1, 1, A, 4 + nc (+ k)]
        ttnn.deallocate(placed)
        if extra is not None:
            placed = ttnn.matmul(extra, f["place_extra"], memory_config=mem, compute_kernel_config=cfg)
            out = ttnn.add(out, placed, memory_config=mem)
            ttnn.deallocate(placed)
        out = ttnn.transpose(out, 2, 3, memory_config=mem)  # [1, 1, 4 + nc, A]
        return ttnn.reshape(out, (out.shape[0], out.shape[2], out.shape[3]))

    def __call__(self, x, nc=80, ch=(), reg_max=16, extra_rows=None):
        nc = self.nc
        ch = self.ch
        nl = len(ch)
        no = nc + reg_max * 4

        anchors, strides = self.parameters["anchors"], self.parameters["strides"]

        if _DETECT_MEM_CONFIG == ttnn.L1_MEMORY_CONFIG:
            # 640 (batch 1 per device): concatenate box (64-ch) and class (80-ch) outputs across levels
            # along rows (6400 + 1600 + 400 anchors, all tile-aligned) and transpose once each, instead of
            # per-level channel concats + reshape + level concat + permute + slices, which each went
            # through untilize -> concat -> tilize (~0.18 ms). Same values, same [1, C, A] layouts.
            box_levels, cls_levels = [], []
            for i in range(nl):
                a, _, _ = self.detect_cv2_modules[i](x[i])
                b, _, _ = self.detect_cv3_modules[i](x[i])
                box_levels.append(a)
                cls_levels.append(b)
            box = ttnn.concat(box_levels, dim=2, memory_config=_DETECT_MEM_CONFIG)  # [1, 1, A, 64]
            cls = ttnn.concat(cls_levels, dim=2, memory_config=_DETECT_MEM_CONFIG)  # [1, 1, A, nc]
            x = [list(pair) for pair in zip(box_levels, cls_levels)]  # raw per-level head outputs
            return [self._fused_dfl_decode(box, cls, reg_max, extra_rows), x]
        else:
            for i in range(nl):
                a, _, _ = self.detect_cv2_modules[i](x[i])
                b, _, _ = self.detect_cv3_modules[i](x[i])
                x[i] = ttnn.concat((a, b), dim=3, memory_config=_DETECT_MEM_CONFIG)

            shape = x[0].shape
            xi = []
            for i in x:
                i = ttnn.reshape(i, (shape[0], -1, no), memory_config=_DETECT_MEM_CONFIG)
                xi.append(i)

            x_cat = ttnn.concat(xi, 1, memory_config=_DETECT_MEM_CONFIG)
            x_cat = ttnn.permute(x_cat, (0, 2, 1), memory_config=_DETECT_MEM_CONFIG)

            box = ttnn.slice(x_cat, [0, 0, 0], [1, 64, x_cat.shape[2]], memory_config=_DETECT_MEM_CONFIG)
            cls = ttnn.slice(x_cat, [0, 64, 0], [1, 144, x_cat.shape[2]], memory_config=_DETECT_MEM_CONFIG)
        dfl = self.dfl_module(box)

        # Box decode stays in bf16: bfloat8_b's shared per-16-element exponent quantizes pixel
        # coordinates (0..640) to ~4 px steps, which shifts boxes and breaks NMS de-duplication.
        anchors = ttnn.to_memory_config(anchors, memory_config=_DETECT_MEM_CONFIG, dtype=ttnn.bfloat16)
        dbox = ttnn_decode_bboxes(self.device, dfl, anchors)
        strides = ttnn.to_memory_config(strides, memory_config=_DETECT_MEM_CONFIG, dtype=ttnn.bfloat16)
        dbox = ttnn.multiply(dbox, strides, dtype=ttnn.bfloat16)

        return [ttnn.concat((dbox, ttnn.sigmoid(cls)), dim=1, memory_config=_DETECT_MEM_CONFIG), x]


class TtDetectionModel:
    def __init__(self, device, parameters, res=(1280, 1280), batch_size=1, reg_max=16):
        global _DETECT_MEM_CONFIG
        self.device = device
        self.parameters = parameters
        self.res = res
        self.reg_max = reg_max
        self.batch_size = batch_size

        global SHARDED_CONCAT_L1_FALLBACK_THRESHOLD_BYTES

        # 640x640 tensors fit in L1; larger resolutions need DRAM
        self._use_l1 = res[0] <= 640 and res[1] <= 640
        _DETECT_MEM_CONFIG = ttnn.L1_MEMORY_CONFIG if self._use_l1 else ttnn.DRAM_MEMORY_CONFIG

        global _SPPF_CORE_GRID, _SPPF_NUM_CORES
        if is_wormhole_b0():
            _SPPF_CORE_GRID = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))})
            _SPPF_NUM_CORES = 64
        else:  # BH: 8x10=80 cores (full column width, divides 640 and 1280 evenly)
            _SPPF_CORE_GRID = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 7))})
            _SPPF_NUM_CORES = 80

        # Enable L1 sharded concat for 640x640 (tensors fit in L1)
        if self._use_l1:
            SHARDED_CONCAT_L1_FALLBACK_THRESHOLD_BYTES = 1_000_000_000  # 1GB = always L1
        else:
            SHARDED_CONCAT_L1_FALLBACK_THRESHOLD_BYTES = 0  # force DRAM for large resolutions

        # For 640x640: no slice_config at all (baseline behavior — shard_layout=HEIGHT_SHARDED)
        # For 1280x1280: use explicit slice configs with DRAM slicing for large activations
        if self._use_l1:
            _sc = None  # no slice_config — baseline behavior
            _cv2_sc = None
            _bn_cv1_slices_c2f2 = None
            _bn_cv2_slices_c2f2 = None
            _bn_cv1_list_c2f2 = []
            _bn_cv2_list_c2f2 = []
            _bn_cv1_slices_c2f4 = None
            _bn_cv2_slices_c2f4 = None
            _bn_cv1_list_c2f4 = []
            _bn_cv2_list_c2f4 = []
            _detect_cv2_conv0_slices = lambda i: 1
            _detect_cv3_conv0_slices = lambda i: 1
            _detect_cv3_conv1_slices = lambda i: 1
        else:
            _sc = ttnn.Conv2dL1FullSliceConfig
            _cv2_sc = ttnn.Conv2dL1FullSliceConfig
            _bn_cv1_slices_c2f2 = ttnn.Conv2dSliceConfig(slice_type=ttnn.Conv2dDRAMSliceHeight, num_slices=4)
            _bn_cv2_slices_c2f2 = ttnn.Conv2dSliceConfig(slice_type=ttnn.Conv2dDRAMSliceHeight, num_slices=4)
            _bn_cv1_list_c2f2 = list(range(C2F_DEPTH["model.2"]))
            _bn_cv2_list_c2f2 = list(range(C2F_DEPTH["model.2"]))
            _bn_cv1_slices_c2f4 = ttnn.Conv2dSliceConfig(slice_type=ttnn.Conv2dDRAMSliceHeight, num_slices=4)
            _bn_cv2_slices_c2f4 = ttnn.Conv2dSliceConfig(slice_type=ttnn.Conv2dDRAMSliceHeight, num_slices=2)
            _bn_cv1_list_c2f4 = []
            _bn_cv2_list_c2f4 = []
            _detect_cv2_conv0_slices = lambda i: 4 if i in [0, 1] else 1
            _detect_cv3_conv0_slices = lambda i: 4 if i in [0, 1] else 1
            _detect_cv3_conv1_slices = lambda i: 4 if i == 0 else 1

        # 40x40x192 bottleneck 3x3 convs (c2f_6/12/18, 16 per frame): block-sharded on an explicit grid instead of
        # height-sharded on ~50 cores (where every core streams the full 1728x192 weights). Probe: cv1->cv2 pair
        # 62.5 -> 52.1 us incl. reshard, PCC 0.9998 vs height-sharded.
        bn40_grid = (
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 9))})
            if (self._use_l1 and not is_wormhole_b0())
            else None
        )

        self.conv_0 = TtConv(
            device,
            parameters,
            "model.0",
            input_params=conv_config["input_params"][0],
            act_block_h=False,
            deallocate_activation=True,
        )
        self.conv_1 = TtConv(
            device,
            parameters,
            "model.1",
            input_params=conv_config["input_params"][1],
            act_block_h=False,
            block_shard=True,
        )
        self.c2f_2 = TtC2f(
            device,
            parameters,
            "model.2",
            n=C2F_DEPTH["model.2"],
            shortcut=True,
            input_params=c2f_configs["model.2"]["input_params"],
            slice_config=_sc,
            cv2_slice_config=_cv2_sc,
            bottleneck_slice_config_cv1=_bn_cv1_slices_c2f2,
            bottleneck_slice_config_cv2=_bn_cv2_slices_c2f2,
            bottleneck_slice_cv1_list=_bn_cv1_list_c2f2,
            bottleneck_slice_cv2_list=_bn_cv2_list_c2f2,
        )
        self.conv_3 = TtConv(
            device,
            parameters,
            "model.3",
            input_params=conv_config["input_params"][2],
            deallocate_activation=False,
        )
        self.c2f_4 = TtC2f(
            device,
            parameters,
            "model.4",
            n=C2F_DEPTH["model.4"],
            shortcut=True,
            input_params=c2f_configs["model.4"]["input_params"],
            slice_config=_sc,
            cv2_slice_config=_cv2_sc,
            bottleneck_slice_config_cv1=_bn_cv1_slices_c2f4,
            bottleneck_slice_config_cv2=_bn_cv2_slices_c2f4,
            bottleneck_slice_cv1_list=_bn_cv1_list_c2f4,
            bottleneck_slice_cv2_list=_bn_cv2_list_c2f4,
        )
        self.conv_5 = TtConv(device, parameters, "model.5", input_params=conv_config["model.5"], block_shard=True)
        self.c2f_6 = TtC2f(
            device,
            parameters,
            "model.6",
            n=C2F_DEPTH["model.6"],
            bottleneck_block_core_grid=bn40_grid,
            shortcut=True,
            block_shard=True,
            change_shard=True,
            input_params=c2f_configs["model.6"]["input_params"],
            slice_config=_sc,
            cv2_slice_config=_cv2_sc,
        )
        self.conv_7 = TtConv(
            device,
            parameters,
            "model.7",
            input_params=conv_config["input_params"][3],
            block_shard=True,
            reshard_if_not_optimal=False,
        )
        self.c2f_8 = TtC2f(
            device,
            parameters,
            "model.8",
            n=C2F_DEPTH["model.8"],
            shortcut=True,
            change_shard=True,
            block_shard=True,
            input_params=c2f_configs["model.8"]["input_params"],
            slice_config=_sc,
            cv2_slice_config=_cv2_sc,
        )
        self.sppf_9 = TtSppf(
            device, parameters, "model.9", input_params=sppf_configs["input_params"], batch_size=self.batch_size
        )
        self.c2f_12 = TtC2f(
            device,
            parameters,
            "model.12",
            n=C2F_DEPTH["model.12"],
            bottleneck_block_core_grid=bn40_grid,
            shortcut=False,
            bfloat8=True,
            block_shard=True,
            input_params=c2f_configs["model.12"]["input_params"],
            slice_config=_sc,
            cv2_slice_config=_cv2_sc,
        )
        self.c2f_15 = TtC2f(
            device,
            parameters,
            "model.15",
            n=C2F_DEPTH["model.15"],
            shortcut=False,
            input_params=c2f_configs["model.15"]["input_params"],
            slice_config=_sc,
            cv2_slice_config=_cv2_sc,
        )
        self.conv_16 = TtConv(
            device,
            parameters,
            "model.16",
            input_params=conv_config["input_params"][4],
            block_shard=True,
            slice_config=_sc,
        )
        self.c2f_18 = TtC2f(
            device,
            parameters,
            "model.18",
            n=C2F_DEPTH["model.18"],
            bottleneck_block_core_grid=bn40_grid,
            shortcut=False,
            input_params=c2f_configs["model.18"]["input_params"],
            slice_config=_sc,
            cv2_slice_config=_cv2_sc,
        )
        self.conv_19 = TtConv(
            device, parameters, "model.19", input_params=conv_config["input_params"][5], block_shard=True
        )
        self.c2f_21 = TtC2f(
            device,
            parameters,
            "model.21",
            n=C2F_DEPTH["model.21"],
            shortcut=False,
            input_params=c2f_configs["model.21"]["input_params"],
            block_shard=True,
            change_shard=False,
            slice_config=_sc,
            cv2_slice_config=_cv2_sc,
        )
        self.detect_22 = TtDetect(
            device,
            parameters,
            "model.22",
            detect_config,
            num_slices=1,
            detect_cv2_conv0_slices=_detect_cv2_conv0_slices,
            detect_cv3_conv0_slices=_detect_cv3_conv0_slices,
            detect_cv3_conv1_slices=_detect_cv3_conv1_slices,
        )

    def __call__(self, x):
        x = self.forward_features(x)
        return self.detect_22(x, nc=80, ch=DETECT_CH, reg_max=self.reg_max)

    def forward_features(self, x):
        """Backbone + neck. Returns the three head inputs [P3 (80x80), P4 (40x40), P5 (20x20)] at 640x640."""
        N, C, H, W = x.shape
        min_channels = 16
        # 640x640: pad + NCHW->NHWC permute in L1 and hand conv_0 a flat [1, 1, N*H*W, 16] tensor.
        # The DRAM path (kept for larger resolutions) made conv_0 reshard a [409600, 16] row-major
        # tensor with 32 B pages out of DRAM: ~1.56 ms -> ~0.38 ms, bit-exact conv_0 output.
        prep_mem = ttnn.L1_MEMORY_CONFIG if self._use_l1 else ttnn.DRAM_MEMORY_CONFIG
        if C < min_channels:
            channel_padding_needed = min_channels - C
            x = ttnn.pad(
                x,
                ((0, 0), (0, channel_padding_needed), (0, 0), (0, 0)),
                value=0.0,
                memory_config=prep_mem,
            )
        x = ttnn.permute(x, (0, 2, 3, 1), memory_config=prep_mem)  # NCHW -> NHWC
        if self._use_l1:
            x = ttnn.reshape(x, (1, 1, x.shape[0] * x.shape[1] * x.shape[2], x.shape[3]))
        else:
            x = ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)
        conv_0, out_h, out_w = self.conv_0(x)
        conv_1, out_h, out_w = self.conv_1(conv_0)
        ttnn.deallocate(conv_0)
        c2f_2, out_h, out_w = self.c2f_2(conv_1)
        ttnn.deallocate(conv_1)
        conv_3, out_h, out_w = self.conv_3(c2f_2)
        ttnn.deallocate(c2f_2)

        c2f_4, out_h, out_w = self.c2f_4(conv_3)
        ttnn.deallocate(conv_3)

        conv_5, out_h, out_w = self.conv_5(c2f_4)

        c2f_6, out_h, out_w = self.c2f_6(conv_5)
        ttnn.deallocate(conv_5)

        c2f_6 = ttnn.sharded_to_interleaved(c2f_6, ttnn.L1_MEMORY_CONFIG)
        if self._use_l1:
            c2f_6 = ttnn.to_memory_config(c2f_6, ttnn.L1_MEMORY_CONFIG)
        conv_7, out_h, out_w = self.conv_7(c2f_6)

        c2f_8, out_h, out_w = self.c2f_8(conv_7, reshard_bottleneck_input=True)
        ttnn.deallocate(conv_7)

        nine, out_h, out_w = self.sppf_9(c2f_8)
        ttnn.deallocate(c2f_8)

        nine = ttnn.to_memory_config(nine, ttnn.L1_MEMORY_CONFIG)
        sppf_9 = to_row_major_if_needed(nine)
        sppf_9 = ttnn.reshape(sppf_9, (self.batch_size, out_h, out_w, sppf_9.shape[-1]))
        nhw = sppf_9.shape[0] * sppf_9.shape[1] * sppf_9.shape[2]
        num_cores = determine_num_cores(nhw, sppf_9.shape[2])
        core_grid = get_core_grid_from_num_cores(num_cores)
        shardspec = ttnn.create_sharded_memory_config_(
            sppf_9.shape, core_grid, ttnn.ShardStrategy.HEIGHT, orientation=ttnn.ShardOrientation.ROW_MAJOR
        )
        if sppf_9.is_sharded():
            sppf_9 = ttnn.reshard(sppf_9, shardspec)
        else:
            sppf_9 = ttnn.interleaved_to_sharded(sppf_9, shardspec)

        sppf_9 = ttnn.upsample(sppf_9, (2, 2), memory_config=sppf_9.memory_config())

        x = ttnn.reshape(sppf_9, (1, 1, (self.batch_size) * sppf_9.shape[1] * sppf_9.shape[2], sppf_9.shape[-1]))

        c2f_6 = to_row_major_if_needed(c2f_6)
        x = sharded_concat([x, c2f_6])

        ttnn.deallocate(c2f_6)

        c2f_12, out_h, out_w = self.c2f_12(x)
        ttnn.deallocate(x)
        ttnn.deallocate(sppf_9)

        c2f_12 = ttnn.sharded_to_interleaved(c2f_12, ttnn.L1_MEMORY_CONFIG)
        c2f_12 = to_row_major_if_needed(c2f_12)
        twelve = ttnn.clone(c2f_12, dtype=ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
        c2f_12 = ttnn.reshape(
            c2f_12,
            (self.batch_size, out_h, out_w, c2f_12.shape[-1]),
            memory_config=ttnn.L1_MEMORY_CONFIG if self._use_l1 else None,
        )
        nhw = c2f_12.shape[0] * c2f_12.shape[1] * c2f_12.shape[2]
        num_cores = determine_num_cores(nhw, c2f_12.shape[2])
        core_grid = get_core_grid_from_num_cores(num_cores)
        shardspec = ttnn.create_sharded_memory_config_(
            c2f_12.shape, core_grid, ttnn.ShardStrategy.HEIGHT, orientation=ttnn.ShardOrientation.ROW_MAJOR
        )
        if c2f_12.is_sharded():
            c2f_12 = ttnn.reshard(c2f_12, shardspec)
        else:
            c2f_12 = ttnn.interleaved_to_sharded(c2f_12, shardspec)

        if not self._use_l1 and hasattr(self.c2f_12, "cv2_slice_config") and self.c2f_12.cv2_slice_config is not None:
            if c2f_12.is_sharded():
                c2f_12 = ttnn.sharded_to_interleaved(c2f_12, ttnn.DRAM_MEMORY_CONFIG)
            else:
                c2f_12 = ttnn.to_memory_config(c2f_12, ttnn.DRAM_MEMORY_CONFIG)

            c2f_12 = ttnn.upsample(c2f_12, (2, 2))

        else:
            c2f_12 = ttnn.upsample(c2f_12, (2, 2), memory_config=c2f_12.memory_config())

        x = ttnn.reshape(c2f_12, (1, 1, (self.batch_size) * c2f_12.shape[1] * c2f_12.shape[2], c2f_12.shape[-1]))
        c2f_4 = to_row_major_if_needed(c2f_4)
        # Keep the concat output height-sharded: c2f_15's cv1_a / cv1_b (1x1, height-sharded) consume it
        # directly instead of each resharding an L1-interleaved copy.
        x = sharded_concat([x, c2f_4], skip_s2i=self._use_l1)
        ttnn.deallocate(c2f_4)
        ttnn.deallocate(c2f_12)

        c2f_15, out_h, out_w = self.c2f_15(x)
        ttnn.deallocate(x)

        c2f_15 = ttnn.sharded_to_interleaved(c2f_15, ttnn.L1_MEMORY_CONFIG)
        fifteen = ttnn.clone(c2f_15, dtype=ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
        conv_16, out_h, out_w = self.conv_16(c2f_15)
        ttnn.deallocate(c2f_15)
        conv_16 = ttnn.sharded_to_interleaved(conv_16, ttnn.L1_MEMORY_CONFIG)
        conv_16 = to_row_major_if_needed(conv_16)
        x = sharded_concat([conv_16, twelve])
        x = ttnn.sharded_to_interleaved(x, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(twelve)
        ttnn.deallocate(conv_16)

        c2f_18, out_h, out_w = self.c2f_18(x)
        ttnn.deallocate(x)

        c2f_18 = ttnn.sharded_to_interleaved(c2f_18, ttnn.L1_MEMORY_CONFIG)
        eighteen = ttnn.clone(c2f_18, dtype=ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
        conv_19, out_h, out_w = self.conv_19(c2f_18)
        ttnn.deallocate(c2f_18)
        conv_19 = ttnn.sharded_to_interleaved(conv_19, ttnn.L1_MEMORY_CONFIG)
        conv_19 = to_row_major_if_needed(conv_19)
        nine = to_row_major_if_needed(nine)
        x = sharded_concat([conv_19, nine])

        ttnn.deallocate(nine)
        ttnn.deallocate(conv_19)
        c2f_21, out_h, out_w = self.c2f_21(x, reshard_bottleneck_input=True)
        c2f_21 = ttnn.sharded_to_interleaved(c2f_21, ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(x)
        x = [fifteen, eighteen, c2f_21]
        if not self._use_l1:
            x = [
                ttnn.to_memory_config(tensor, ttnn.DRAM_MEMORY_CONFIG)
                if tensor.memory_config().buffer_type != ttnn.BufferType.DRAM
                else tensor
                for tensor in x
            ]
        return x


class TtYolov8mModel:
    def __init__(self, device, parameters, res=(1280, 1280), batch_size=1):
        self.device = device
        self.parameters = parameters
        self.res = res
        self.detection_model = TtDetectionModel(device, parameters, res, batch_size)

    def __call__(self, x):
        return self.detection_model(x)
