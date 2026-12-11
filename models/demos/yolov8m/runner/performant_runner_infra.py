# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

import torch
from loguru import logger
from ttnn.model_preprocessing import preprocess_model_parameters

import ttnn
from models.common.utility_functions import divup, is_wormhole_b0
from models.demos.yolov8m.common import YOLOV8M_INPUT_H, YOLOV8M_INPUT_W, load_torch_model
from models.demos.yolov8m.tt.tt_yolov8m_utils import create_custom_mesh_preprocessor
from models.demos.yolov8m.tt.ttnn_yolov8m import TtYolov8mModel
from tests.ttnn.utils_for_testing import assert_with_pcc


class YOLOv8mPerformanceRunnerInfra:
    # Overridable hooks so variants sharing this runner (e.g. YOLOv8m-seg) only swap the model.
    model_name = "Yolov8m"
    load_torch_model = staticmethod(load_torch_model)
    create_custom_mesh_preprocessor = staticmethod(create_custom_mesh_preprocessor)
    tt_model_cls = TtYolov8mModel

    def __init__(
        self,
        device,
        batch_size,
        model_location_generator=None,
        mesh_mapper=None,
        mesh_composer=None,
        weights_mesh_mapper=None,
        inp_h=None,
        inp_w=None,
    ):
        super().__init__()
        torch.manual_seed(0)
        self.pcc_passed = False
        self.pcc_message = "Did you forget to call validate()?"
        self.device = device
        self.batch_size = batch_size
        self.model_location_generator = model_location_generator

        torch_model = self.load_torch_model(model_location_generator)
        self.mesh_mapper = mesh_mapper
        self.mesh_composer = mesh_composer
        self.weights_mesh_mapper = weights_mesh_mapper
        self.num_devices = device.get_num_devices()
        inp_h = YOLOV8M_INPUT_H if inp_h is None else inp_h
        inp_w = YOLOV8M_INPUT_W if inp_w is None else inp_w
        input_shape = (self.batch_size, 3, inp_h, inp_w)
        parameters = preprocess_model_parameters(
            initialize_model=lambda: torch_model,
            custom_preprocessor=self.create_custom_mesh_preprocessor(
                device, self.weights_mesh_mapper, inp_h=inp_h, inp_w=inp_w
            ),
            device=device,
        )
        self.ttnn_yolov8_model = self.tt_model_cls(device=device, parameters=parameters, res=(inp_h, inp_w))
        self.torch_input_tensor = torch.randn(input_shape, dtype=torch.float32)
        self.tt_input_tensor = ttnn.from_torch(self.torch_input_tensor, ttnn.bfloat16, mesh_mapper=self.mesh_mapper)
        self.torch_output_tensor = torch_model(self.torch_input_tensor)

    def run(self):
        self.output_tensor = self.ttnn_yolov8_model(self.input_tensor)

    def _setup_l1_sharded_input(self, device, torch_input_tensor=None, min_channels=16, uint8_input=False):
        torch_input_tensor = self.torch_input_tensor if torch_input_tensor is None else torch_input_tensor
        n, c_in, h, w = torch_input_tensor.shape

        # On BH, sending 3-channel bf16 instead of pre-padding to 16 channels
        # gives two compounding wins:
        #   1. h2d volume shrinks 5.3x (3*H*W*2 vs 16*H*W*2 bytes per chip)
        #   2. shard_height = N*C*H = 1*3*640 = 1920 divides cleanly by 120,
        #      so the input shard can use the full BH grid of 120 cores
        #      (vs 80 with 16-channel padding, where 10240 % 120 != 0).
        # WH stays at 16-channel padded + 8x8=64 cores (1MB L1 makes the
        # narrow shards from 3-channel input less helpful).
        if is_wormhole_b0():
            c = max(c_in, min_channels)
            if c % min_channels != 0:
                c = ((c // min_channels) + 1) * min_channels
            core_grid = ttnn.CoreGrid(y=8, x=8)
        else:
            c = c_in  # keep 3-channel; conv_0 picks up in_channels=3 from x.shape[-1]
            # BH single-chip compute grid is 12 cols × 10 rows; CoreGrid(y, x)
            # = (rows, cols), so y=10 x=12 = 120 cores.  shard_height = 1×3×640
            # = 1920 divides cleanly by 120 (1920/120 = 16 elements per core).
            core_grid = ttnn.CoreGrid(y=10, x=12)

        # Cache memory config (same shape every frame)
        if not hasattr(self, "_cached_input_mem_config"):
            n_per = n // self.num_devices if n // self.num_devices != 0 else n
            self._cached_input_mem_config = ttnn.create_sharded_memory_config(
                [n_per, c, h, w],
                core_grid,
                ttnn.ShardStrategy.HEIGHT,
            )
            self._cached_device_shape = device.shape
        input_mem_config = self._cached_input_mem_config

        assert torch_input_tensor.ndim == 4, "Expected input tensor to have shape (BS, C, H, W)"

        # Use mesh_mapper for a single from_torch call instead of 24x individual
        # from_torch + from_host_shards.  ~150x faster (0.06ms vs 8.7ms).
        if not hasattr(self, "_cached_shard_mapper"):
            self._cached_shard_mapper = ttnn.ShardTensorToMesh(device, dim=0)

        if uint8_input:
            # uint8 TILE host tensor: half the wire bytes of bf16 RM.  Host-side
            # tilize is a CPU memcpy reorder.  Device-side path:
            #   typecast(u8 TILE → bf16 TILE) → multiply(1/255) → untilize → reshard
            # Note: a uint8 ROW_MAJOR + on-device tilize variant was attempted
            # but the LLK tilize compute kernel produces ~99% wrong output for
            # uint8 input (unpacker format mismatch — unfixed upstream).
            assert (
                torch_input_tensor.dtype == torch.uint8
            ), f"uint8_input=True requires torch.uint8 input, got {torch_input_tensor.dtype}"
            tt_inputs_host = ttnn.from_torch(
                torch_input_tensor,
                dtype=ttnn.uint8,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=self._cached_shard_mapper,
            )
        else:
            tt_inputs_host = ttnn.from_torch(
                torch_input_tensor,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=self._cached_shard_mapper,
            )
        return tt_inputs_host, input_mem_config

    def _setup_dram_sharded_input(self, device, torch_input_tensor=None, uint8_input=False):
        if uint8_input and torch_input_tensor is None:
            torch_input_tensor = (self.torch_input_tensor.clamp(0, 1) * 255).to(torch.uint8)
        tt_inputs_host, input_mem_config = self._setup_l1_sharded_input(
            device, torch_input_tensor=torch_input_tensor, uint8_input=uint8_input
        )
        dram_grid_size = device.dram_grid_size()

        if uint8_input:
            # uint8 TILE arrives via interleaved DRAM (no special shard layout
            # needed for the h2d target).  The bf16-RM sharded layout is
            # produced by the in-trace untilize, sized for the *bf16* host shape.
            sharded_mem_config_DRAM = ttnn.DRAM_MEMORY_CONFIG
            n, c, h, w = torch_input_tensor.shape
            volume_bf16 = n * c * h * w
            dram_shard_spec_bf16 = ttnn.ShardSpec(
                ttnn.CoreRangeSet(
                    {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(dram_grid_size.x - 1, dram_grid_size.y - 1))}
                ),
                [
                    divup(volume_bf16 // w, (dram_grid_size.x * dram_grid_size.y)),
                    w,
                ],
                ttnn.ShardOrientation.ROW_MAJOR,
            )
            self._bf16_dram_sharded_config = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, dram_shard_spec_bf16
            )
        else:
            dram_shard_spec = ttnn.ShardSpec(
                ttnn.CoreRangeSet(
                    {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(dram_grid_size.x - 1, dram_grid_size.y - 1))}
                ),
                [
                    divup(tt_inputs_host.volume() // tt_inputs_host.shape[-1], (dram_grid_size.x * dram_grid_size.y)),
                    tt_inputs_host.shape[-1],
                ],
                ttnn.ShardOrientation.ROW_MAJOR,
            )
            sharded_mem_config_DRAM = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, dram_shard_spec
            )

        return tt_inputs_host, sharded_mem_config_DRAM, input_mem_config

    def validate(self, output_tensor=None, torch_output_tensor=None):
        ttnn_output_tensor = self.output_tensor if output_tensor is None else output_tensor
        torch_output_tensor = self.torch_output_tensor if torch_output_tensor is None else torch_output_tensor
        output_tensor = ttnn.to_torch(ttnn_output_tensor[0], mesh_composer=self.mesh_composer)
        self.pcc_passed, self.pcc_message = assert_with_pcc(self.torch_output_tensor[0], output_tensor, pcc=0.99)

        logger.info(f"{self.model_name} - batch_size={self.batch_size}, PCC={self.pcc_message}")

    def dealloc_output(self):
        # Outputs nest arbitrarily (detect: [y, [[box_i, cls_i] per level]]; seg adds [feats, mc, proto]).
        def _free(t):
            if isinstance(t, (list, tuple)):
                for u in t:
                    _free(u)
            else:
                ttnn.deallocate(t)

        _free(self.output_tensor)


def yolov8m_dram_sharded_input_from_torch(device, torch_input_tensor):
    """Upload NCHW tensor to device in DRAM height-sharded layout (same as performant-runner staging)."""
    assert torch_input_tensor.ndim == 4, "Expected input shape (N, C, H, W)"
    input_tensor = [torch_input_tensor[i].unsqueeze(0) for i in range(torch_input_tensor.shape[0])]
    tt_inputs_host = ttnn.from_host_shards(
        [ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT) for t in input_tensor], device.shape
    )
    dram_grid_size = device.dram_grid_size()
    dram_shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(dram_grid_size.x - 1, dram_grid_size.y - 1))}
        ),
        [
            divup(tt_inputs_host.volume() // tt_inputs_host.shape[-1], (dram_grid_size.x * dram_grid_size.y)),
            tt_inputs_host.shape[-1],
        ],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    sharded_mem_config_DRAM = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, dram_shard_spec
    )
    return tt_inputs_host.to(device, sharded_mem_config_DRAM)
