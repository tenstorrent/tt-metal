# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math

from loguru import logger

import ttnn
from models.demos.qwen3_vl.tt.common import get_hf_visual, nearest_multiple
from models.tt_transformers.tt.model_config import ModelArgs


class ModelOptimizations:
    def __init__(self, model_name):
        """Configuration optimized for accuracy
        Only 70B models uses bfp4 MLPs in this configuration
        """
        self.bfp4_mlp = False
        # self.bfp4_mlp = "Qwen3-VL-32B" in model_name


VISION_PRECISIONS = ("demo", "full")


def vision_optimizations(precision, depth, model_name):
    """(optimizations, weight dtype) to pass to VisionModelArgs / DropInVisionTransformer for a vision precision.

    demo: DecodersPrecision.accuracy with BFP8 default weights, as demo.py.
    full: BF16 weights, activations and attention inputs, HiFi4 for the QKV/SDPA/WO matmuls; pass
          vision_precision="full" to VisionModelArgs as well (it raises the formats the modules choose themselves).
    """
    from models.tt_transformers.tt.model_config import DecodersPrecision, MathFidelitySetting
    from models.tt_transformers.tt.model_config import ModelOptimizations as DecoderOptimizations
    from models.tt_transformers.tt.model_config import OpGroup, PrecisionSetting, TensorGroup

    assert precision in VISION_PRECISIONS, f"vision precision {precision!r} not in {VISION_PRECISIONS}"
    if precision == "demo":
        return DecodersPrecision.accuracy(depth, model_name), ttnn.bfloat8_b
    hifi4 = MathFidelitySetting.HIFI4
    conf = DecoderOptimizations(
        {
            "TensorPrecision": {
                TensorGroup.WQKV: PrecisionSetting.BF16,
                TensorGroup.KV_CACHE: PrecisionSetting.BF16,
                TensorGroup.WO: PrecisionSetting.BF16,
                TensorGroup.ACTIVATION: PrecisionSetting.BF16,
            },
            "OpFidelity": {
                OpGroup.LI_QKV_DECODE: hifi4,
                OpGroup.LI_QKV_PREFILL: hifi4,
                OpGroup.SDPA_DECODE: hifi4,
                OpGroup.SDPA_PREFILL: hifi4,
                OpGroup.LI_O_DECODE: hifi4,
                OpGroup.LI_O_PREFILL: hifi4,
            },
        }
    )
    opt = DecodersPrecision(depth, model_name, conf)
    opt.__name__ = "accuracy+vision_full"
    return opt, ttnn.bfloat16


class VisionModelArgs(ModelArgs):
    def __init__(self, *args, vision_precision="demo", mask_padding=True, **kwargs):
        """vision_precision: "demo" keeps the block formats the vision modules hard-code (BFP8 QKV / MLP weights and
        attention inputs, LayerNorm without fp32 accumulation, HiFi2/fp16-acc MLP and mergers). "full" raises all of
        them to BF16 / HiFi4 with fp32 accumulation; use it with vision_optimizations("full", ...).
        mask_padding: the tower pads each image's patch sequence; mask the padded keys in attention (HF attends only
        within the image)."""
        super().__init__(*args, **kwargs)
        assert (
            vision_precision in VISION_PRECISIONS
        ), f"vision_precision {vision_precision!r} not in {VISION_PRECISIONS}"
        self.vision_precision = vision_precision
        full = vision_precision == "full"
        # formats the vision modules would otherwise hard-code as block floats
        self.vision_bfp8_dtype = ttnn.bfloat16 if full else ttnn.bfloat8_b
        self.vision_bfp4_dtype = ttnn.bfloat16 if full else ttnn.bfloat4_b
        self.vision_layernorm_fp32_acc = full
        self.vision_mask_padding = mask_padding
        if full:
            self.compute_kernel_config_hifi2_fp16 = self.compute_kernel_config_hifi4

        # Core dimensions from HF config
        self.dim = self.hf_config.vision_config.hidden_size
        self.unpadded_hidden_dim = self.hf_config.vision_config.intermediate_size
        self.hidden_dim = nearest_multiple(  # pad to a tile multiple per device
            self.unpadded_hidden_dim, self.tile_size * self.num_devices
        )
        if self.hidden_dim != self.unpadded_hidden_dim:
            logger.info(f"padding hidden dim from {self.unpadded_hidden_dim} to {self.hidden_dim}")
        self.head_dim = self.hf_config.vision_config.hidden_size // self.hf_config.vision_config.num_heads
        self.n_heads = self.hf_config.vision_config.num_heads
        self.n_kv_heads = self.hf_config.vision_config.num_heads

        self.padded_head_dim = math.ceil(self.head_dim / self.tile_size) * self.tile_size

        if self.padded_head_dim != self.head_dim:
            logger.info(f"padding head dim from {self.head_dim} to {self.padded_head_dim}")

        self.qkv_size = self.padded_head_dim * (2 * self.n_kv_heads + self.n_heads)
        self.MAX_QKV_MM_SEQ_LEN = self.MAX_QKV_MM_SEQ_LEN

        self.optimizations = ModelOptimizations(
            self.model_name
        )  # todo)) implement finer grained control similar to tt_transformers'

        num_rows = lambda seq_len: min(seq_len, 1024 if self.is_galaxy else 2048)
        k_dim = self.dim // self.cluster_shape[0] if self.is_galaxy else self.dim
        n_dim = self.dim // self.cluster_shape[1] if self.is_galaxy else self.dim
        self.model_config["VISION_WO_PREFILL_PROGCFG"] = lambda seq_len: self.matmul_config(
            m=num_rows(seq_len),
            k=k_dim,
            n=n_dim,
            grid_size=self.find_prefill_grid(num_rows(seq_len), n_dim // self.tile_size),
            in0_block_w=1 if self.is_galaxy else self.dim // 1024,
            fuse_batch=seq_len <= 1024,
        )

        assert self.n_kv_heads % self.cluster_shape[1] == 0, "n_kv_heads must be divisible by num_devices"

    def prepare_residual_tensor_prefill(self, x_bsh):
        """
        Prepare inputs for prefill mode.
        x: (batch, seq, hidden_dim)
        B: batch (1)
        S: sequence len
        H: dim
        """

        x_1BSH = x_bsh.unsqueeze(0)

        # input goes to DRAM
        xs_1BSH = ttnn.from_torch(
            x_1BSH,
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )
        return xs_1BSH

    # Visual model does not use distributed norm for now
    def is_distributed_norm(self, mode):
        return False

    def get_state_dict_prefix(self, module_name, layer_num=None, deepstack_merger_num=None):
        layer_prefix = f"visual.blocks.{layer_num}." if layer_num is not None else ""
        module_map = {
            "MLP": "feed_forward",
            "VisionAttention": "attention",
            "VisionBlock": "",
            "VisionTransformer": "visual",
            "PatchMerger": "visual.merger",
            "norm1": "norm1",
            "norm2": "norm2",
            "DeepstackMerger": f"visual.deepstack_merger_list.{deepstack_merger_num}",
            "": "",  # If no module is given, just get layer prefix
        }
        return layer_prefix + module_map[module_name]

    def reference_vision_model(self, depth=None):
        # Workaround until Qwen2.5-VL is fully integrated into a HF release
        import torch
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (
            Qwen3VLForConditionalGeneration as AutoModelForCausalLM,
        )

        print("Loading Qwen3-VL model: ", AutoModelForCausalLM)
        config = AutoModelForCausalLM.config_class.from_pretrained(self.CKPT_DIR)
        config.vision_config.depth = depth if depth is not None else config.vision_config.depth
        # transformers 5.x loads in the config dtype (bf16) by default; force float32 so the reference
        # and its sub-modules match the float32 test inputs (4.x defaulted to float32).
        model = AutoModelForCausalLM.from_pretrained(self.CKPT_DIR, config=config, torch_dtype=torch.float32)
        return get_hf_visual(model)

    def reference_vision_block(self, layer_num=0):
        return self.reference_vision_model().blocks[layer_num]

    def reference_mlp(self):
        return self.reference_vision_block().mlp

    def reference_attention(self):
        return self.reference_vision_block().attn

    def reference_rms_norm(self):
        return self.reference_vision_block().norm2

    def reference_patch_merger(self):
        return self.reference_vision_model().merger

    def reference_deepstack_merger(self):
        return self.reference_vision_model().deepstack_merger_list[0]

    def reference_patch_embed(self):
        return self.reference_vision_model().patch_embed
