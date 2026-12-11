# SPDX-License-Identifier: Apache-2.0
"""vLLM multimodal registration for Qwen4TTForCausalLM (image input, workstream V). Only with QWEN4_VISION=1.

vLLM 0.33 has no Qwen4 classes; the checkpoint's vision side is Qwen3-VL-shaped (Qwen2VLImageProcessor, patch 16,
merge 2, <|vision_start|><|image_pad|><|vision_end|> placeholders), so vLLM's Qwen3-VL multimodal processor is used with
a ProcessingInfo that (a) accepts our shim config (tools/qwen4_vllm_shim) instead of Qwen3VLConfig and (b) uses the
checkpoint's own HF processor (processing_qwen4.Qwen4VLProcessor, trust_remote_code) instead of Qwen3VLProcessor.
Images only (video: phase 2).

The TT plugin forwards each request's processor fields (pixel_values, image_grid_thw) plus the placeholder offsets /
lengths / identifiers to prefill_forward; the adapter runs the encoder on the host (tt/vision_host.py) and computes the
3D positions itself (vision_host.rope_index).
"""

from collections.abc import Mapping

from transformers.processing_utils import ProcessorMixin
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"


class Qwen4TTProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config()

    def get_hf_processor(self, **kwargs: object):
        return self.ctx.get_hf_processor(ProcessorMixin, **kwargs)

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None, "video": 0}


class Qwen4TTDummyInputsBuilder(Qwen3VLDummyInputsBuilder):
    pass


def enable_vision(cls):
    """Make the adapter class a vLLM multimodal (image) model. Called at import time when QWEN4_VISION=1, so the API
    server, the engine and the workers all see the same registration."""
    cls = MULTIMODAL_REGISTRY.register_processor(
        Qwen3VLMultiModalProcessor, info=Qwen4TTProcessingInfo, dummy_inputs=Qwen4TTDummyInputsBuilder
    )(cls)
    cls.supports_multimodal = True
    cls.supports_multimodal_raw_input_only = False
    cls.requires_raw_input_tokens = False
    cls.supports_encoder_tp_data = False

    @classmethod
    def get_placeholder_str(_cls, modality: str, i: int):
        if modality.startswith("image"):
            return PLACEHOLDER
        if modality.startswith("video"):
            return None
        raise ValueError(f"Only image modality is supported (got {modality})")

    cls.get_placeholder_str = get_placeholder_str
    return cls
