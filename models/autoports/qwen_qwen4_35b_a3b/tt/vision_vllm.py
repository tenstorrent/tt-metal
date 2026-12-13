# SPDX-License-Identifier: Apache-2.0
"""vLLM multimodal registration for Qwen4TTForCausalLM (image input, workstream V). Only with QWEN4_VISION=1.

vLLM 0.33 has no Qwen4 classes; the checkpoint's vision side is Qwen3-VL-shaped (Qwen2VLImageProcessor, patch 16,
merge 2, <|vision_start|><|image_pad|><|vision_end|> placeholders), so vLLM's Qwen3-VL multimodal processor is used with
a ProcessingInfo that (a) accepts our shim config (tools/qwen4_vllm_shim) instead of Qwen3VLConfig and (b) uses the
checkpoint's own HF processor (processing_qwen4.Qwen4VLProcessor, trust_remote_code) instead of Qwen3VLProcessor.
Images; video behind QWEN4_VIDEO=1 (phase 2, in progress: positions done, encoder / adapter rows not yet).

The TT plugin forwards each request's processor fields (pixel_values, image_grid_thw) plus the placeholder offsets /
lengths / identifiers to prefill_forward; the adapter runs the encoder on the host (tt/vision_host.py) and computes the
3D positions itself (vision_host.rope_index).
"""

import os
import threading
from collections.abc import Mapping

from transformers.processing_utils import ProcessorMixin
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
VIDEO_PLACEHOLDER = "<|vision_start|><|video_pad|><|vision_end|>"
VIDEO = os.environ.get("QWEN4_VIDEO", "0") == "1"
_TL = threading.local()


def _allow_bare_video_pads(proc):
    """vLLM's Qwen3-VL processor runs the video processor itself and then calls the HF processor on the prompt with the
    bare <|video_pad|> still in it and no videos, to splice its own per-frame expansion in afterwards. The checkpoint's
    Qwen4VLProcessor rejects that call (pads != videos). While a call carries no videos, its video_token_id reads as -1
    (thread-local), so the bare pads pass through unexpanded and uncounted; calls with videos are unchanged."""
    cls = type(proc)
    if cls.__dict__.get("_qwen4_tt_bare_video", False):
        return proc
    orig = cls.__call__

    def vtid(self):
        return -1 if getattr(_TL, "bare", False) else self.__dict__["video_token_id"]

    def call(self, *args, videos=None, **kwargs):
        bare = videos is None or (isinstance(videos, (list, tuple)) and len(videos) == 0)
        prev = getattr(_TL, "bare", False)
        _TL.bare = bare
        try:
            return orig(self, *args, videos=videos, **kwargs)
        finally:
            _TL.bare = prev

    def set_vtid(self, v):  # instances built after the patch (__init__ assigns it)
        self.__dict__["video_token_id"] = v

    cls.video_token_id = property(vtid, set_vtid)
    cls.__call__ = call
    cls._qwen4_tt_bare_video = True
    return proc


class Qwen4TTProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config()

    def get_hf_processor(self, **kwargs: object):
        p = self.ctx.get_hf_processor(ProcessorMixin, **kwargs)
        return _allow_bare_video_pads(p) if VIDEO else p

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None, "video": None if VIDEO else 0}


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
            return VIDEO_PLACEHOLDER if VIDEO else None
        raise ValueError(f"Only image modality is supported (got {modality})")

    cls.get_placeholder_str = get_placeholder_str
    return cls
