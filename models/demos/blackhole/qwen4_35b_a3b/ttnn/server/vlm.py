# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The image-capable vLLM class of the Qwen4 adapter (b8 V1b, D-333; ssinghal/qwen4-serving-vis).

The GLM-5.3-Flash arrangement (models/demos/glm53_flash/tt/generator_vllm.py ``declare_multimodal_class``): a SEPARATE class next to the text-only ``Qwen4MTPForCausalLM`` (without ``SupportsMultiModal`` vLLM leaves
``multimodal_config`` unpopulated, no processor sits in front of the request path and no per-row ``pixel_values`` reaches ``prefill_forward``).  Selected per deployment with
``TT_MODEL_CLASS_OVERRIDES`` (arch ``Qwen4MoeForConditionalGeneration`` -> ``...server.vlm:Qwen4MTPForConditionalGeneration``) or a second ``vllm_metadata.json`` bundle; the text entries keep the text class.
"""
from __future__ import annotations

import os
from collections.abc import Mapping


def _vllm_api():
    """vLLM's multimodal pieces, or None without vLLM (the CPU host tests of python_env)."""
    try:
        from vllm.model_executor.models.interfaces import SupportsMultiModal
        from vllm.model_executor.models.qwen3_vl import (
            Qwen3VLDummyInputsBuilder,
            Qwen3VLMultiModalProcessor,
            Qwen3VLProcessingInfo,
        )
        from vllm.multimodal import MULTIMODAL_REGISTRY
    except ImportError:
        return None
    from types import SimpleNamespace

    class TT_Qwen4ProcessingInfo(Qwen3VLProcessingInfo):
        """Upstream's own ``Qwen4ExpProcessingInfo`` pattern (vllm/models/qwen4_exp/nvidia/model.py:954) for the checkpoint's classes: hf config = the checkpoint's ``Qwen4MoeConfig`` (transformers 5.26.0 has it),
        processor = the checkpoint's remote ``Qwen4VLProcessor`` (the Qwen3VL override pins ``Qwen3VLProcessor``), images and videos per prompt up to the API caps (the context check is the real bound).
        """

        def get_hf_config(self):
            return self.ctx.get_hf_config()

        def get_hf_processor(self, **kwargs):
            return self.ctx.get_hf_processor(**kwargs)

        def get_supported_mm_limits(self) -> Mapping[str, int | None]:
            return {"image": 16, "video": 4}  # launch.MM_LIMITS: the context check (vision.build) is the real bound

    return SimpleNamespace(
        SupportsMultiModal=SupportsMultiModal,
        info=TT_Qwen4ProcessingInfo,
        register=MULTIMODAL_REGISTRY.register_processor(
            Qwen3VLMultiModalProcessor, info=TT_Qwen4ProcessingInfo, dummy_inputs=Qwen3VLDummyInputsBuilder
        ),
    )


def declare_multimodal_class(base, api=None):
    bases = (base,) + ((api.SupportsMultiModal,) if api is not None else ())

    class Qwen4MTPForConditionalGeneration(*bases):
        # D-628: an image prompt is prefilled whole (no multimodal resume).  QWEN4_SPEC_CHUNKED_PREFILL=1 (default OFF) keeps the base class's chunked-prefill capability (itself gated by QWEN4_CHUNKED_PREFILL=1):
        # the plugin sets disable_chunked_mm_input so an image item is scheduled whole, and ``_prefill_chunked`` refuses a media row.
        model_capabilities = {
            **base.model_capabilities,
            **(
                {}
                if os.environ.get("QWEN4_SPEC_CHUNKED_PREFILL", "0") == "1"
                else {"supports_chunked_prefill": False, "prefill_next_token_ids": False}
            ),
        }
        VISION = True  # the adapter's `_build` loads the tower (`QWEN4_VISION_ROOT`; device by default, `QWEN4_VISION_TOWER=host` = the host tower) and hands it to the instance
        supports_multimodal = True
        supports_multimodal_raw_input_only = False
        supports_encoder_tp_data = False
        supports_mm_device_do_normalize = False
        requires_raw_input_tokens = False

        def __init__(self, *args, vllm_config=None, prefix="", **kwargs):
            # vLLM >= 0.30 admits the generate runner only for a class whose __init__ accepts ``vllm_config`` (interfaces_base.is_vllm_model); the plugin builds the adapter through
            # ``initialize_vllm_model`` -> ``cls(model, driver, io, B, context, ...)``, never with these two.  The text class needs the same keyword (finding F1, PLUGIN_INTERFACE.md section 8).
            if not isinstance(
                prefix, str
            ):  # vLLM's ``prefix`` is a str (the module name); the adapter's ``prefix=`` is its PrefixCache: swallowing it built a server with no prefix cache and no admission gate (D-656)
                kwargs["prefix"] = prefix
            super().__init__(*args, **kwargs)

        @classmethod
        def get_placeholder_str(cls, modality: str, i: int) -> str | None:
            if modality.startswith("image"):
                return "<|vision_start|><|image_pad|><|vision_end|>"
            if modality.startswith("video"):
                return "<|vision_start|><|video_pad|><|vision_end|>"
            raise ValueError("Only the image and video modalities are supported")

        def embed_multimodal(self, **kwargs):  # protocol shim: the adapter encodes the items inside prefill_forward
            raise NotImplementedError("TT models encode multimodal items inside prefill_forward")

        def get_language_model(self):  # protocol shim
            raise NotImplementedError("TT models expose no nn.Module language model")

    Qwen4MTPForConditionalGeneration.__qualname__ = Qwen4MTPForConditionalGeneration.__name__
    return api.register(Qwen4MTPForConditionalGeneration) if api is not None else Qwen4MTPForConditionalGeneration


def _declare():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.adapter import Qwen4MTPForCausalLM

    return declare_multimodal_class(Qwen4MTPForCausalLM, _vllm_api())


Qwen4MTPForConditionalGeneration = (
    _declare()
)  # vLLM resolves the registry string "<module>:Qwen4MTPForConditionalGeneration" (also in its inspection subprocess)
