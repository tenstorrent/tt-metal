# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""AutoConfig shim for Qwen3.8-Flash-Next (model_type qwen4_exp).

Released transformers (5.12.x) does not know qwen4_exp; the official classes live only on transformers
main (models/qwen4_exp). The text config is a superset of Qwen3.5-MoE (same GDN/attention/MoE fields plus
hc_*, ngram_*/ple_*, indexer_*, output_gate_type), so the shim subclasses the Qwen3.5-MoE configs; unknown
fields are kept as plain attributes. Only the config is shimmed: weights are read straight from safetensors
(qwen38_flash_next/tt/weight_mapping.load_qwen4_exp_state_dict), never through an HF model class.
"""
from transformers import AutoConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.models.qwen3_5_moe import Qwen3_5MoeConfig, Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeVisionConfig

QWEN4_EXP_MODEL_TYPES = ("qwen4_exp", "qwen4_exp_text")


class Qwen4ExpTextConfig(Qwen3_5MoeTextConfig):
    model_type = "qwen4_exp_text"

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        # Defaults of the official Qwen4ExpTextConfig that the checkpoint leaves out (seed feeds the n-gram hash).
        for name, default in (("seed", 1234), ("norm_topk_prob", True)):
            if getattr(self, name, None) is None:
                setattr(self, name, default)
        # The checkpoint tags its indexer (QSA) layers "full_attention"; the official config renames them. Done after
        # super(), whose Qwen3.5 checks only accept "full_attention".
        self.layer_types = ["indexed_attention" if t == "full_attention" else t for t in self.layer_types]


class Qwen4ExpConfig(Qwen3_5MoeConfig):
    model_type = "qwen4_exp"
    sub_configs = {"vision_config": Qwen3_5MoeVisionConfig, "text_config": Qwen4ExpTextConfig}

    def __post_init__(self, **kwargs):
        # The checkpoint tags its vision_config with the composite model_type; the vision tower is Qwen3.5's.
        if isinstance(self.vision_config, dict) and self.vision_config.get("model_type") == "qwen4_exp":
            self.vision_config = {**self.vision_config, "model_type": Qwen3_5MoeVisionConfig.model_type}
        super().__post_init__(**kwargs)


def register_qwen4_exp_config():
    """Register the shim unless transformers already ships qwen4_exp (then the official classes win)."""
    if "qwen4_exp" in CONFIG_MAPPING:
        return
    AutoConfig.register("qwen4_exp_text", Qwen4ExpTextConfig)
    AutoConfig.register("qwen4_exp", Qwen4ExpConfig)
