"""Makes ``model_type: qwen4_moe`` loadable by ``AutoConfig`` in every vLLM process.

Why: the pinned vLLM 0.33.0 / vllm-tt-plugin install holds transformers at >=5.16.1,<5.17.0
(plugin docs/vllm-overrides.txt), which has no ``qwen4_moe`` (the checkpoint needs transformers 5.26.0;
5.16.1 only has the unrelated ``qwen4_exp``). Without this, ``vllm serve`` dies in get_config.
The TT adapter reads the fields it needs from the config (no HF modeling code is used), so a plain
PretrainedConfig that keeps every field is enough, as the plugin does for Kolibri-1.

Loaded through the ``vllm.general_plugins`` entry point, so it runs in the API server and in the engine
subprocesses before the config is parsed.
"""


from transformers import AutoConfig, PretrainedConfig


# Module level (importable) so the config pickles across the API server / engine / worker processes.
class Qwen4MoeVisionConfig(PretrainedConfig):
    model_type = "qwen4_moe_vision"


class Qwen4MoeTextConfig(PretrainedConfig):
    model_type = "qwen4_moe_text"


class Qwen4MoeConfig(PretrainedConfig):
    model_type = "qwen4_moe"
    sub_configs = {"text_config": Qwen4MoeTextConfig, "vision_config": Qwen4MoeVisionConfig}

    def __init__(self, text_config=None, vision_config=None, **kwargs):
        if isinstance(text_config, dict):
            text_config = Qwen4MoeTextConfig(**text_config)
        if isinstance(vision_config, dict):
            vision_config = Qwen4MoeVisionConfig(**vision_config)
        self.text_config = text_config if text_config is not None else Qwen4MoeTextConfig()
        self.vision_config = vision_config
        super().__init__(**kwargs)


def register() -> None:
    for name, cls in (
        ("qwen4_moe_vision", Qwen4MoeVisionConfig),
        ("qwen4_moe_text", Qwen4MoeTextConfig),
        ("qwen4_moe", Qwen4MoeConfig),
    ):
        AutoConfig.register(name, cls, exist_ok=True)
    _register_mamba_cache_config()


def _register_mamba_cache_config() -> None:
    """vLLM only switches mamba_cache_mode to 'align' (needed for prefix caching over MambaSpec GDN state) for
    architectures in MODELS_CONFIG_MAP; our custom architecture name is not there, so add it. Not with the GDN state in
    the model (QWEN4_STATE_IN_MODEL, auto when the plugin has no MambaSpec support, e.g. the agentic-models pin): then
    the model is plain attention to vLLM."""
    import importlib.util
    import os

    mode = os.environ.get("QWEN4_STATE_IN_MODEL", "auto")
    if mode == "1" or (mode == "auto" and importlib.util.find_spec("vllm_tt_plugin.mamba_state") is None):
        return
    try:
        from vllm.model_executor.models.config import MODELS_CONFIG_MAP, MambaModelConfig

        MODELS_CONFIG_MAP.setdefault("Qwen4TTForCausalLM", MambaModelConfig)
    except Exception:  # pragma: no cover
        pass
