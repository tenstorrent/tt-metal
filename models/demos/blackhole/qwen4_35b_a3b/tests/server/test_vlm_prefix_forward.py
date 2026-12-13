# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device, no vLLM (D-656): the image-capable class must hand the adapter's ``prefix=`` (the PrefixCache object) to the text class.  vLLM's own ``prefix`` parameter is a str, and the VLM ``__init__`` used to swallow
the keyword: the server booted with no prefix cache and no admission gate while the class-level capabilities still said ``gates_admission`` -> the scheduler's first pass died on ``None.begin_pass`` (image eval window 2026-12-13 06:23Z)."""
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.vlm import declare_multimodal_class


class _Base:
    model_capabilities = {"gates_admission": True}

    def __init__(self, *args, prefix=None, vision=None, **kwargs):
        self.got = dict(args=args, prefix=prefix, vision=vision, kwargs=kwargs)


def test_a_prefix_cache_object_reaches_the_text_class():
    cls = declare_multimodal_class(_Base)
    cache = object()
    inst = cls("model", "driver", prefix=cache, vision="v")
    assert inst.got["prefix"] is cache and inst.got["vision"] == "v" and inst.got["args"] == ("model", "driver")


def test_vllms_string_prefix_is_not_forwarded_and_vllm_config_is_dropped():
    cls = declare_multimodal_class(_Base)
    inst = cls("model", vllm_config=object(), prefix="model.language_model")
    assert inst.got["prefix"] is None and "vllm_config" not in inst.got["kwargs"]
