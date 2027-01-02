# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from models.ttt_compat.tt.model_config import ModelOptimizations, PrecisionSetting, TensorGroup


def test_krikri_accuracy_uses_the_llama3_settings():
    krikri = ModelOptimizations.accuracy("Llama-Krikri-8B-Base")
    llama = ModelOptimizations.accuracy("Llama-3.1-8B")
    assert krikri.tensor_dtype_settings == llama.tensor_dtype_settings
    assert krikri.op_fidelity_settings == llama.op_fidelity_settings
    assert krikri.tensor_dtype_settings[TensorGroup.KV_CACHE] == PrecisionSetting.BFP8


def test_gemma3_accuracy_keeps_activations_in_bf16():
    for name in ("gemma-3-1b-it", "gemma-3-4b-it", "medgemma-4b-it", "medgemma-27b-it"):
        conf = ModelOptimizations.accuracy(name)
        assert conf.tensor_dtype_settings[TensorGroup.ACTIVATION] == PrecisionSetting.BF16, name
        assert conf.tensor_dtype_settings[TensorGroup.WQKV] == PrecisionSetting.BF16, name
    for name in ("Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct"):
        assert ModelOptimizations.accuracy(name).tensor_dtype_settings[TensorGroup.ACTIVATION] is None, name
