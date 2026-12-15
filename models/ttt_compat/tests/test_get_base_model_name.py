# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from models.ttt_compat.tt.common import get_base_model_name


def test_meta_llama_instruct_maps_to_llama_base():
    assert (
        get_base_model_name("unsloth/Meta-Llama-3.1-8B-Instruct")
        == "Llama-3.1-8B"
    )
    assert get_base_model_name("Meta-Llama-3.1-8B-Instruct") == "Llama-3.1-8B"


def test_llama_base_unchanged():
    assert get_base_model_name("Llama-3.1-8B-Instruct") == "Llama-3.1-8B"
