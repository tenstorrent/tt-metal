# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.tt_dit.models.transformers import transformer_sd35


@pytest.mark.parametrize(
    "latent_size, rows, cols, cache_subfolder",
    [
        (None, slice(64, 128), slice(64, 128), "transformer"),
        ((128, 128), slice(64, 128), slice(64, 128), "transformer"),
        ((64, 256), slice(80, 112), slice(32, 160), "transformer_64x256"),
        ((256, 64), slice(32, 160), slice(80, 112), "transformer_256x64"),
    ],
)
def test_sd35_pos_embed_crop(monkeypatch, latent_size, rows, cols, cache_subfolder):
    checkpoint = transformer_sd35.SD35Checkpoint.__new__(transformer_sd35.SD35Checkpoint)
    checkpoint._name = "sd35-test"
    checkpoint._config = SimpleNamespace(
        sample_size=128,
        patch_size=2,
        in_channels=16,
        num_layers=0,
        attention_head_dim=32,
        num_attention_heads=1,
        joint_attention_dim=32,
        caption_projection_dim=32,
        pooled_projection_dim=32,
        out_channels=16,
        pos_embed_max_size=192,
        dual_attention_layers=(),
    )
    table = torch.arange(192 * 192, dtype=torch.float32).reshape(1, 192, 192, 1).expand(-1, -1, -1, 32)
    checkpoint._state_dict = {"pos_embed.pos_embed": table.reshape(1, -1, 32)}

    def check_cache_load(*, tt_model, get_torch_state_dict, subfolder, **_):
        state = {"pos_embed": get_torch_state_dict()["pos_embed.pos_embed"]}
        tt_model.pos_embed._prepare_torch_state(state)
        torch.testing.assert_close(state["pos_embed"], table[:, rows, cols, :].reshape(1, 4096, 32))
        assert subfolder == cache_subfolder

    monkeypatch.setattr(transformer_sd35.cache, "load_model", check_cache_load)
    monkeypatch.setattr(ttnn, "init_device_compute_kernel_config", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        transformer_sd35.SD35CombinedTimestepTextProjEmbeddings, "_create_time_proj_factor", lambda *_: None
    )
    device = SimpleNamespace(
        shape=(1, 1),
        arch=lambda: None,
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=1, y=1),
    )
    parallel_config = SimpleNamespace(
        tensor_parallel=SimpleNamespace(factor=1, mesh_axis=None),
        sequence_parallel=SimpleNamespace(mesh_axis=None),
    )
    size_kwargs = {} if latent_size is None else {"latent_size": latent_size}
    checkpoint.build(ccl_manager=SimpleNamespace(mesh_device=device), parallel_config=parallel_config, **size_kwargs)
