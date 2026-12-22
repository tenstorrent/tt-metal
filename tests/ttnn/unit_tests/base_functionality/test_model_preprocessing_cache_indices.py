# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from ttnn.model_preprocessing import preprocess_model_parameters


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(4, 4),
            torch.nn.ReLU(),
            torch.nn.Linear(4, 4),
            torch.nn.ReLU(),
            torch.nn.Linear(4, 4),
        )


def test_cached_parameters_keep_sequential_indices(tmp_path):
    model = Model()
    with ttnn.manage_config("enable_model_cache", True), ttnn.manage_config("model_cache_path", tmp_path):
        first = preprocess_model_parameters(model_name="model", version="1", initialize_model=lambda: model)
        cached = preprocess_model_parameters(model_name="model", version="1", initialize_model=lambda: model)

    for index in (0, 2, 4):
        assert torch.equal(ttnn.to_torch(cached.mlp[index].weight), ttnn.to_torch(first.mlp[index].weight))
