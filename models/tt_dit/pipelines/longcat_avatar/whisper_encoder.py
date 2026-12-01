# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Whisper encoder on device, returning the grouped hidden states LongCat-Video-Avatar conditions on.

The transformer layers are the ttnn Whisper demo's (``models/demos/audio/whisper``), with weights replicated over the
mesh. The two-conv front end runs on host.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers.models.whisper.modeling_whisper import WhisperEncoder
from ttnn.model_preprocessing import preprocess_model_parameters

import ttnn
from models.demos.audio.whisper.tt import ttnn_optimized_functional_whisper as tt_whisper

# hidden_states[0:8], [8:16], [16:24], [24:32] are averaged and hidden_states[32] is kept, as upstream does
WHISPER_GROUP_SIZE = 8


class WhisperGroupedEncoder:
    def __init__(self, encoder: WhisperEncoder, mesh_device: ttnn.MeshDevice) -> None:
        self.encoder = encoder
        self.config = encoder.config
        self.mesh_device = mesh_device
        self.convs = [(c.weight.float(), c.bias.float(), c.stride, c.padding) for c in (encoder.conv1, encoder.conv2)]
        self.parameters = preprocess_model_parameters(
            initialize_model=lambda: encoder,
            convert_to_ttnn=tt_whisper.convert_to_ttnn,
            custom_preprocessor=tt_whisper.create_custom_mesh_preprocessor(ttnn.ReplicateTensorToMesh(mesh_device)),
            prefix="encoder",
            device=mesh_device,
        )

    @torch.no_grad()
    def __call__(self, mel: torch.Tensor) -> torch.Tensor:
        """``mel``: [1, n_mels, 3000] -> [1, 1500, 5, d_model] (group means of the 33 hidden states, then the last)."""
        x = mel.float()
        for weight, bias, stride, padding in self.convs:
            x = F.gelu(F.conv1d(x, weight, bias, stride=stride, padding=padding))
        x = x.transpose(1, 2)
        hidden = ttnn.from_torch(
            x,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )
        hidden = ttnn.unsqueeze(hidden + self.parameters.embed_positions.weight, 1)

        # hidden_states[i] is the input of layer i; the last one is the final layer norm of the last layer's output
        group_sums = []
        layers = self.parameters.layers
        for i, layer in enumerate(layers):
            if i % WHISPER_GROUP_SIZE == 0:
                group_sums.append(ttnn.clone(hidden))
            else:
                group_sums[-1] = ttnn.add(group_sums[-1], hidden, output_tensor=group_sums[-1])
            hidden = tt_whisper.encoder_layer(self.config, hidden, parameters=layer)
        last = ttnn.layer_norm(
            hidden,
            weight=self.parameters.layer_norm.weight,
            bias=self.parameters.layer_norm.bias,
            compute_kernel_config=ttnn.init_device_compute_kernel_config(
                self.mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4
            ),
        )
        groups = [ttnn.multiply(s, 1.0 / WHISPER_GROUP_SIZE) for s in group_sums] + [last]
        groups = [
            ttnn.to_torch(ttnn.get_device_tensors(g)[0]).float().reshape(1, -1, self.config.d_model) for g in groups
        ]
        return torch.stack(groups, dim=2)
