# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Real BF16 embedding and validation head with first, pad and last IDs."""
import os

import torch

import ttnn
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tests.validation_head import ValidationHead
from models.demos.nemochonk_flash_422b_a24b_preview.tt.decoder import FlashEmbedding


@stage_mesh
def test_wide_endpoints(mesh_device, device_params):
    mesh = mesh_device
    ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=[])
    vocab = ref.cfg["vocab_size"]
    embed = FlashEmbedding(mesh, vocab_size=vocab, emb_dim=ref.H, torch_weight=ref.embed_weight(), sp_axis=0, tp_axis=1)
    g = torch.Generator().manual_seed(226)
    ids = torch.randint(0, vocab, (2560,), generator=g, dtype=torch.int32)
    ids.view(4, -1)[:, :3] = torch.tensor([0, 11, vocab - 1])
    device_ids = ttnn.from_torch(
        ids.view(1, 1, -1),
        device=mesh,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(2, None)),
    )
    out = embed.forward(device_ids)
    composer = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3))
    streams = ttnn.to_torch(out, mesh_composer=composer).reshape(2560, 4, 3, -1).transpose(1, 2).reshape(2560, 3, ref.H)
    assert torch.equal(streams, ref.embed_weight()[ids].unsqueeze(1).expand(-1, 3, -1))
    gamma_read, gamma, weight = ref.head_weights()
    sample = torch.linspace(0, vocab - 1, 1024).long()
    head = ValidationHead(mesh, gamma_read, gamma, ref.eps, weight[sample])
    assert head.compute.math_fidelity == ttnn.MathFidelity.HiFi4 and head.compute.fp32_dest_acc_en
    logits = ttnn.to_torch(head(out), mesh_composer=composer).reshape(2560, -1)
    expected = ref.final_norm(streams.reshape(-1, ref.H).float()) @ weight[sample].float().T
    error = ((logits - expected).norm() / expected.norm()).item()
    print("Flash endpoints", error)
    assert logits.dtype == torch.float32 and error <= 0.02
