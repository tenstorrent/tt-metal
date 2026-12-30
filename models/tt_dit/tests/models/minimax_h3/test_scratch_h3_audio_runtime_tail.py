# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Scratch: the H3 audio decoder at latent lengths between the warmed ones, T-sharded over 4 devices of a
2x4 mesh with the stereo batch on the other axis, as the pipeline shards it on a 4x8 (8 devices there).

Each odd length decodes once at its own padded total (today's path, the reference) and once at the next
warmed length's total with the runtime tail; the two waveforms must be bitwise equal. The second odd length
that maps to the same total must add no program, and the runtime path must leave no DRAM behind.
"""

import os

import pytest
import torch
from safetensors.torch import load_file

import ttnn
from models.tt_dit.models.audio_vae.minimax_h3.convert_minimax_h3_audio import convert_minimax_h3_audio_state_dict
from models.tt_dit.parallel.config import ParallelFactor
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.pipelines.minimax_h3.packing import audio_latent_num_frames
from models.tt_dit.pipelines.minimax_h3.policy import MINIMAX_H3_DURATIONS_S, get_num_frames

from .common import build_audio_decoder, load_config, weights_subdir

_DEVICE_PARAMS = {"fabric_config": ttnn.FabricConfig.FABRIC_1D, "l1_small_size": 32768}


def _dram_bytes(device: ttnn.MeshDevice) -> int:
    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    return view.total_bytes_allocated_per_bank * view.num_banks


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [((2, 4), _DEVICE_PARAMS), ((4, 8), _DEVICE_PARAMS)],
    ids=["2x4", "4x8"],
    indirect=["mesh_device", "device_params"],
)
def test_h3_audio_runtime_tail(mesh_device: ttnn.MeshDevice) -> None:
    weights = weights_subdir("audio_vae")
    if weights is None:
        pytest.skip("MiniMax-H3 audio_vae not found")
    config = load_config(weights)
    ccl = CCLManager(mesh_device=mesh_device, num_links=1, topology=ttnn.Topology.Linear)
    decoder = build_audio_decoder(
        config,
        mesh_device,
        parallel_config=ParallelFactor(factor=tuple(mesh_device.shape)[1], mesh_axis=1),
        ccl_manager=ccl,
        split_mode="kernel",
        pack_bands={5: 2, 6: 4},
        act_mode="fused",
        batch_shard_axis=0,
    )
    decoder.load_torch_state_dict(
        convert_minimax_h3_audio_state_dict(load_file(os.path.join(weights, "diffusion_pytorch_model.safetensors"))),
        strict=False,
    )
    warm = tuple(sorted({audio_latent_num_frames(get_num_frames(d)) for d in MINIMAX_H3_DURATIONS_S}))
    # 235 is 141 frames; 240 maps to the same warmed total (263's). 349 is 209 frames.
    odd = [int(n) for n in os.environ.get("H3_AUDIO_ODD", "235,240,349").split(",")]
    torch.manual_seed(0)
    for n in odd * int(os.environ.get("H3_AUDIO_REPEAT", "1")):
        latents = torch.randn(2, config["latent_channels"], n)
        decoder.warm_latent_lengths = ()
        reference = decoder(latents)
        decoder.warm_latent_lengths = warm
        total = decoder._runtime_total(n)
        e0, d0 = mesh_device.num_program_cache_entries(), _dram_bytes(mesh_device)
        actual = decoder(latents)
        e1, d1 = mesh_device.num_program_cache_entries(), _dram_bytes(mesh_device)
        again = decoder(latents)
        e2, d2 = mesh_device.num_program_cache_entries(), _dram_bytes(mesh_device)
        same = torch.equal(reference, actual) and torch.equal(actual, again)
        delta = (reference.float() - actual.float()).abs()
        where = torch.nonzero(delta.amax(dim=(0, 1)))
        span = f"samples {where.min().item()}..{where.max().item()} of {delta.shape[-1]}" if len(where) else "none"
        print(
            f"AUDIO {n} latents at total {total} (own {n + decoder.decoder.t_pad_for(n)}): bitwise {same} "
            f"(max diff {delta.max().item():g}, differing {span}), "
            f"first {e1 - e0} entries {d1 - d0:+d} bytes, repeat {e2 - e1} entries {d2 - d1:+d} bytes",
            flush=True,
        )
        # The runtime tail at a second, larger total: equal to the first if the tail fix is exact.
        decoder.warm_latent_lengths = tuple(w for w in warm if w + decoder.decoder.t_pad_for(w) > total)
        total2 = decoder._runtime_total(n)
        second = decoder(latents)
        delta2 = (second.float() - actual.float()).abs()
        print(f"AUDIO {n} latents at total {total2} against {total}: max diff {delta2.max().item():g}", flush=True)
