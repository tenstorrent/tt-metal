# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device-profile one eager conv VAE decode on the full 4x8 mesh at 1088x1920/145f (t334).

Production layout: H on mesh axis 0 (4), W on axis 1 (8), Linear CCL with 2 links, the decoder's own 4x8
conv3d blockings, t48 defaults (HALO_ONLY, FOLD_TIME_PAD, EXACT_SHARD), FABRIC_1D_RING as in the 4x8 pipeline.
Weights: $VAE_CKPT (LTX-2.5 conv VAE safetensors, decoder built from its header config) if set, else random init (per-op timing does not depend on them).
Latent: $AB_LATENT (saved 1080p 2.5 latent, 128x19x34x60) if present, else seeded randn. Run under `python -m tracy -p -r`; the decode sits between "start"/"stop" signposts.
"""

import json
import os

import pytest
import torch
from tracy import signpost

import ttnn

NF, H, W = 145, 1088, 1920


def _latent():
    lt, lh, lw = (NF - 1) // 8 + 1, H // 32, W // 32
    path = os.environ.get("AB_LATENT")
    if path and os.path.exists(path):
        lat = torch.load(path, map_location="cpu")
        if isinstance(lat, dict):
            lat = lat["video"]
        print(f"PROF latent {path} {tuple(lat.shape)} {lat.dtype}")
        lat = lat.float()
        if lat.shape[-1] == 128 and lat.ndim <= 3:
            return lat.reshape(1, lt, lh, lw, 128).permute(0, 4, 1, 2, 3)
        return lat.reshape(1, 128, lt, lh, lw)
    print("PROF latent randn seed 0")
    torch.manual_seed(0)
    return torch.randn(1, 128, lt, lh, lw)


def _vae_header_config(path):
    with open(path, "rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    return json.loads(header.get("__metadata__", {}).get("config", "{}")).get("vae", {})


@pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
def test_vae_ltx_prof_4x8(mesh_device, device_params):
    from safetensors.torch import load_file

    from models.tt_dit.models.vae.vae_ltx import LTXVideoDecoder, vae_key_map
    from models.tt_dit.parallel.config import ParallelFactor, VaeHWParallelConfig
    from models.tt_dit.parallel.manager import CCLManager
    from models.tt_dit.tests.models.ltx.test_vae_ltx import (
        _LTX_PROD_DECODER_BLOCKS,
        _diffusers_decoder_state_to_tt,
        _require_diffusers_ltx_vae,
        _TorchLTXVideoDecoder,
    )

    assert tuple(mesh_device.shape) == (4, 8)
    ckpt = os.environ.get("VAE_CKPT")
    cfg = _vae_header_config(ckpt) if ckpt else {}
    blocks = cfg.get("decoder_blocks") or _LTX_PROD_DECODER_BLOCKS
    causal = cfg.get("causal_decoder", False)
    base = cfg.get("decoder_base_channels", 128)
    pc = VaeHWParallelConfig(
        height_parallel=ParallelFactor(factor=4, mesh_axis=0),
        width_parallel=ParallelFactor(factor=8, mesh_axis=1),
    )
    dec = LTXVideoDecoder(
        decoder_blocks=blocks,
        in_channels=128,
        out_channels=3,
        patch_size=4,
        base_channels=base,
        causal=causal,
        num_frames=NF,
        height=H,
        width=W,
        mesh_device=mesh_device,
        parallel_config=pc,
        ccl_manager=CCLManager(mesh_device, topology=ttnn.Topology.Linear, num_links=2),
    )
    if ckpt:
        raw = load_file(ckpt)
        dec.load_torch_state_dict({short: raw[k] for k, short in vae_key_map(raw, "decoder").items()})
        print(f"PROF weights {ckpt} blocks={len(blocks)} causal={causal} base={base}")
    else:
        torch.manual_seed(42)
        tdec = _TorchLTXVideoDecoder(
            decoder_blocks=blocks,
            in_channels=128,
            out_channels=3,
            patch_size=4,
            base_channels=base,
            causal=False,
            spatial_padding_mode="zeros",
            vae_mods=_require_diffusers_ltx_vae(),
        ).eval()
        state = tdec.state_dict()
        state["per_channel_statistics.mean-of-means"] = torch.zeros(128)
        state["per_channel_statistics.std-of-means"] = torch.ones(128)
        dec.load_torch_state_dict(_diffusers_decoder_state_to_tt(state))
        print("PROF weights random init seed 42")
    print(f"PROF exact_shard={dec.exact_shard} halo_only={os.environ.get('LTX_VAE_HALO_ONLY', 'default')}")
    lat = _latent()

    # One decode only: it issues thousands of ops, and a second would overflow the profiler buffer.
    signpost("start")
    out = dec(lat, output_type="yuv")
    ttnn.synchronize_device(mesh_device)
    signpost("stop")
    ttnn.ReadDeviceProfiler(mesh_device)
    print(f"PROF out {getattr(out, 'shape', None)}")
