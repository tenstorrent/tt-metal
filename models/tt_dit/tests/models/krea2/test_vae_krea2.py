# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# Krea-2 VAE decoder on a BH Galaxy (4, 8) mesh against the CPU reference
# (krea-2 autoencoder.py: QwenAutoencoder.decode, i.e. diffusers AutoencoderKLQwenImage in fp32 with
# the latent denormalized as x * std + mean, T = 1).
# The device decoder is the existing Wan 2D VAE decoder (WanVaeDecoder2DAdapter), as the Qwen-Image
# pipeline uses it, loaded from the Krea-2-Turbo repo's vae/ (env KREA2_WEIGHTS). It runs on the
# whole 4x8 mesh: latent height split over mesh axis 1 (8), width over axis 0 (4); bf16 weights and
# activations, conv3d HiFi4 with fp32 accumulation.
# Cases: 1024^2 (latent 128^2) and the production 2048^2 (latent 256^2); random normal latents
# [1, 16, h, w] (the DiT output scale), seed 0. Each prints METRIC and TIMING (device ms per decode,
# traced, after a warm-up; plus end-to-end ms including host transfers).
# Also checks whether the Krea-2-Turbo vae weights equal Qwen/Qwen-Image's (env QWEN_IMAGE_VAE, a
# local copy of Qwen/Qwen-Image's vae/ folder; skipped if unset or missing).
# Env KREA2_VAE_REF_DIR (optional): caches the CPU reference outputs there, so reruns skip them.

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
import torch

import ttnn
from models.tt_dit.models.vae.vae_wan_2d import WanVaeDecoder2DAdapter, _bhwc_mesh_axes
from models.tt_dit.parallel.config import VaeHWParallelConfig
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils import tensor
from models.tt_dit.utils.test import line_params

BAR_BF16 = (0.9999, 0.01)
CASES = [("1024", 1024), ("2048", 2048)]
LATENT_CHANNELS = 16
ITERATIONS = 3


def _metrics(ref: torch.Tensor, out: torch.Tensor) -> tuple[float, float]:
    ref, out = ref.double().flatten(), out.double().flatten()
    pcc = torch.corrcoef(torch.stack([ref, out]))[0, 1].item()
    rmse_std = ((out - ref).pow(2).mean().sqrt() / ref.std()).item()
    return pcc, rmse_std


def _weights_dir() -> str:
    path = os.environ.get("KREA2_WEIGHTS")
    if not path or not Path(path, "vae").is_dir():
        pytest.skip("KREA2_WEIGHTS with a vae/ folder is required")
    return path.rstrip("/")


def _check_vae_weights_equal(krea_dir: str) -> None:
    """Prints whether the Krea-2-Turbo vae tensors equal Qwen/Qwen-Image's."""
    from safetensors import safe_open

    qwen_dir = os.environ.get("QWEN_IMAGE_VAE")
    qwen_file = Path(qwen_dir or "", "vae", "diffusion_pytorch_model.safetensors")
    if not qwen_dir or not qwen_file.is_file():
        print(f"VAE_WEIGHTS_EQUAL skipped: no Qwen-Image vae at {qwen_file}")
        return
    krea_file = Path(krea_dir, "vae", "diffusion_pytorch_model.safetensors")
    with safe_open(krea_file, "pt") as fk, safe_open(qwen_file, "pt") as fq:
        kk, qk = set(fk.keys()), set(fq.keys())
        common = sorted(kk & qk)
        exact = bf16_equal = 0
        max_diff = 0.0
        dtypes = set()
        for key in common:
            a, b = fk.get_tensor(key), fq.get_tensor(key)
            dtypes.add((str(a.dtype), str(b.dtype)))
            if a.shape != b.shape:
                continue
            exact += int(torch.equal(a.float(), b.float()))
            bf16_equal += int(torch.equal(a.bfloat16(), b.bfloat16()))
            max_diff = max(max_diff, (a.float() - b.float()).abs().max().item())
    print(
        f"VAE_WEIGHTS_EQUAL keys_krea={len(kk)} keys_qwen={len(qk)} common={len(common)} "
        f"only_krea={len(kk - qk)} only_qwen={len(qk - kk)} dtypes(krea,qwen)={sorted(dtypes)} "
        f"exact_fp32={exact}/{len(common)} equal_after_bf16_round={bf16_equal}/{len(common)} "
        f"max_abs_diff={max_diff:.3e}"
    )


def _reference_decoder(weights: str):
    """The CPU reference decode: [B, 16, h, w] normalized latent -> [B, 3, 8h, 8w] image, fp32."""
    from models.tt_dit.reference.krea2.autoencoder import QwenAutoencoder

    ae = QwenAutoencoder(path=weights, subfolder="vae").float().eval()
    return ae.decode


def _reference(decode, latents: torch.Tensor, size: int) -> torch.Tensor:
    ref_dir = os.environ.get("KREA2_VAE_REF_DIR")
    cache = Path(ref_dir, f"ref_{size}x{size}_seed0.pt") if ref_dir else None
    if cache is not None and cache.is_file():
        print(f"reference {size}: loaded {cache}")
        return torch.load(cache)
    start = time.perf_counter()
    with torch.no_grad():
        ref = decode(latents)
    print(f"reference {size}: CPU fp32 decode {time.perf_counter() - start:.1f} s ({torch.get_num_threads()} threads)")
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ref, cache)
    return ref


@pytest.mark.timeout(900)
@pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [pytest.param((4, 8), {**line_params, "trace_region_size": 50000000}, id="bh_galaxy_4x8")],
    indirect=True,
)
def test_vae_decoder_krea2(mesh_device: ttnn.MeshDevice) -> None:
    weights = _weights_dir()
    _check_vae_weights_equal(weights)

    ccl_manager = CCLManager(mesh_device, num_links=2, topology=ttnn.Topology.Linear)
    parallel_config = VaeHWParallelConfig.from_axes(mesh_device, h_axis=1, w_axis=0)
    print(f"vae parallel: {parallel_config}")

    start = time.perf_counter()
    tt_vae = WanVaeDecoder2DAdapter(
        checkpoint_name=weights, parallel_config=parallel_config, ccl_manager=ccl_manager, use_torch=False
    )
    print(f"device decoder load {time.perf_counter() - start:.1f} s")
    ref_decode = _reference_decoder(weights)

    results = []
    for case, size in CASES:
        latents = torch.randn(1, LATENT_CHANNELS, size // 8, size // 8, generator=torch.Generator().manual_seed(0))
        ref = _reference(ref_decode, latents, size)

        try:
            latents_bhwc = latents.permute(0, 2, 3, 1)
            out = tt_vae.decode(latents_bhwc, traced=False)
            assert out.shape == ref.shape, f"{tuple(out.shape)} != {tuple(ref.shape)}"
            pcc, rmse_std = _metrics(ref, out)

            # End to end (host latent in, host image out), traced.
            tt_vae.decode(latents_bhwc, traced=True)
            ttnn.synchronize_device(mesh_device)
            t0 = time.perf_counter()
            for _ in range(ITERATIONS):
                out_traced = tt_vae.decode(latents_bhwc, traced=True)
            e2e_ms = (time.perf_counter() - t0) / ITERATIONS * 1e3
            pcc_traced, _ = _metrics(ref, out_traced)

            # Device only: the traced decode on a latent already on the device.
            tt_latents = tensor.from_torch(
                latents_bhwc, device=mesh_device, layout=ttnn.TILE_LAYOUT, mesh_axes=_bhwc_mesh_axes(parallel_config)
            )
            tracer = tt_vae._tracers[size // 8, size // 8]
            tracer(tt_latents, traced=True)
            ttnn.synchronize_device(mesh_device)
            t0 = time.perf_counter()
            for _ in range(ITERATIONS):
                tracer(tt_latents, traced=True)
            ttnn.synchronize_device(mesh_device)
            device_ms = (time.perf_counter() - t0) / ITERATIONS * 1e3
            ok = pcc >= BAR_BF16[0] and rmse_std <= BAR_BF16[1]
            error = ""
        except Exception as e:  # noqa: BLE001 -- the other case must still run
            pcc = rmse_std = pcc_traced = device_ms = e2e_ms = float("nan")
            ok, error = False, repr(e)[:400]

        print(
            f"METRIC case=vae_decode_{case} pcc={pcc:.7f} rmse_std={rmse_std:.5f} bar_pcc={BAR_BF16[0]} "
            f"bar_rmse_std={BAR_BF16[1]} pass={ok} pcc_traced={pcc_traced:.7f}" + (f" error={error}" if error else "")
        )
        print(f"TIMING case=vae_decode_{case} ms={device_ms:.2f} e2e_ms={e2e_ms:.2f}")
        results.append((case, ok))

    failed = [c for c, ok in results if not ok]
    assert not failed, f"failed: {failed}"
