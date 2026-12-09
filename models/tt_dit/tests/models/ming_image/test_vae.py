# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image VAE decoder (AutoencoderKLQwenImage, RGBA) on a 4x8 Blackhole Galaxy vs the CPU reference.

The reference decodes come from reference/ming_vae_reference.py (fp32, ref_venv) in <run root>/reference/cpu-vae
(or MING_VAE_REF): a real RGBA image encoded with the reference encoder ("image") and a unit-normal latent
("randn"), both as scaled latents [1, 16, n, n] as the scheduler hands them to the VAE. Bars: PCC >= 0.9999 and
RMSE/std <= 1% on the decoded image (all 4 channels); per channel and the alpha channel are logged.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.vae.vae_ming_image import MingVaeDecoderAdapter
from models.tt_dit.parallel.config import VaeHWParallelConfig
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.utils import tensor
from models.tt_dit.utils.test import line_params_req_exact_devices

PCC_BAR = 0.9999
RRMSE_BAR = 0.01
NUM_LINKS = 2
WARM_ITERS = 2


def _weights() -> Path:
    w = os.environ.get("MING_WEIGHTS")
    if not w:
        pytest.skip("MING_WEIGHTS not set")
    return Path(w)


def _ref_dir() -> Path:
    d = os.environ.get("MING_VAE_REF")
    return Path(d) if d else _weights().parents[1] / "reference" / "cpu-vae"


def _metrics(ref: torch.Tensor, out: torch.Tensor) -> tuple[float, float]:
    a = ref.detach().flatten().to(torch.float64)
    b = out.detach().flatten().to(torch.float64)
    if not torch.isfinite(b).all():
        return float("nan"), float("nan")
    a0, b0 = a - a.mean(), b - b.mean()
    pcc = (a0 @ b0 / (a0.norm() * b0.norm())).item()
    rrmse = ((a - b).pow(2).mean().sqrt() / a.std()).item()
    return pcc, rrmse


def _sync_time(fn, device) -> tuple[float, object]:
    ttnn.synchronize_device(device)
    t0 = time.perf_counter()
    out = fn()
    ttnn.synchronize_device(device)
    return time.perf_counter() - t0, out


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize(
    "device_params", [{**line_params_req_exact_devices, "trace_region_size": 100_000_000}], indirect=True
)
@pytest.mark.parametrize("latent_size", [256, 128], ids=["2048px", "1024px"])
def test_vae_decoder(mesh_device: ttnn.MeshDevice, latent_size: int) -> None:
    ref_dir = _ref_dir()
    manifest_path = ref_dir / "manifest.json"
    assert manifest_path.exists(), f"no CPU reference at {ref_dir} (run reference/ming_vae_reference.py)"
    manifest = json.loads(manifest_path.read_text())
    files = {e["name"] for e in manifest["entries"]}
    cases = [c for c in ("image", "randn") if f"{c}_{latent_size}_image" in files]
    assert cases, f"no reference decodes for latent size {latent_size} in {ref_dir}"

    # The Qwen-Image pipeline's VAE layout on 4x8: H over mesh axis 1 (8), W over mesh axis 0 (4).
    parallel_config = VaeHWParallelConfig.from_axes(mesh_device, h_axis=1, w_axis=0)
    ccl_manager = CCLManager(mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Linear)

    t0 = time.time()
    vae = MingVaeDecoderAdapter(
        vae_dir=_weights() / "vae", parallel_config=parallel_config, ccl_manager=ccl_manager
    )
    logger.info(f"VAE decoder built and loaded in {time.time() - t0:.1f}s")

    failed = []
    for case in cases:
        latents = torch.load(ref_dir / f"{case}_{latent_size}_latents.pt").float()
        ref = torch.load(ref_dir / f"{case}_{latent_size}_image.pt").float()
        tag = f"{case}_{latent_size}"

        # mid-block output (info): latent-resolution check of conv_in + mid block, incl. the attention
        mid_name = f"{case}_{latent_size}_mid"
        if mid_name in files:
            dec = vae._decoder
            z = tensor.from_torch(
                (latents / vae.scaling_factor + vae.shift_factor).permute(0, 2, 3, 1),
                device=mesh_device,
                mesh_axes=vae.latents_mesh_axes,
            )
            m = dec.mid_block.forward(dec.conv_in.forward(dec.post_quant_conv.forward(z)))
            m = tensor.to_torch(m, mesh_axes=vae.latents_mesh_axes).float().permute(0, 3, 1, 2)
            ref_mid = torch.load(ref_dir / f"{mid_name}.pt").float()
            p, r = _metrics(ref_mid, m)
            logger.info(f"RESULT|vae|{tag}|mid_block|shape={list(ref_mid.shape)}|pcc={p:.6f}|rrmse={r * 100:.3f}%|INFO")

        t_first = time.time()
        out = vae.decode(latents, traced=False)
        logger.info(f"{tag}: first decode (compile) {time.time() - t_first:.1f}s")
        assert out.shape == ref.shape, f"{out.shape} != {ref.shape}"

        p, r = _metrics(ref, out)
        ok = p >= PCC_BAR and r <= RRMSE_BAR
        logger.info(
            f"RESULT|vae|{tag}|image_all|shape={list(ref.shape)}|pcc={p:.6f}|rrmse={r * 100:.3f}%|"
            f"bars=pcc>={PCC_BAR},rrmse<={RRMSE_BAR * 100:.1f}%|{'PASS' if ok else 'FAIL'}"
        )
        if not ok:
            failed.append(f"{tag}: pcc={p:.6f} rrmse={r * 100:.3f}%")
        for i, ch in enumerate("RGBA"[: ref.shape[1]]):
            pc, rc = _metrics(ref[:, i], out[:, i])
            mx = (ref[:, i] - out[:, i]).abs().max().item()
            logger.info(f"RESULT|vae|{tag}|channel_{ch}|pcc={pc:.6f}|rrmse={rc * 100:.3f}%|max_abs={mx:.4f}|INFO")
        u8 = lambda x: ((x / 2 + 0.5).clamp(0, 1) * 255).round()  # noqa: E731
        diff8 = (u8(ref) - u8(out)).abs()
        logger.info(
            f"RESULT|vae|{tag}|uint8|mean_abs={diff8.mean().item():.4f}|max_abs={diff8.max().item():.0f}|"
            f"frac_diff_gt1={(diff8 > 1).float().mean().item():.5f}|INFO"
        )
        floor = manifest.get("floor_bf16_vs_fp32", {}).get(tag)
        if floor:
            logger.info(f"RESULT|vae|{tag}|floor_torch_bf16_vs_fp32|{json.dumps(floor)}|INFO")

    # Warm device time of the decode (device in -> device out), untraced then traced. After the trace is captured
    # the Tracer refuses untraced calls, so this comes after every accuracy check.
    case = cases[0]
    tag = f"{case}_{latent_size}"
    latents = torch.load(ref_dir / f"{case}_{latent_size}_latents.pt").float()
    ref = torch.load(ref_dir / f"{case}_{latent_size}_image.pt").float()
    tt_latents = tensor.from_torch(
        latents.permute(0, 2, 3, 1), device=mesh_device, dtype=ttnn.float32, mesh_axes=vae.latents_mesh_axes
    )
    times = [_sync_time(lambda: vae.decode_device(tt_latents, traced=False), mesh_device)[0] for _ in range(WARM_ITERS)]
    logger.info(f"RESULT|vae|{tag}|device_time_untraced_s={min(times):.4f}|all={[round(t, 4) for t in times]}|INFO")
    t_e2e, _ = _sync_time(lambda: vae.decode(latents, traced=False), mesh_device)
    logger.info(f"RESULT|vae|{tag}|end_to_end_untraced_s={t_e2e:.4f} (host latents in, torch image out)|INFO")
    try:
        t_cap, _ = _sync_time(lambda: vae.decode_device(tt_latents, traced=True), mesh_device)
        times = [_sync_time(lambda: vae.decode_device(tt_latents, traced=True), mesh_device)[0] for _ in range(WARM_ITERS)]
        logger.info(
            f"RESULT|vae|{tag}|device_time_traced_s={min(times):.4f}|capture_s={t_cap:.2f}|"
            f"all={[round(t, 4) for t in times]}|INFO"
        )
        p2, r2 = _metrics(ref, vae.decode(latents, traced=True))
        logger.info(f"RESULT|vae|{tag}|image_all_traced|pcc={p2:.6f}|rrmse={r2 * 100:.3f}%|INFO")
    except Exception as e:  # noqa: BLE001
        logger.warning(f"RESULT|vae|{tag}|traced run failed: {str(e).splitlines()[0][:300]}|INFO")

    assert not failed, "; ".join(failed)
