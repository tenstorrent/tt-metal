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


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [{**line_params_req_exact_devices}], indirect=True)
def test_vae_blocking_exact(mesh_device: ttnn.MeshDevice, monkeypatch) -> None:
    """The swept ("bh", 8, 4) conv3d blockings decode bit-identically to the blockings used before them (the same
    C_in_block, only the output tiling differs), at 2048 and 1024 px, with timings of both (info)."""
    from models.tt_dit.utils import conv3d

    parallel_config = VaeHWParallelConfig.from_axes(mesh_device, h_axis=1, w_axis=0)
    ccl_manager = CCLManager(mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Linear)
    make = lambda: MingVaeDecoderAdapter(  # noqa: E731
        vae_dir=_weights() / "vae", parallel_config=parallel_config, ccl_manager=ccl_manager
    )
    new = make()
    swept = {k: v for k, v in conv3d._SPLIT_BLOCKINGS.items() if k[:3] == ("bh", 8, 4)}
    assert swept, "no ('bh', 8, 4) blockings registered"
    monkeypatch.setattr(conv3d, "_SPLIT_BLOCKINGS", {k: v for k, v in conv3d._SPLIT_BLOCKINGS.items() if k not in swept})
    old = make()

    for n in (256, 128):
        latents = torch.randn(1, 16, n, n, generator=torch.manual_seed(n))
        outs, times = {}, {}
        for name, vae in (("old", old), ("new", new)):
            vae.decode(latents)
            times[name], outs[name] = _sync_time(lambda vae=vae: vae.decode(latents), mesh_device)
        same = torch.equal(outs["old"], outs["new"])
        ndiff = int((outs["old"] != outs["new"]).sum())
        logger.info(
            f"RESULT|vae|blocking_exact_{8 * n}px|identical={same}|differing={ndiff}|"
            f"decode_old_s={times['old']:.4f}|decode_new_s={times['new']:.4f}|{'PASS' if same else 'FAIL'}"
        )
        assert same, f"{8 * n}px: {ndiff} elements differ"


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [{**line_params_req_exact_devices}], indirect=True)
def test_vae_breakdown(mesh_device: ttnn.MeshDevice) -> None:
    """Warm time of each part of the 2048x2048 decode (synchronised, median of 3; info only), in the pipeline's
    layout: `BREAKDOWN <part>: <ms>` lines. With MING_PROFILE=1 (under Tracy) also one signposted window of the
    whole decode."""
    from models.tt_dit.models.vae.vae import VaeConv2d

    parallel_config = VaeHWParallelConfig.from_axes(mesh_device, h_axis=1, w_axis=0)
    ccl_manager = CCLManager(mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Linear)
    vae = MingVaeDecoderAdapter(vae_dir=_weights() / "vae", parallel_config=parallel_config, ccl_manager=ccl_manager)
    dec = vae._decoder
    latents = torch.randn(1, 16, 256, 256, generator=torch.manual_seed(0))
    axes = vae.latents_mesh_axes
    tt_latents = tensor.from_torch(latents.permute(0, 2, 3, 1), device=mesh_device, dtype=ttnn.float32, mesh_axes=axes)

    def timed(name, fn, reps=3):
        fn()
        ts = []
        for _ in range(reps):
            dt, out = _sync_time(fn, mesh_device)
            ts.append(dt)
        ts.sort()
        logger.info(f"BREAKDOWN {name}: {ts[len(ts) // 2] * 1000:.2f} ms")
        return out

    image = timed("whole decode_device (untraced)", lambda: vae.decode_device(tt_latents))
    host = timed("download to_torch", lambda: tensor.to_torch(image))
    out = timed("whole decode (upload, decode, download, reshape)", lambda: vae.decode(latents))
    pil_ref = timed("host postprocess (to PIL)", lambda: MingVaeDecoderAdapter.postprocess(out))
    pil_new = timed("decode_pil (upload, decode, download, table lookup, PIL)", lambda: vae.decode_pil(latents))
    import numpy as np

    ref_px, new_px = np.asarray(pil_ref[0]), np.asarray(pil_new[0])
    logger.info(f"decode_pil vs decode+postprocess: {ref_px.shape} differing pixels {int((ref_px != new_px).sum())}")
    assert ref_px.shape == new_px.shape and (ref_px == new_px).all()
    del host

    z = timed("unscale + post_quant_conv + conv_in", lambda: dec.conv_in.forward(dec.post_quant_conv.forward(
        ttnn.typecast(ttnn.multiply(tt_latents, 1.0 / vae.scaling_factor), ttnn.bfloat16))))
    z = timed("mid resnet0", lambda: dec.mid_block.resnets[0].forward(z))
    z = timed("mid attention", lambda: dec.mid_block.attentions[0].forward(z))
    z = timed("mid resnet1", lambda: dec.mid_block.resnets[1].forward(z))
    for i, block in enumerate(dec.up_blocks):
        for j, r in enumerate(block.resnets):
            zin = z
            z = timed(f"up{i} resnet{j} {list(zin.shape)}", lambda r=r, zin=zin: r.forward(zin))
            if j == 0:
                h1 = timed(f"up{i} resnet0 norm1+silu", lambda r=r, zin=zin: r.norm1.forward(zin))
                conv: VaeConv2d = r.conv1
                rm = timed(f"up{i} resnet0 conv1 to_layout RM", lambda h1=h1: ttnn.to_layout(h1, ttnn.ROW_MAJOR_LAYOUT))
                timed(f"up{i} resnet0 conv1 (all: halo, conv3d, tilize)", lambda conv=conv, h1=h1: conv.forward(h1))
                timed(f"up{i} resnet0 conv1 given RM input", lambda conv=conv, rm=rm: conv.forward(rm))
        if block.upsampler is not None:
            zin = z
            z = timed(f"up{i} upsampler {list(zin.shape)}", lambda u=block.upsampler, zin=zin: u.forward(zin))
            timed(f"up{i} upsample only", lambda zin=zin: tensor.upsample(zin, scale_factor=2))
    zin = z
    z = timed(f"norm_out+silu {list(zin.shape)}", lambda: dec.conv_norm_out.forward(zin))
    z = timed("conv_out", lambda: dec.conv_out.forward(z))
    z = timed("clamp", lambda: ttnn.clamp(z, min=-1.0, max=1.0))
    z = timed("to_layout RM", lambda: ttnn.to_layout(z, ttnn.ROW_MAJOR_LAYOUT))
    b, hh, ww, c = z.shape
    z = ttnn.reshape(z, [b, hh, ww * c])
    ctx = dec._ctx
    z = timed("all_gather H", lambda: ctx.ccl_manager.all_gather(z, dim=1, mesh_axis=ctx.h_mesh_axis, use_hyperparams=True))
    z = timed("all_gather W", lambda: ctx.ccl_manager.all_gather(z, dim=2, mesh_axis=ctx.w_mesh_axis, use_hyperparams=True))

    if os.environ.get("MING_PROFILE", "0") == "1":
        from tracy import signpost

        ttnn.ReadDeviceProfiler(mesh_device)
        signpost("vae_decode_start")
        vae.decode_device(tt_latents)
        ttnn.synchronize_device(mesh_device)
        signpost("vae_decode_stop")
        ttnn.ReadDeviceProfiler(mesh_device)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [{**line_params_req_exact_devices}], indirect=True)
@pytest.mark.parametrize("case", ["randn"])
@pytest.mark.parametrize("accurate", [False, True], ids=["default_cfg", "accurate_cfg"])
def test_vae_block_errors(mesh_device: ttnn.MeshDevice, case: str, accurate: bool) -> None:
    """Error attribution (info only): each decoder block on device vs the same block in torch fp32 and torch bf16,
    fed the same input (the torch fp32 activations at latent 128), so the per-block error is isolated."""
    import copy

    from diffusers import AutoencoderKLQwenImage

    latent_size = 128
    ref_dir = _ref_dir()
    latents = torch.load(ref_dir / f"{case}_{latent_size}_latents.pt").float()

    parallel_config = VaeHWParallelConfig.from_axes(mesh_device, h_axis=1, w_axis=0)
    ccl_manager = CCLManager(mesh_device, num_links=NUM_LINKS, topology=ttnn.Topology.Linear)
    vae = MingVaeDecoderAdapter(
        vae_dir=_weights() / "vae", parallel_config=parallel_config, ccl_manager=ccl_manager, accurate=accurate
    )
    dec = vae._decoder
    case = f"{case}_acc{int(accurate)}"
    axes = vae.latents_mesh_axes

    tvae = AutoencoderKLQwenImage.from_pretrained(str(_weights() / "vae"), torch_dtype=torch.float32).eval()
    tdec = tvae.decoder

    blocks = [("mid.resnet0", tdec.mid_block.resnets[0], [dec.mid_block.resnets[0]]),
              ("mid.attention", tdec.mid_block.attentions[0], [dec.mid_block.attentions[0]]),
              ("mid.resnet1", tdec.mid_block.resnets[1], [dec.mid_block.resnets[1]])]  # fmt: skip
    for i, (tb, db) in enumerate(zip(tdec.up_blocks, dec.up_blocks)):
        for j, (tr, dr) in enumerate(zip(tb.resnets, db.resnets)):
            blocks.append((f"up{i}.resnet{j}", tr, [dr]))
        if tb.upsamplers is not None:
            blocks.append((f"up{i}.upsampler", tb.upsamplers[0], [db.upsampler]))

    acts = {}
    hooks = [m.register_forward_hook(lambda mod, a, o, n=n: acts.__setitem__(n, (a[0].detach(), o.detach())))
             for n, m, _ in blocks]  # fmt: skip
    hooks.append(tdec.conv_in.register_forward_hook(lambda mod, a, o: acts.__setitem__("conv_in", (None, o.detach()))))
    hooks.append(tdec.norm_out.register_forward_hook(lambda mod, a, o: acts.__setitem__("head_in", a[0].detach())))
    hooks.append(tdec.conv_out.register_forward_hook(lambda mod, a, o: acts.__setitem__("head_out", o.detach())))
    with torch.no_grad():
        z = (latents / vae.scaling_factor).unsqueeze(2)
        tvae.decode(z)
        z = tvae.post_quant_conv(z)
    for h in hooks:
        h.remove()

    def to_dev(x5):  # [1, C, 1, H, W] -> sharded [1, H, W, C] bf16
        return tensor.from_torch(x5[:, :, 0].permute(0, 2, 3, 1), device=mesh_device, mesh_axes=axes)

    def from_dev(t):
        return tensor.to_torch(t, mesh_axes=axes).float().permute(0, 3, 1, 2)

    # conv_in (incl. post_quant_conv) on the unscaled latent
    zin = tensor.from_torch((latents / vae.scaling_factor).permute(0, 2, 3, 1), device=mesh_device, mesh_axes=axes)
    out = from_dev(dec.conv_in.forward(dec.post_quant_conv.forward(zin)))
    p, r = _metrics(acts["conv_in"][1][:, :, 0], out)
    logger.info(f"RESULT|vae_blocks|{case}|conv_in|pcc={p:.6f}|rrmse={r * 100:.3f}%|INFO")

    for name, tmod, dmods in blocks:
        x, y = acts[name]
        y = y[:, :, 0]
        t = to_dev(x)
        for m in dmods:
            t = m.forward(t)
        out = from_dev(t)
        with torch.no_grad():
            m16 = copy.deepcopy(tmod).to(torch.bfloat16)
            y16 = m16(x.to(torch.bfloat16)).float()[:, :, 0]
        p, r = _metrics(y, out)
        p16, r16 = _metrics(y, y16)
        # error of the block's residual branch only (output - input), where shapes match
        branch = ""
        if x.shape == acts[name][1].shape:
            pb, rb = _metrics(y - x[:, :, 0], out - x[:, :, 0].to(torch.bfloat16).float())
            pb16, rb16 = _metrics(y - x[:, :, 0], y16 - x[:, :, 0].to(torch.bfloat16).float())
            branch = f"|branch_rrmse={rb * 100:.3f}%|branch_bf16_rrmse={rb16 * 100:.3f}%"
        logger.info(
            f"RESULT|vae_blocks|{case}|{name}|shape={list(y.shape)}|pcc={p:.6f}|rrmse={r * 100:.3f}%|"
            f"torch_bf16_rrmse={r16 * 100:.3f}%{branch}|INFO"
        )

    # head: norm_out + silu + conv_out (before the clamp)
    x, y = acts["head_in"], acts["head_out"][:, :, 0]
    out = from_dev(dec.conv_out.forward(dec.conv_norm_out.forward(to_dev(x))))
    with torch.no_grad():
        x16 = x.to(torch.bfloat16)
        h16 = copy.deepcopy(tdec.norm_out).to(torch.bfloat16)(x16)
        y16 = copy.deepcopy(tdec.conv_out).to(torch.bfloat16)(torch.nn.functional.silu(h16)).float()[:, :, 0]
    p, r = _metrics(y, out)
    _, r16 = _metrics(y, y16)
    logger.info(f"RESULT|vae_blocks|{case}|head|pcc={p:.6f}|rrmse={r * 100:.3f}%|torch_bf16_rrmse={r16 * 100:.3f}%|INFO")
