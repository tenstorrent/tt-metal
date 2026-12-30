# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Vision tower (TtVisionTower) vs HF Glm5NextVisionModel with the real ``model.visual.*`` weights (tests 1 and 2) or
synthetic ones (test 3). Tests 1 and 2 run on GLM-5.3-Flash's checkpoint (id ``flash_ckpt``) and, with $GLM54_HF_MODEL,
on GLM-5.4's (id ``glm54``): Flash's tower projecting to 6144 without the SwiGLU clamp. ``-k "not flash_ckpt"`` leaves
out Flash's checkpoint, as CI does.

    TT_VISIBLE_DEVICES=4 pytest models/demos/glm53_flash/tests/test_vision.py -s

Reference: ``Glm5NextVisionModel`` built from the checkpoint config, run in fp32 on the CPU over the
``Glm5NextImageProcessor`` output of four deterministic synthetic 448x448 images; ``get_image_features``
is ``visual(pixel_values, grid_thw).pooler_output`` split by ``grid.prod(-1) // merge**2`` (= 256 tokens
per image), reproduced here without instantiating the language model.

Images and bars. The tower is chaotic on smooth images: for the plain RGB gradient the fp32 HF model
itself moves to PCC 0.96 under 1e-3 pixel noise and HF run in bf16 scores 0.86 against HF fp32, so no
bf16-weight implementation can meet 0.995 there. The hard bar (PCC >= 0.995 per image) is therefore
applied to the three textured images (seeded noise, textured shapes, stripes), whose fp32 model is
stable (>= 0.9993 under 1e-3 noise) and whose HF-bf16 floor is ~0.998; the gradient image stays in
the set as the documented ill-conditioned case with a relative bar: TT must be at least as close to
HF fp32 as HF's own bf16 run is, minus a margin.

Tests: (1) patch embed, every block on the HF block input (real activations) and the post-norm +
downsample + merger tail; (2) the full tower on device vs the HF per-image features, parametrized
over the weight dtype (bf16 default, bfp8_b option) and the mesh (1x1; 8x4 on a Galaxy: ``-k 8x4``), and
with bf16 weights the traced tower (``multimodal.TowerTraces``: one replay per patch bucket, one image per
chip) bit-exact against the eager per-image calls; (3) the tower with a 6144 output (GLM-5.4's hidden size) on
synthetic weights and patches vs HF with the same config and weights (no checkpoint); (4) GLM-5.4's fast SDPA on
large images vs HF and vs the default tower ($GLM54_HF_MODEL).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image, ImageDraw

import ttnn
from models.demos.glm53_flash.reference.checkpoint import default_snapshot_dir
from models.demos.glm53_flash.tests.utils import pcc
from models.demos.glm53_flash.tt.vision import (
    GLM53VisionConfig,
    TtVisionTower,
    load_vision_weights,
    synthetic_vision_weights,
)

PCC_BAR = 0.995
# bfp8_b weights are an option, not the default: measured 0.9944 / 0.9968 / 0.9962 on the three textured
# images (bf16 weights: 0.9968 / 0.9982 / 0.9975) with Flash's checkpoint, 0.9948 / 0.9977 / 0.9970 (bf16:
# 0.9961 / 0.9985 / 0.9981) with GLM-5.4's, i.e. they miss the 0.995 bar on the noise image.
BFP8_BAR = 0.99
CHAOTIC_MARGIN = 0.03  # gradient image: TT vs fp32 >= (HF-bf16 vs fp32) - margin
IMAGE_NAMES = ("noise", "textured_shapes", "stripes", "gradient")
HARD_BAR_IMAGES = ("noise", "textured_shapes", "stripes")
# the stack encoder's L1-bounded tower (DeviceVisionEncoder's tower_kw: explicit matmul configs within 512 KiB of
# CBs per core, a 32-row SDPA q chunk, the SwiGLU gate / up as two weights)
SERVED_TOWER_KW = dict(mm_l1_budget=512 * 1024, sdpa_chunks=(32, 1024), split_swiglu=True)
GLM54_ENV = "GLM54_HF_MODEL"  # GLM-5.4's checkpoint directory


def synthetic_images(size: int = 448) -> dict[str, Image.Image]:
    """Deterministic test images (seeded): uniform noise, flat shapes with grain, sinusoidal stripes
    with grain, and the plain RGB gradient (the ill-conditioned case)."""
    y, x = np.mgrid[0:size, 0:size]
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    shapes = Image.new("RGB", (size, size), (240, 240, 240))
    d = ImageDraw.Draw(shapes)
    d.ellipse((60, 60, 220, 220), fill=(200, 30, 30))
    d.rectangle((250, 80, 420, 300), fill=(30, 60, 200))
    d.polygon([(100, 400), (300, 260), (400, 420)], fill=(20, 160, 60))
    textured = np.clip(np.asarray(shapes, dtype=np.float32) + rng.normal(0, 18, (size, size, 3)), 0, 255)
    a = 128 + 100 * np.sin(x / 7.0) * np.cos(y / 11.0)
    stripes = np.stack([a, np.roll(a, 60, 0), np.roll(a, 120, 1)], -1) + rng.normal(0, 10, (size, size, 3))
    grad = np.stack([x * 255 // (size - 1), y * 255 // (size - 1), (x + y) * 255 // (2 * size - 2)], -1)
    return {
        "noise": Image.fromarray(noise),
        "textured_shapes": Image.fromarray(textured.astype(np.uint8)),
        "stripes": Image.fromarray(np.clip(stripes, 0, 255).astype(np.uint8)),
        "gradient": Image.fromarray(grad.astype(np.uint8)),
    }


def build_hf_vision(vcfg, weights, dtype=torch.float32):
    """``Glm5NextVisionModel`` of vision config ``vcfg`` from the raw tower weights (non-persistent rope buffer
    recomputed)."""
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextVisionModel, Glm5NextVisionRotaryEmbedding

    vcfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        hf = Glm5NextVisionModel(vcfg)
    hf = hf.to_empty(device="cpu")
    missing, unexpected = hf.load_state_dict(weights, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    rot = hf.rotary_pos_emb
    if hasattr(Glm5NextVisionRotaryEmbedding, "compute_axial_rope_parameters"):
        inv_freq, _ = Glm5NextVisionRotaryEmbedding.compute_axial_rope_parameters(vcfg)
        rot.original_inv_freq = inv_freq.clone()
    else:  # transformers 5.16: the module's own dim / theta (the meta init left the buffer unset)
        inv_freq = 1.0 / (rot.theta ** (torch.arange(0, rot.dim, 2, dtype=torch.float) / rot.dim))
    rot.inv_freq = inv_freq.clone()
    return hf.to(dtype).eval()


def hf_vision_config(snapshot: Path):
    """The checkpoint's vision config as Glm5Next's. GLM-5.4's tower (``glm_loop_vision``, not in this transformers)
    is Glm5Next's that clamps only at a positive ``swiglu_limit``, as HF's GlmLoop does: otherwise an infinite limit."""
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextVisionConfig

    v = json.loads((snapshot / "config.json").read_text())["vision_config"]
    v.pop("model_type", None)
    limit = v.pop("swiglu_limit", None)
    return Glm5NextVisionConfig(**v, swiglu_limit=limit if limit is not None and limit > 0 else float("inf"))


@pytest.fixture(scope="module", params=[pytest.param("flash", id="flash_ckpt"), "glm54"])
def ref(request):
    from transformers.models.glm5_next.image_processing_glm5_next import Glm5NextImageProcessor

    if request.param == "flash":
        snapshot = default_snapshot_dir()
    elif os.environ.get(GLM54_ENV):
        snapshot = Path(os.environ[GLM54_ENV])
    else:
        pytest.skip(f"GLM-5.4 needs ${GLM54_ENV}, its checkpoint directory")
    cfg = GLM53VisionConfig.from_snapshot(snapshot)
    weights = load_vision_weights(snapshot)
    vcfg = hf_vision_config(snapshot)
    hf = build_hf_vision(vcfg, weights)
    proc_cfg = json.loads((snapshot / "processor_config.json").read_text())["image_processor"]
    proc = Glm5NextImageProcessor(**{k: v for k, v in proc_cfg.items() if k != "image_processor_type"})
    images = synthetic_images()
    feats = proc(images=[images[n] for n in IMAGE_NAMES], return_tensors="pt")
    pv, grid = feats["pixel_values"], feats["image_grid_thw"]
    extra = []  # (pixel_values, grid) of a 336x336 and a 672x448 image: 576 and 1536 patches (the traced tower test)
    for name, size in (("stripes", (336, 336)), ("textured_shapes", (672, 448))):
        f = proc(images=[images[name].resize(size)], return_tensors="pt")
        extra.append((f["pixel_values"], f["image_grid_thw"]))
    logger.info(f"processor {type(proc).__name__}: pixel_values {tuple(pv.shape)} grid_thw {grid.tolist()}")

    block_io: list[tuple[torch.Tensor, torch.Tensor]] = [None] * cfg.depth
    captured = {}

    def block_hook(i):
        def hook(_m, args, _kwargs, out):
            block_io[i] = (args[0].detach().clone(), out.detach().clone())

        return hook

    handles = [blk.register_forward_hook(block_hook(i), with_kwargs=True) for i, blk in enumerate(hf.blocks)]
    handles.append(hf.patch_embed.register_forward_hook(lambda _m, _a, out: captured.__setitem__("embed", out)))
    with torch.no_grad():
        out = hf(pv.float(), grid_thw=grid)
    for h in handles:
        h.remove()
    split = (grid.prod(-1) // cfg.merge_group).tolist()
    features = list(torch.split(out.pooler_output, split))  # == Glm5NextModel.get_image_features
    # the model as it ships (bf16 weights, bf16 pixels and activations): the realistic precision floor
    hf16 = build_hf_vision(vcfg, weights, torch.bfloat16)
    with torch.no_grad():
        features16 = list(torch.split(hf16(pv.to(torch.bfloat16), grid_thw=grid).pooler_output.float(), split))
    floor = {n: pcc(a, b) for n, a, b in zip(IMAGE_NAMES, features16, features)}
    logger.info(f"HF-bf16 vs HF-fp32 feature PCC (precision floor of the shipped model): {floor}")
    return dict(
        cfg=cfg,
        weights=weights,
        pv=pv,
        grid=grid,
        block_io=block_io,
        embed=captured["embed"],
        features=features,
        floor=floor,
        split=split,
        extra=extra,
    )


def _to_dev(device, t: torch.Tensor, dtype) -> ttnn.Tensor:
    return ttnn.from_torch(t.float().reshape(1, 1, *t.shape[-2:]), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def _rows(t: ttnn.Tensor, n: int) -> torch.Tensor:
    return ttnn.to_torch(t).float().reshape(-1, t.shape[-1])[:n]


def _check_images(ps: dict[str, float], floor: dict[str, float], bar: float = PCC_BAR):
    for n in HARD_BAR_IMAGES:
        assert ps[n] >= bar, (n, ps[n], bar)
    assert ps["gradient"] >= floor["gradient"] - CHAOTIC_MARGIN, (ps["gradient"], floor["gradient"])


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
def test_vision_blocks(mesh_device, ref):
    """Patch embed, each of the 24 blocks on the HF block input, and the merge tail, PCC vs HF fp32."""
    cfg = ref["cfg"]
    tower = TtVisionTower(mesh_device, cfg, ref["weights"])
    inputs = tower.prepare_inputs(ref["pv"], ref["grid"])
    N = inputs.num_patches
    assert N % 32 == 0 and inputs.patches.shape[-2] == N, (N, inputs.patches.shape)

    p = pcc(_rows(tower.embed(inputs), N), ref["embed"])
    logger.info(f"patch_embed (matmul over unfolded patches): PCC {p:.6f}")
    assert p >= PCC_BAR

    worst = 1.0
    for i, (x_in, x_out) in enumerate(ref["block_io"]):
        y = tower.blocks[i](_to_dev(mesh_device, x_in, tower.act_dtype), inputs.cos, inputs.sin, inputs.cu_window)
        p = pcc(_rows(y, N), x_out)
        ttnn.deallocate(y)
        logger.info(f"block {i:2d}: PCC {p:.6f}")
        worst = min(worst, p)
        assert p >= PCC_BAR, (i, p)
    logger.info(f"blocks worst PCC {worst:.6f}")

    merged = tower.merge(_to_dev(mesh_device, ref["block_io"][-1][1], tower.act_dtype))
    tt_feats = tower.image_embeddings(inputs, merged)
    ps = {n: pcc(a, b) for n, a, b in zip(IMAGE_NAMES, tt_feats, ref["features"])}
    logger.info(f"merge tail (post_layernorm + downsample + merger) on the HF block-23 output: PCC {ps}")
    assert all(p >= PCC_BAR for p in ps.values()), ps


@pytest.mark.parametrize("device_params", [{"trace_region_size": 64 << 20}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(1, 1), (8, 4)], ids=["1x1", "8x4"], indirect=True)
@pytest.mark.parametrize("weight_dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bf16", "bfp8"])
def test_vision_tower(mesh_device, ref, weight_dtype):
    """Full tower on device vs HF ``get_image_features`` (fp32), per image; bf16 weights (default) at the
    0.995 bar, bfp8_b weights (option) at their documented bar. bf16: the traced tower (``TowerTraces`` at the 1024
    and 2048-patch buckets: one replay holds one image per chip) equals the eager per-image calls bit for bit -- the
    four images with a 576-patch and a 1536-patch one (other window bounds, two buckets), one image alone (written to
    every chip), one window more than the chips, and the 1536-patch image as row bands of <= 1024 patches -- in the
    replays the chips need, with no program built after the captures -- for the default tower and for the stack
    encoder's L1-bounded one (which also meets the PCC bars)."""
    cfg = ref["cfg"]
    tower = TtVisionTower(mesh_device, cfg, ref["weights"], weight_dtype=weight_dtype)
    inputs = tower.prepare_inputs(ref["pv"], ref["grid"])
    out = tower(inputs)
    tt_feats = tower.image_embeddings(inputs, out)
    assert [f.shape[0] for f in tt_feats] == ref["split"]
    ps = {n: pcc(a, b) for n, a, b in zip(IMAGE_NAMES, tt_feats, ref["features"])}
    for n, f in zip(IMAGE_NAMES, tt_feats):
        logger.info(
            f"{n:16s}: {tuple(f.shape)} tokens, full-tower PCC {ps[n]:.6f} (HF-bf16 floor {ref['floor'][n]:.6f})"
        )
    logger.info(
        f"tokens per image {inputs.split_sizes} (grid {ref['grid'].tolist()}); decoder placeholders: "
        f"image_token_id {cfg.image_token_id} x {inputs.split_sizes[0]} per image, wrapped by "
        f"image_start {cfg.image_start_token_id} / image_end {cfg.image_end_token_id}"
    )
    _check_images(ps, ref["floor"], PCC_BAR if weight_dtype == ttnn.bfloat16 else BFP8_BAR)
    if weight_dtype != ttnn.bfloat16:
        return
    from models.demos.glm53_flash.tt.mm_inputs import MMItem
    from models.demos.glm53_flash.tt.multimodal import TowerTraces, vision_features

    def item(p, g):
        g = g.reshape(1, 3)
        return MMItem("image", p.float(), g, offset=0, length=int(g.prod()) // cfg.merge_group)

    sizes = [int(g.prod()) for g in ref["grid"]]
    base = [item(p, g) for p, g in zip(torch.split(ref["pv"], sizes), ref["grid"])]
    extra = [item(p, g) for p, g in ref["extra"]]
    assert extra[0].n_patches < 1024 < extra[1].n_patches <= 2048, [it.n_patches for it in extra]
    n = int(mesh_device.get_num_devices())
    many = [base[k % len(base)] for k in range(n + 1)]

    def traced_check(tw, label):
        eager = dict(zip(map(id, base + extra), vision_features(tw, base + extra, max_patches=2048)))
        banded = vision_features(tw, extra[1:], max_patches=1024)
        traces = TowerTraces(tw, mesh_device, [1024, 2048])
        traces.prepare()
        programs = mesh_device.num_program_cache_entries()
        mesh_device.set_program_cache_misses_allowed(False)  # as served: no program after the captures
        try:
            traces.capture()
            runs = {
                "4 + 576 + 1536 patches": (vision_features(tw, base + extra, max_patches=2048, traces=traces),
                                           [eager[id(it)] for it in base + extra]),
                "one image": (vision_features(tw, extra[:1], max_patches=2048, traces=traces), [eager[id(extra[0])]]),
                f"{n + 1} windows": (vision_features(tw, many, max_patches=2048, traces=traces),
                                     [eager[id(it)] for it in many]),
                "row bands": (vision_features(tw, extra[1:], max_patches=1024, traces=traces), banded),
            }  # fmt: skip
        finally:
            mesh_device.set_program_cache_misses_allowed(True)
        replays = traces.replays
        traces.release()
        exact = {
            k: len(got) == len(want) and all(torch.equal(x, y) for x, y in zip(got, want))
            for k, (got, want) in runs.items()
        }
        want_replays = -(-5 // n) + 1 + 1 + -(-(n + 1) // n) + -(-2 // n)
        logger.info(f"{label}: traced on {n} chip(s), {replays} replays (expected {want_replays}), bit-exact {exact}")
        assert all(exact.values()) and replays == want_replays
        assert mesh_device.num_program_cache_entries() == programs
        return [eager[id(it)] for it in base]

    traced_check(tower, "default tower")
    served = TtVisionTower(mesh_device, cfg, ref["weights"], **SERVED_TOWER_KW)
    feats = traced_check(served, "served tower")
    ps = {k: pcc(a, b) for k, a, b in zip(IMAGE_NAMES, feats, ref["features"])}
    logger.info(f"served tower PCC vs HF fp32: {ps}")
    _check_images(ps, ref["floor"])


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
def test_glm54_fast_sdpa_accuracy(mesh_device):
    """GLM-5.4's tower with its media module's settings (``TOWER_KW``) on two images large enough for the fast SDPA:
    close to HF fp32 and to the default tower. Needs $GLM54_HF_MODEL: synthetic weights hide the loss."""
    from models.demos.glm53_flash.multimodal.media import TOWER_KW, GLM54Media, _pad_to
    from models.demos.glm53_flash.tt.multimodal import _tower_call, release_vision_tower
    from models.demos.glm53_flash.tt.vision import FAST_SDPA_MIN_ROWS

    if not os.environ.get(GLM54_ENV):
        pytest.skip(f"GLM-5.4 needs ${GLM54_ENV}, its checkpoint directory")
    snapshot = Path(os.environ[GLM54_ENV])
    cfg = GLM53VisionConfig.from_snapshot(snapshot)
    weights = load_vision_weights(snapshot)
    media = GLM54Media({"hidden_size": cfg.out_hidden_size})
    images = synthetic_images(1428)  # 102 x 102 patches
    inputs = {n: media.pixel_values(media.prepare_image(images[n])) for n in ("textured_shapes", "stripes")}
    assert all(pv.shape[0] >= FAST_SDPA_MIN_ROWS for pv, _ in inputs.values())

    hf = build_hf_vision(hf_vision_config(snapshot), weights)
    with torch.no_grad():
        want = {n: hf(pv.float(), grid_thw=grid).pooler_output for n, (pv, grid) in inputs.items()}
    got = {}
    for label, kw in (("default", {}), ("fast", TOWER_KW)):
        tower = TtVisionTower(mesh_device, cfg, weights, **kw)
        for n, (pv, grid) in inputs.items():
            (got[label, n],) = _tower_call(tower, pv, grid, pad_to=_pad_to(pv.shape[0]))
        release_vision_tower(tower)
    for n in inputs:
        assert not torch.equal(got["default", n], got["fast", n]), "the fast SDPA did not run"
        default, fast = (pcc(got[label, n], want[n]) for label in ("default", "fast"))
        logger.info(f"{n}: PCC vs HF fp32, default {default:.5f}, fast {fast:.5f}")
        assert fast >= 0.993 and default - fast <= 0.002, (n, default, fast)


@pytest.fixture(scope="module", params=[None, 0.5], ids=["no_clamp", "clamp_0.5"])
def ref_6144(request):
    """A tower projecting to 6144 on synthetic weights and patches, and HF fp32's per-image features with the same
    config and weights; no checkpoint. The second image's 99 tokens end mid-tile. ``swiglu_limit`` None is GLM-5.4's
    tower (HF ``Glm5NextVisionModel`` always clamps, so its reference clamps at inf); 0.5 clamps at these weights'
    scale, where Flash's 10 never would."""
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextVisionConfig

    cfg = GLM53VisionConfig(out_hidden_size=6144, swiglu_limit=request.param)
    weights = synthetic_vision_weights(cfg)
    hf_limit = float("inf") if request.param is None else request.param
    hf = build_hf_vision(Glm5NextVisionConfig(out_hidden_size=cfg.out_hidden_size, swiglu_limit=hf_limit), weights)
    grid = torch.tensor([[1, 32, 32], [1, 18, 22]])
    pv = torch.randn(int(grid.prod(-1).sum()), cfg.patch_dim, generator=torch.Generator().manual_seed(0))
    split = (grid.prod(-1) // cfg.merge_group).tolist()
    with torch.no_grad():
        features = list(torch.split(hf(pv, grid_thw=grid).pooler_output, split))
    return dict(cfg=cfg, weights=weights, pv=pv, grid=grid, split=split, features=features)


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("tower_kw", [{}, SERVED_TOWER_KW], ids=["default", "served"])
def test_vision_tower_6144_synthetic(mesh_device, ref_6144, tower_kw):
    """The 6144 tower vs HF fp32 per image, as the default tower and as the stack encoder's L1-bounded one."""
    r = ref_6144
    cfg = r["cfg"]
    tower = TtVisionTower(mesh_device, cfg, r["weights"], **tower_kw)
    inputs = tower.prepare_inputs(r["pv"], r["grid"])
    got = tower.image_embeddings(inputs, tower(inputs))
    assert [tuple(f.shape) for f in got] == [(n, cfg.out_hidden_size) for n in r["split"]]
    ps = [pcc(a, b) for a, b in zip(got, r["features"])]
    logger.info(f"6144 tower on synthetic weights, PCC vs HF fp32 per image: {ps}")
    assert all(p >= PCC_BAR for p in ps), ps


def _config_json(tmp_path, limit):
    d = GLM53VisionConfig()
    keys = ("depth", "hidden_size", "num_heads", "intermediate_size", "out_hidden_size", "projection_intermediate_size")
    keys += ("patch_size", "temporal_patch_size", "in_channels", "spatial_merge_size", "rms_norm_eps")
    vision = {k: getattr(d, k) for k in keys}
    if limit != "absent":
        vision["swiglu_limit"] = limit
    tokens = {k: getattr(d, k) for k in ("image_token_id", "image_start_token_id", "image_end_token_id")}
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"vision_config": vision, **tokens}))
    return path


@pytest.mark.parametrize("limit", ["absent", None, 10.0], ids=["absent", "null", "flash_10"])
def test_swiglu_limit_from_config_json(tmp_path, limit):
    """GLM-5.4's ``vision_config`` has no ``swiglu_limit``: absent or null loads as None (no clamp); Flash's 10 stays."""
    path = _config_json(tmp_path, limit)
    assert GLM53VisionConfig.from_hf_config_json(path).swiglu_limit == (None if limit == "absent" else limit)


@pytest.mark.parametrize(
    "limit, hf_limit", [("absent", math.inf), (None, math.inf), (0.0, math.inf), (-1.0, math.inf), (10.0, 10.0)]
)
def test_hf_reference_clamps_only_at_a_positive_swiglu_limit(tmp_path, limit, hf_limit):
    _config_json(tmp_path, limit)
    assert hf_vision_config(tmp_path).swiglu_limit == hf_limit
