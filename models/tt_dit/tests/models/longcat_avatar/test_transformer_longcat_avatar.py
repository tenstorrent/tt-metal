# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import functools
import os

import pytest
import torch
from loguru import logger

import ttnn

from ....models.transformers.longcat_avatar.transformer_longcat_avatar import LongCatAvatarTransformer
from ....parallel.config import DiTParallelConfig, ParallelFactor
from ....parallel.manager import CCLManager
from ....reference.longcat_avatar import modeling_longcat_avatar as ref
from ....utils.check import assert_quality
from ....utils.test import (
    line_params,
    line_params_req_exact_devices,
    ring_params_req_exact_devices,
    skip_if_unsupported_num_links,
)
from ....utils.tracing import Tracer

CHECKPOINT_DIR = os.environ.get("LONGCAT_AVATAR_DIR", "")
NUM_LAYERS = int(os.environ.get("LONGCAT_AVATAR_TEST_LAYERS", "2"))
TRACE_REGION_SIZE = 512 * 1024 * 1024


@pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology"),
    [
        pytest.param((4, 8), 1, 0, 2, ring_params_req_exact_devices, ttnn.Topology.Ring, id="4x8sp1tp0_ring"),
        pytest.param((4, 8), 1, 0, 2, line_params_req_exact_devices, ttnn.Topology.Linear, id="4x8sp1tp0_line"),
        pytest.param((2, 4), 1, 0, 1, line_params, ttnn.Topology.Linear, id="2x4sp1tp0_line"),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize(
    ("T", "H", "W"),
    [
        pytest.param(5, 60, 104, id="480p_17f"),
        pytest.param(24, 60, 104, id="480p_93f"),
    ],
)
@pytest.mark.parametrize(
    "mode",
    ["at2v", "ai2v", "avc"],
)
@pytest.mark.parametrize(
    "lora",
    ["base", "mix", "opsd"],
)
def test_longcat_avatar_transformer(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    topology: ttnn.Topology,
    T: int,
    H: int,
    W: int,
    mode: str,
    lora: str,
) -> None:
    if not CHECKPOINT_DIR:
        pytest.skip("set LONGCAT_AVATAR_DIR to a LongCat-Video-Avatar-1.6 checkpoint")
    skip_if_unsupported_num_links(mesh_device, num_links)

    torch.manual_seed(0)
    parallel_config = DiTParallelConfig(
        cfg_parallel=ParallelFactor(mesh_axis=0, factor=1),
        tensor_parallel=ParallelFactor(mesh_axis=tp_axis, factor=tuple(mesh_device.shape)[tp_axis]),
        sequence_parallel=ParallelFactor(mesh_axis=sp_axis, factor=tuple(mesh_device.shape)[sp_axis]),
    )
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)

    loras = [] if lora == "base" else ref.distill_loras(CHECKPOINT_DIR)[lora]
    torch_model = ref.build_model(CHECKPOINT_DIR, num_blocks=NUM_LAYERS, loras=loras)
    config = ref.load_config(CHECKPOINT_DIR)
    tt_model = LongCatAvatarTransformer(
        config,
        mesh_device=mesh_device,
        ccl_manager=ccl_manager,
        parallel_config=parallel_config,
        num_layers=NUM_LAYERS,
    )
    tt_model.load_torch_state_dict(ref.load_state_dict(CHECKPOINT_DIR, num_blocks=NUM_LAYERS, loras=loras))

    num_frames = 1 + (T - 1) * config["vae_scale"]
    latents = torch.randn(1, config["in_channels"], T, H, W)
    text = torch.randn(1, 1, config["model_max_length"], config["caption_channels"]) * 0.1
    text_mask = torch.zeros(1, config["model_max_length"], dtype=torch.long)
    text_mask[:, :120] = 1
    audio = torch.randn(1, num_frames, config["audio_window"], config["audio_block"], config["audio_channel"])

    kwargs = {
        "at2v": dict(num_cond_latents=0),
        "ai2v": dict(num_cond_latents=1),
        "avc": dict(num_cond_latents=min(4, T - 1), num_ref_latents=1, ref_img_index=10, mask_frame_range=0),
    }[mode]
    timestep = 700.0
    t = torch.full((1, T), timestep)
    t[:, : kwargs["num_cond_latents"]] = 0

    with torch.no_grad():
        expected = torch_model(latents, t, text, text_mask, audio_embs=audio, **kwargs)
    actual = tt_model(latents, timestep, text, text_mask, audio, **kwargs)

    n_cond = kwargs["num_cond_latents"]
    logger.info(f"{mode} {lora} {NUM_LAYERS} layers, latent {T}x{H}x{W}")
    # conditioning frames are discarded by the sampler, so check the noise frames on their own as well
    assert_quality(expected[:, :, n_cond:], actual[:, :, n_cond:], pcc=0.995)
    assert_quality(expected, actual, pcc=0.99)


@pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology"),
    [
        pytest.param(
            (4, 8),
            1,
            0,
            2,
            {**ring_params_req_exact_devices, "trace_region_size": TRACE_REGION_SIZE},
            ttnn.Topology.Ring,
            id="4x8sp1tp0_ring",
        ),
        pytest.param(
            (4, 8),
            1,
            0,
            2,
            {**line_params_req_exact_devices, "trace_region_size": TRACE_REGION_SIZE},
            ttnn.Topology.Linear,
            id="4x8sp1tp0_line",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("num_cond_latents", [0, 1], ids=["at2v", "ai2v"])
def test_longcat_avatar_transformer_traced(
    mesh_device: ttnn.MeshDevice,
    sp_axis: int,
    tp_axis: int,
    num_links: int,
    topology: ttnn.Topology,
    num_cond_latents: int,
) -> None:
    """A traced forward matches the untraced one on capture and on replays with new modulation."""
    if not CHECKPOINT_DIR:
        pytest.skip("set LONGCAT_AVATAR_DIR to a LongCat-Video-Avatar-1.6 checkpoint")

    torch.manual_seed(0)
    parallel_config = DiTParallelConfig(
        cfg_parallel=ParallelFactor(mesh_axis=0, factor=1),
        tensor_parallel=ParallelFactor(mesh_axis=tp_axis, factor=tuple(mesh_device.shape)[tp_axis]),
        sequence_parallel=ParallelFactor(mesh_axis=sp_axis, factor=tuple(mesh_device.shape)[sp_axis]),
    )
    ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    config = ref.load_config(CHECKPOINT_DIR)
    # two models on one device and CCL manager, like the pipeline's two LoRA phases
    models = {}
    for phase, loras in ref.distill_loras(CHECKPOINT_DIR).items():
        models[phase] = LongCatAvatarTransformer(
            config,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            num_layers=NUM_LAYERS,
        )
        models[phase].load_torch_state_dict(ref.load_state_dict(CHECKPOINT_DIR, num_blocks=NUM_LAYERS, loras=loras))

    T, H, W = 5, 60, 104
    num_frames = 1 + (T - 1) * config["vae_scale"]
    latents = torch.randn(1, config["in_channels"], T, H, W)
    text = torch.randn(1, 1, config["model_max_length"], config["caption_channels"]) * 0.1
    text_mask = torch.zeros(1, config["model_max_length"], dtype=torch.long)
    text_mask[:, :120] = 1
    audio_embs = torch.randn(1, num_frames, config["audio_window"], config["audio_block"], config["audio_channel"])

    def read(out: ttnn.Tensor) -> torch.Tensor:
        return ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float()

    state = {}
    for phase, m in models.items():
        ctx = m.get_context((T, H, W), num_cond_latents)
        inputs = (m.prepare_text(text, text_mask), m.prepare_audio(audio_embs, ctx.latent_shape[0]))
        state[phase] = (ctx, inputs, {t: m.prepare_modulation(t) for t in (700.0, 300.0)})

    def x_for(m):
        return m._sp_tensor(m.patchify(latents.to(torch.bfloat16)))

    expected = {
        (phase, t): read(models[phase].forward_device(x_for(models[phase]), *inputs, *mods, ctx))
        for phase, (ctx, inputs, all_mods) in state.items()
        for t, mods in all_mods.items()
    }

    tracers = {}

    def run(phase: str, t: float) -> torch.Tensor:
        m = models[phase]
        ctx, inputs, all_mods = state[phase]
        mods, final = all_mods[t]
        if phase not in tracers:
            tracers[phase] = Tracer(functools.partial(m.forward_device, ctx=ctx), device=mesh_device)
            # the tracer keeps its first inputs as slots, so capture with copies to keep the modulation intact
            mods = [{k: ttnn.clone(v) for k, v in d.items()} for d in mods]
            final = {k: ttnn.clone(v) for k, v in final.items()}
        return read(tracers[phase](x_for(m), *inputs, mods, final))

    # pipeline order: mix captured, mix replays, opsd captured, opsd replays, then a second video
    order = [("mix", 700.0), ("mix", 300.0), ("opsd", 700.0), ("opsd", 300.0), ("mix", 700.0), ("opsd", 300.0)]
    actual = [(f"{i}: {phase} t={t}", (phase, t), run(phase, t)) for i, (phase, t) in enumerate(order)]
    for tracer in tracers.values():
        tracer.release_trace()

    failures = []
    for name, key, out in actual:
        logger.info(f"{name}:")
        try:
            assert_quality(expected[key], out, pcc=0.9999)
        except Exception as e:
            failures.append(f"{name}: {e}")
    assert not failures, failures
