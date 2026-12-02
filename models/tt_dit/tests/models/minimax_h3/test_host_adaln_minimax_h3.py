# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host adaLN: the CPU fp32 modulation tables match the device's own, block by block.

The device side is a pipeline built without host tables (`precompute_adaln=False` / `precompute_adaln_modulation=False`),
so it keeps `adaln_proj` (LoRA-merged for an adapter),
which projects `temb` (two-time for HyperFlow) and splits it into the six tables (`modulation_tables`); the host side is
`HostAdaLN` built from the same checkpoint and the pipeline's own `_host_adaln_sources()`.

Env: MINIMAX_H3_IMAGE_MODEL_PATH (image), MINIMAX_H3_VIDEO_MODEL_PATH (video: transformer/ text_encoder/ vae/
audio_vae/), H3_LORA_DIR (the adapters named in VIDEO_VARIANTS).
"""

import os
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn

from ....models.transformers.minimax_h3.host_adaln_minimax_h3 import HostAdaLN, step_key
from ....pipelines.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline
from .common import MESH_4X8_RING


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def _gather_tp(table: ttnn.Tensor, mesh_device: ttnn.MeshDevice, tp_axis: int) -> torch.Tensor:
    """The full-width table from the TP devices of the first SP column (TP shards concatenated on the last dim)."""
    shards = ttnn.get_device_tensors(table)
    rows, cols = tuple(mesh_device.shape)
    index = [r * cols for r in range(rows)] if tp_axis == 0 else list(range(cols))
    return torch.cat([ttnn.to_torch(shards[i]) for i in index], dim=-1)


def _replicated(values: torch.Tensor, mesh_device: ttnn.MeshDevice) -> ttnn.Tensor:
    return ttnn.from_torch(
        values.reshape(1, 1, -1, 1),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


class _Worst:
    def __init__(self):
        self.pcc, self.err, self.n = 1.0, 0.0, 0

    def check(self, device_tables, host_tables, mesh_device, tp_axis, where: str) -> None:
        for p, (dev, ref) in enumerate(zip(device_tables, host_tables, strict=True)):
            dev = _gather_tp(dev, mesh_device, tp_axis)[: ref.shape[0], : ref.shape[1]].float()
            pcc = _pcc(dev, ref.float())
            err = float((dev - ref.float()).abs().max())
            self.pcc, self.err, self.n = min(self.pcc, pcc), max(self.err, err), self.n + 1
            if pcc < 0.9999:
                logger.warning(f"{where} param {p}: pcc {pcc:.6f} max err {err:.4g}")
            assert pcc > 0.999, f"{where} param {p}: pcc {pcc}"


def _check_steps(worst, transformer, host, mesh_device, steps, tag) -> None:
    """Host vs device tables, every block, for each `(step, (timesteps, endpoints))` in `steps`."""
    for i, (ts, ep) in steps:
        key = step_key(ts, ep)
        temb = transformer._temb(_replicated(ts, mesh_device), None if ep is None else _replicated(ep, mesh_device))
        for b, (block, host_block) in enumerate(zip(transformer.transformer_blocks, host.tables(key), strict=True)):
            device_block = block.modulation_tables(temb)
            worst.check(device_block, host_block, mesh_device, transformer.tp_mesh_axis, f"{tag} step {i} block {b}")
            for table in device_block:
                ttnn.deallocate(table)
        ttnn.deallocate(temb)


@pytest.mark.timeout(3600)
@pytest.mark.parametrize(("mesh_device", "device_params"), [MESH_4X8_RING], indirect=["mesh_device", "device_params"])
def test_host_tables_match_device(mesh_device):
    """H3-Image: every block's six tables, host vs device, at all six steps of the fixed schedule."""
    weights = os.environ.get("MINIMAX_H3_IMAGE_MODEL_PATH")
    if not weights:
        pytest.skip("set MINIMAX_H3_IMAGE_MODEL_PATH")
    pipe = MiniMaxH3ImagePipeline(mesh_device=mesh_device, weights_dir=weights, precompute_adaln=False)
    transformer = pipe._prepare_transformer()
    blocks = transformer.transformer_blocks
    host = HostAdaLN.from_checkpoint(
        pipe.weights_dir / "transformer", num_layers=len(blocks), fold_norm_weight=blocks[0]._fold_norm_weight
    )
    worst = _Worst()
    steps = [(k, (pipe._step_timestep(k), None)) for k in range(pipe.schedule.num_steps)]
    _check_steps(worst, transformer, host, mesh_device, steps, "image")
    adaln_bytes = sum(
        parameter.data.volume() * 2 // tuple(mesh_device.shape)[transformer.tp_mesh_axis]
        for block in blocks
        for _, parameter in block.adaln_proj.named_parameters()
    )
    logger.info(
        f"RESULT host adaLN vs device: worst pcc {worst.pcc:.6f}, worst max abs err {worst.err:.4g} over "
        f"{worst.n} tables; device adaln_proj per chip {adaln_bytes / 2**30:.2f} GiB"
    )


# id -> (adapter file under H3_LORA_DIR or None, video shift). The three LoRA shapes there are: a plain Turbo file
# (attention / FFN only), a Turbo file that also adapts every block's adaln_proj, and HyperFlow (both time embedders
# adapted, two-time temb with a gate).
VIDEO_VARIANTS = {
    "base": (None, None),
    "turbo4_attn_ffn": ("minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors", 6.0),
    "turbo8_adaln": ("minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors", 6.0),
    "hyperflow8": ("minimax_h3_hyperflow_8step_v1.0.safetensors", 12.0),
}


@pytest.mark.timeout(3 * 3600)
@pytest.mark.parametrize("variant", list(VIDEO_VARIANTS))
@pytest.mark.parametrize(("mesh_device", "device_params"), [MESH_4X8_RING], indirect=["mesh_device", "device_params"])
def test_video_host_tables_match_device(mesh_device, variant):
    """Every block's six tables, host vs device, at the first, middle and last step of the variant's serving
    schedule, for all of the pipeline's adaLN slots (video, audio, condition video)."""
    from ....pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from ....pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline

    weights = os.environ.get("MINIMAX_H3_VIDEO_MODEL_PATH")
    if not weights:
        pytest.skip("set MINIMAX_H3_VIDEO_MODEL_PATH")
    adapter, video_shift = VIDEO_VARIANTS[variant]
    common = {"mesh_device": mesh_device, "weights_dir": weights, "task": "t2va", "warmup": False, "precompute_adaln_modulation": False}
    if adapter is None:
        pipe = MiniMaxH3Pipeline.create_pipeline(**common)
    else:
        lora_dir = os.environ.get("H3_LORA_DIR")
        if not lora_dir:
            pytest.skip("set H3_LORA_DIR")
        pipe = MiniMaxH3TurboPipeline.create_pipeline(
            **common, lora_path=Path(lora_dir) / adapter, video_shift=video_shift, audio_shift=3.0
        )
    transformer = pipe._prepare_transformer()  # LoRA-merged weights; HyperFlow's two-time embedder
    blocks = transformer.transformer_blocks
    sources = pipe._host_adaln_sources()
    host = HostAdaLN.from_checkpoint(
        pipe.weights_dir / pipe.transformer_subfolder,
        num_layers=len(blocks),
        fold_norm_weight=blocks[0]._fold_norm_weight,
        **sources,
    )
    adapted = sorted({k.split(".")[2] if k.startswith("transformer_blocks.") else k.split(".")[0] for k in sources.get("deltas", {})})
    logger.info(f"{variant}: host deltas on {len(sources.get('deltas', {}))} weights ({adapted}), gate {host.gate}")
    if variant == "turbo8_adaln":
        assert len(sources["deltas"]) == len(blocks), "this adapter adapts every block's adaln_proj"
    if variant == "hyperflow8":
        assert transformer.two_time is not None and host.gate == transformer.two_time.gate

    steps = pipe._serving_num_inference_steps()
    scheduler, audio_scheduler = pipe._build_schedulers(steps)
    endpoints = pipe._step_endpoints(scheduler, audio_scheduler)
    n = len(scheduler.timesteps)
    worst = _Worst()
    steps = [
        (i, pipe._step_slot_levels(i, pipe.adaln_slot_roles, scheduler.timesteps, audio_scheduler.timesteps, endpoints))
        for i in sorted({0, n // 2, n - 1})
    ]
    _check_steps(worst, transformer, host, mesh_device, steps, variant)
    logger.info(
        f"RESULT {variant} host vs device adaLN: worst pcc {worst.pcc:.6f}, worst max abs err {worst.err:.4g} over "
        f"{worst.n} tables ({n} steps scheduled, {len(pipe.adaln_slot_roles)} slots)"
    )
