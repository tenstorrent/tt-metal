# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 with a lightx2v Turbo distillation adapter merged into the transformer weights.

The adapter is a plain low-rank delta over the attention and feed-forward weights, so the generation
path is the base pipeline's: same packing, schedulers, VAE and audio decode. What changes is the
transformer's weights, the step count the caller asks for, and for the 768p files the video shift.
Those three travel together here rather than as switches on the base class.

The adapter is merged on host in float32 and rounded to bfloat16 stochastically: its deltas are mostly
below half a bfloat16 ulp of the weights, so a round-to-nearest merge would drop them.

A Turbo file publishes no sampling contract in its header. `num_inference_steps` counts sigma grid
points and defaults to 5, the published 4-forward adapters; an 8-forward one runs at 9. The shifts
default by task to the published 768p working points (`LIGHTX2V_SHIFTS`): video 6 for t2va/fl2va, the
checkpoint's 12 for ref2va, audio 3. A wrong shift is a valid schedule over the wrong grid, so an adapter
distilled elsewhere (the 544p FL2VA file, at video shift 12) needs `video_shift` or
`MINIMAX_H3_VIDEO_SHIFT`.

A HyperFlow file does publish a contract (see `hyperflow_minimax_h3`): its own sigma grid, and
interval `(t, r)` conditioning through a second, adapted time embedder. `MiniMaxH3HyperFlowPipeline`
takes such a file at the checkpoint's shifts and refuses a file without the contract. The step count
then comes from the file and any other is refused, except during warmup, whose output is discarded and
which keeps its short schedule. Both time embedders are float32 on device and the file ships their adapters
in float32, so they are fused in float32 and never rounded to bfloat16.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch
from loguru import logger
from safetensors import safe_open

import ttnn

from ...experimental.lora.h3_adapter_loader import h3_host_deltas, iter_h3_dense_edits, iter_h3_host_deltas
from ...models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3TimestepEmbedding, MiniMaxH3TwoTime
from .hyperflow_minimax_h3 import MARKER_KEY, MiniMaxH3HyperFlow
from .pipeline_minimax_h3 import AUDIO_SHIFT, VIDEO_SHIFT, MiniMaxH3Pipeline
from .scheduler import MiniMaxH3Scheduler
from .weights_minimax_h3 import LORA_PATH_ENV, resolve_adapter_settings

#: Forward counts the published adapters were distilled for; `num_inference_steps` is one more.
TURBO_NUM_FORWARDS = (4, 8)
#: The published lightx2v adapters' grid: 4 forwards plus the terminal sigma.
LIGHTX2V_NUM_GRID_POINTS = 5
#: (video, audio) shift per task of the published 768p lightx2v adapters.
LIGHTX2V_SHIFTS = {"t2va": (6.0, 3.0), "ref2va": (VIDEO_SHIFT, AUDIO_SHIFT)}

#: A HyperFlow file's float32 targets: the base time embedder and the endpoint copy it adds.
HYPERFLOW_HOST_PREFIXES = ("time_embedder.", "endpoint_time_embedder.")
_TIME_EMBEDDER_KEYS = ("linear_1.weight", "linear_1.bias", "linear_2.weight", "linear_2.bias")


def _round_bf16_stochastic(tensor: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    bits = tensor.float().contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, generator=generator)
    return ((bits + noise) & ~0xFFFF).view(torch.float32).to(torch.bfloat16)


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


class MiniMaxH3TurboPipeline(MiniMaxH3Pipeline):
    """`MiniMaxH3Pipeline` whose transformer carries a lightx2v Turbo adapter.

    `lora_strength` multiplies the adapter's own `alpha / rank`, which the loader reads from the file;
    1.0 runs the adapter as trained.
    """

    def __init__(
        self,
        *,
        lora_path: str | os.PathLike,
        lora_strength: float = 1.0,
        **kwargs,
    ) -> None:
        default_video_shift, default_audio_shift = self._default_shifts(kwargs.get("task", "t2va"))
        settings = resolve_adapter_settings(
            lora_path=lora_path,
            lora_strength=lora_strength,
            video_shift=kwargs.get("video_shift"),
            audio_shift=kwargs.get("audio_shift"),
            default_video_shift=default_video_shift,
            default_audio_shift=default_audio_shift,
        )
        kwargs["video_shift"], kwargs["audio_shift"] = settings.video_shift, settings.audio_shift
        self.lora_path: Path = settings.lora_path
        self.lora_strength = float(lora_strength)
        self._lora_digest = _file_digest(self.lora_path)
        # Stay None when the transformer loads from the weight cache, which skips `_read_safetensors`.
        self.merged_targets: int | None = None
        self.merged_dense: int | None = None
        self.merged_sets: int | None = None
        self._time_embedder_states: dict[str, dict[str, torch.Tensor]] | None = None
        with safe_open(str(self.lora_path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata()
        self.hyperflow = MiniMaxH3HyperFlow.from_adapter_metadata(
            metadata, video_shift=settings.video_shift, audio_shift=settings.audio_shift
        )
        # Before the weights load: a wrong adapter must fail in seconds, not after warmup.
        self._check_adapter()
        super().__init__(**kwargs)

    @classmethod
    def _default_shifts(cls, task: str) -> tuple[float, float]:
        """The (video, audio) shift the adapter was distilled at, when neither argument nor env sets one."""
        return LIGHTX2V_SHIFTS.get(task, (VIDEO_SHIFT, AUDIO_SHIFT))

    def _check_adapter(self) -> None:
        """Refuse an adapter this pipeline does not serve; `self.lora_path` and `self.hyperflow` are set."""

    @classmethod
    def create_pipeline(
        cls,
        *,
        mesh_device: ttnn.MeshDevice,
        weights_dir: str | os.PathLike | None = None,
        lora_path: str | os.PathLike | None = None,
        lora_strength: float | None = None,
        video_shift: float | None = None,
        audio_shift: float | None = None,
        **kwargs,
    ) -> MiniMaxH3TurboPipeline:
        """`lora_path`, `lora_strength`, `video_shift` and `audio_shift` fall back to `MINIMAX_H3_LORA_PATH`,
        `MINIMAX_H3_LORA_STRENGTH`, `MINIMAX_H3_VIDEO_SHIFT` and `MINIMAX_H3_AUDIO_SHIFT`, then to the
        adapter's own shifts for the task (`_default_shifts`).

        Everything else is `MiniMaxH3Pipeline.create_pipeline`'s.
        """
        default_video_shift, default_audio_shift = cls._default_shifts(kwargs.get("task", "t2va"))
        settings = resolve_adapter_settings(
            lora_path=lora_path,
            lora_strength=lora_strength,
            video_shift=video_shift,
            audio_shift=audio_shift,
            default_video_shift=default_video_shift,
            default_audio_shift=default_audio_shift,
        )
        if settings.lora_path is None:
            raise ValueError(f"the Turbo pipeline needs an adapter: pass lora_path= or set {LORA_PATH_ENV}")
        return super().create_pipeline(
            mesh_device=mesh_device,
            weights_dir=weights_dir,
            video_shift=settings.video_shift,
            audio_shift=settings.audio_shift,
            lora_path=settings.lora_path,
            lora_strength=settings.lora_strength,
            **kwargs,
        )

    def __call__(self, prompt: str, *, num_inference_steps: int | None = None, **kwargs):
        """`num_inference_steps=None` takes a HyperFlow adapter's own grid; a plain Turbo adapter
        publishes none, so it runs the published adapters' `LIGHTX2V_NUM_GRID_POINTS`."""
        if num_inference_steps is None:
            num_inference_steps = LIGHTX2V_NUM_GRID_POINTS if self.hyperflow is None else self.hyperflow.num_grid_points
        return super().__call__(prompt, num_inference_steps=num_inference_steps, **kwargs)

    def _dit_weight_mode(self) -> str:
        return f"{super()._dit_weight_mode()}_{self.lora_path.stem}_{self._lora_digest[:12]}_x{self.lora_strength!r}"

    def _host_adaln_sources(self) -> dict:
        """The adapter's changes to the host adaLN inputs, added to the base weights in fp32 (no bf16 rounding):
        LoRA deltas and dense adds on every block's adaln_proj and, for a plain Turbo file, the time embedder; for
        HyperFlow, the two fused time embedders and the gate, as `_prepare_transformer` sets them on the device."""
        num_layers = self.transformer_config["num_layers"]
        prefixes = tuple(f"transformer_blocks.{i}.adaln_proj." for i in range(num_layers))
        if self.hyperflow is None:
            prefixes += ("time_embedder.",)
        deltas = h3_host_deltas(str(self.lora_path), prefixes, scale=self.lora_strength)
        for key, kind, tensor in iter_h3_dense_edits(str(self.lora_path), prefixes):
            if kind == "add":  # after the LoRA delta at full weight, as `_read_safetensors` applies them
                deltas[key] = deltas[key] + tensor.float() if key in deltas else tensor.float()
        sources: dict = {"deltas": deltas}
        if self.hyperflow is not None:
            # Read, not assigned: `_prepare_transformer` builds the device two-time embedder while this is None.
            states = self._time_embedder_states or self._fused_time_embedder_states()
            sources.update(
                time_embedder=states["time_embedder"],
                endpoint_embedder=states["endpoint_time_embedder"],
                gate=self.hyperflow.gate,
            )
        logger.info(
            f"host adaLN: adapter {self.lora_path.name} changes {len(deltas)} adaLN/time-embedder weights"
            f"{', hyperflow two-time' if self.hyperflow is not None else ''}"
        )
        return sources

    def _serving_num_inference_steps(self) -> int:
        return self.hyperflow.num_grid_points if self.hyperflow is not None else super()._serving_num_inference_steps()

    def _read_safetensors(self, subfolder: str) -> dict[str, torch.Tensor]:
        state = super()._read_safetensors(subfolder)
        if subfolder != self.transformer_subfolder:
            return state
        host_prefixes = HYPERFLOW_HOST_PREFIXES if self.hyperflow is not None else ()
        generator = torch.Generator().manual_seed(0)
        merged = 0
        for key, delta in iter_h3_host_deltas(str(self.lora_path), ("",), scale=self.lora_strength):
            if key.startswith(host_prefixes):
                continue
            self._add_delta(state, key, delta, generator)
            merged += 1
        if merged == 0:
            raise RuntimeError(f"turbo adapter {self.lora_path} has no LoRA targets to merge")

        # Dense edits follow the LoRA delta (the FastVideo rule) and ignore `lora_strength`.
        dense = sets = skipped = 0
        for key, kind, tensor in iter_h3_dense_edits(str(self.lora_path), ("",)):
            if kind == "add":
                self._add_delta(state, key, tensor.float(), generator)
                dense += 1
                continue
            # Sets are VSA gates, which the checkpoint lacks; without `vsa_config` nothing consumes them.
            if self.vsa_config is None:
                skipped += 1
                continue
            state[key] = tensor
            sets += 1

        self.merged_targets, self.merged_dense, self.merged_sets = merged, dense, sets
        logger.info(
            f"turbo adapter {self.lora_path.name}: merged {merged} targets, strength {self.lora_strength:g}; "
            f"{dense} dense adds, {sets} sets, {skipped} sets skipped without vsa_config"
        )
        return state

    def _add_delta(
        self, state: dict[str, torch.Tensor], key: str, delta: torch.Tensor, generator: torch.Generator
    ) -> None:
        weight = state.get(key)
        if weight is None:
            raise KeyError(f"turbo adapter target {key} is not in the {self.transformer_subfolder} checkpoint")
        if weight.shape != delta.shape:
            raise ValueError(f"turbo adapter target {key}: delta {tuple(delta.shape)} != {tuple(weight.shape)}")
        if weight.dtype == torch.bfloat16:
            state[key] = _round_bf16_stochastic(weight.float() + delta, generator)
        else:
            state[key] = weight + delta.to(weight.dtype)

    def _prepare_transformer(self):
        transformer = super()._prepare_transformer()
        contract = self.hyperflow
        if contract is None:
            return transformer
        if self._time_embedder_states is None:
            contract.assert_supports_task(self.task)
            contract.assert_supports_subfolder(self.transformer_subfolder)
            self._time_embedder_states = self._fused_time_embedder_states()
            endpoint = MiniMaxH3TimestepEmbedding(
                in_channels=transformer.time_embedder.linear_1.in_features,
                hidden_dim=transformer.time_embedder.linear_1.out_features,
                out_dim=transformer.time_embedder.linear_2.out_features,
                mesh_device=self.mesh_device,
            )
            endpoint.load_torch_state_dict(self._time_embedder_states["endpoint_time_embedder"])
            transformer.two_time = MiniMaxH3TwoTime(embedder=endpoint, gate=contract.gate)
            transformer.time_embedder.load_torch_state_dict(self._time_embedder_states["time_embedder"])
            logger.info(
                f"hyperflow: {contract.num_forwards} forwards, gate {contract.gate:g}, "
                "both time embedders fused in float32"
            )
        elif not self.coresident:
            transformer.time_embedder.load_torch_state_dict(self._time_embedder_states["time_embedder"])
        return transformer

    def _fused_time_embedder_states(self) -> dict[str, dict[str, torch.Tensor]]:
        """Base `time_embedder` weights plus each embedder's own float32 delta, as two state dicts."""
        base = self._read_checkpoint_tensors([f"time_embedder.{key}" for key in _TIME_EMBEDDER_KEYS])
        deltas = h3_host_deltas(str(self.lora_path), HYPERFLOW_HOST_PREFIXES, scale=self.lora_strength)
        expected = {
            f"{prefix}{key}"
            for prefix in HYPERFLOW_HOST_PREFIXES
            for key in _TIME_EMBEDDER_KEYS
            if key.endswith("weight")
        }
        if set(deltas) != expected:
            raise RuntimeError(f"hyperflow adapter time-embedder targets {sorted(deltas)}, expected {sorted(expected)}")
        states = {}
        for prefix in HYPERFLOW_HOST_PREFIXES:
            state = {key: base[f"time_embedder.{key}"].float().clone() for key in _TIME_EMBEDDER_KEYS}
            for key in _TIME_EMBEDDER_KEYS:
                if key.endswith("weight"):
                    state[key] += deltas[f"{prefix}{key}"]
            states[prefix.rstrip(".")] = state
        return states

    def _read_checkpoint_tensors(self, keys: list[str]) -> dict[str, torch.Tensor]:
        """A few named tensors from the transformer partition, without reading the other 62 GB."""
        directory = self.weights_dir / self.transformer_subfolder
        index = directory / "diffusion_pytorch_model.safetensors.index.json"
        if index.is_file():
            weight_map = json.loads(index.read_text())["weight_map"]
            shards = {key: directory / weight_map[key] for key in keys}
        else:
            shards = {key: directory / "diffusion_pytorch_model.safetensors" for key in keys}
        tensors = {}
        for key, shard in shards.items():
            with safe_open(str(shard), framework="pt", device="cpu") as handle:
                tensors[key] = handle.get_tensor(key)
        return tensors

    def _build_schedulers(self, num_inference_steps: int) -> tuple[MiniMaxH3Scheduler, MiniMaxH3Scheduler]:
        contract = self.hyperflow
        if contract is None or self._warming:
            return super()._build_schedulers(num_inference_steps)
        contract.assert_forwards(num_inference_steps)
        scheduler = MiniMaxH3Scheduler(shift=self.video_shift)
        audio_scheduler = MiniMaxH3Scheduler(shift=self.audio_shift)
        scheduler.set_timesteps(sigmas=contract.modality_sigmas(self.video_shift))
        audio_scheduler.set_timesteps(sigmas=contract.modality_sigmas(self.audio_shift))
        return scheduler, audio_scheduler

    def _step_endpoints(
        self, scheduler: MiniMaxH3Scheduler, audio_scheduler: MiniMaxH3Scheduler
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.hyperflow is None:
            return None
        return self.hyperflow.endpoints(scheduler.sigmas), self.hyperflow.endpoints(audio_scheduler.sigmas)


class MiniMaxH3HyperFlowPipeline(MiniMaxH3TurboPipeline):
    """`MiniMaxH3TurboPipeline` for a HyperFlow adapter only, at the checkpoint's shifts (12 / 3), which
    the adapter's header asserts."""

    @classmethod
    def _default_shifts(cls, task: str) -> tuple[float, float]:
        return VIDEO_SHIFT, AUDIO_SHIFT

    def _check_adapter(self) -> None:
        if self.hyperflow is None:
            raise ValueError(
                f"{self.lora_path} is not a HyperFlow adapter (no `{MARKER_KEY}` header); use the Turbo pipeline"
            )


__all__ = [
    "HYPERFLOW_HOST_PREFIXES",
    "LIGHTX2V_NUM_GRID_POINTS",
    "LIGHTX2V_SHIFTS",
    "TURBO_NUM_FORWARDS",
    "MiniMaxH3HyperFlowPipeline",
    "MiniMaxH3TurboPipeline",
]
