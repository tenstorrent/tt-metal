# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 with a lightx2v Turbo distillation adapter merged into the transformer weights.

The adapter is a plain low-rank delta over the attention and feed-forward weights, so the generation
path is the base pipeline's: same packing, schedulers, VAE and audio decode. What changes is the
transformer's weights, the step count the caller asks for, and for some files the video shift.
Those three travel together here rather than as switches on the base class.

The adapter is merged on host in float32 and rounded to bfloat16 stochastically: its deltas are mostly
below half a bfloat16 ulp of the weights, so a round-to-nearest merge would drop them.

A Turbo file publishes no sampling contract in its header. The caller supplies the step count, and
`num_inference_steps` counts sigma grid points, so a 4-forward adapter runs at 5 and an 8-forward one
at 9. `video_shift` defaults to the file's (`weights_minimax_h3.ADAPTER_VIDEO_SHIFTS`: 6 for the files listed
there against the checkpoint's 12): a wrong shift is a valid schedule over the wrong grid.

A HyperFlow file does publish a contract (see `hyperflow_minimax_h3`): its own sigma grid, and
interval `(t, r)` conditioning through a second, adapted time embedder. The step count then comes
from the file and any other is refused, except during warmup, whose output is discarded and which
keeps its short schedule. Both time embedders are float32 on device and the file ships their adapters
in float32, so they are fused in float32 and never rounded to bfloat16.
"""

from __future__ import annotations

import copy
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
from ...utils import cache
from .hyperflow_minimax_h3 import MiniMaxH3HyperFlow
from .packing import MiniMaxH3PackedSequence
from .pipeline_minimax_h3 import AUDIO_SHIFT, VIDEO_SHIFT, MiniMaxH3Pipeline, _step_cache_threshold
from .policy import SOL_PRESET_TASK
from .scheduler import MiniMaxH3Scheduler, shift_sigmas
from .sound_column import (
    SoundColumnGeometry,
    build_sound_column_geometry,
    load_sound_column,
    row_counts,
    sound_column_length,
)
from .weights_minimax_h3 import LORA_PATH_ENV, SOUND_LORA_PATH_ENV, resolve_adapter_settings

#: Forward counts the published adapters were distilled for; `num_inference_steps` is one more.
TURBO_NUM_FORWARDS = (4, 8)

#: A HyperFlow file's float32 targets: the base time embedder and the endpoint copy it adds.
HYPERFLOW_HOST_PREFIXES = ("time_embedder.", "endpoint_time_embedder.")
_TIME_EMBEDDER_KEYS = ("linear_1.weight", "linear_1.bias", "linear_2.weight", "linear_2.bias")

#: With the sound's own column, the share of the given pictures' rows that may sit beside the sound in a clip's first
#: steps, which set its colours: the other rows are the picture model's.
_FIRST_GIVEN_SHARE = 1 / 8

#: The LightX2V 4-step adapters, by file stem: the `policy.SOL_PRESETS` entry of each.
LIGHTX2V_SOL_PRESETS = {
    "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16": "lightx2v",
    "minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16": "lightx2v-ref",
}


def bundle_base_timesteps(lora_path: Path) -> tuple[int, ...] | None:
    """The trained rungs of a FastVideo FastH3 bundle (`<root>/<variant>/adapter_model.safetensors` with the
    bundle's `adapter_manifest.json` at `<root>`), or None for any other adapter."""
    manifest = lora_path.parent.parent / "adapter_manifest.json"
    if not manifest.is_file():
        return None
    bundle = json.loads(manifest.read_text())
    variant = f"{lora_path.parent.name}/{lora_path.name}"
    if bundle.get("schema_version") != "fasth3-lora-bundle-v1" or all(
        entry["adapter_path"] != variant for entry in bundle["variants"]
    ):
        return None
    return tuple(int(step) for step in bundle["sampling"]["base_timesteps"])


def bundle_sigmas(base_timesteps: tuple[int, ...], shift: float) -> torch.Tensor:
    """FastVideo's DMD grid: the rungs over 1000 plus the terminal 0, pushed through one modality's shift."""
    return shift_sigmas(torch.tensor([*base_timesteps, 0], dtype=torch.float32) / 1000, shift)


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
    1.0 runs the adapter as trained. A FastVideo FastH3 bundle adapter takes its step grid from the bundle's
    `adapter_manifest.json`. `sound_lora_path` gives the sound rows a model of their own (`SOUND_LORA_PATH_ENV`).
    """

    sound_lora_path: Path | None = None
    _sound_lora_digest: str | None = None

    def __init__(
        self,
        *,
        lora_path: str | os.PathLike,
        lora_strength: float = 1.0,
        sound_lora_path: str | os.PathLike | None = None,
        **kwargs,
    ) -> None:
        settings = resolve_adapter_settings(
            lora_path=lora_path,
            lora_strength=lora_strength,
            video_shift=kwargs.get("video_shift"),
            audio_shift=kwargs.get("audio_shift"),
            default_video_shift=VIDEO_SHIFT,
            default_audio_shift=AUDIO_SHIFT,
        )
        self.lora_path: Path = settings.lora_path
        self.lora_strength = float(lora_strength)
        self._lora_digest = _file_digest(self.lora_path)
        if sound_lora_path:
            self.sound_lora_path = Path(sound_lora_path)
            self._sound_lora_digest = _file_digest(self.sound_lora_path)
        # Stay None when the transformer loads from the weight cache, which skips `_read_transformer_state`.
        self.merged_targets: int | None = None
        self.merged_dense: int | None = None
        self.merged_sets: int | None = None
        self._time_embedder_states: dict[str, dict[str, torch.Tensor]] | None = None
        with safe_open(str(self.lora_path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata()
        kwargs["video_shift"], kwargs["audio_shift"] = settings.video_shift, settings.audio_shift
        self.hyperflow = MiniMaxH3HyperFlow.from_adapter_metadata(
            metadata, video_shift=settings.video_shift, audio_shift=settings.audio_shift
        )
        super().__init__(**kwargs)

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
        sound_lora_path: str | os.PathLike | None = None,
        **kwargs,
    ) -> MiniMaxH3TurboPipeline:
        """`lora_path`, `lora_strength`, `video_shift`, `audio_shift` and `sound_lora_path` fall back to
        `MINIMAX_H3_LORA_PATH`, `MINIMAX_H3_LORA_STRENGTH`, `MINIMAX_H3_VIDEO_SHIFT`, `MINIMAX_H3_AUDIO_SHIFT` and
        `MINIMAX_H3_SOUND_LORA_PATH`.

        Everything else is `MiniMaxH3Pipeline.create_pipeline`'s.
        """
        settings = resolve_adapter_settings(
            lora_path=lora_path,
            lora_strength=lora_strength,
            video_shift=video_shift,
            audio_shift=audio_shift,
            default_video_shift=VIDEO_SHIFT,
            default_audio_shift=AUDIO_SHIFT,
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
            sound_lora_path=sound_lora_path or os.environ.get(SOUND_LORA_PATH_ENV),
            **kwargs,
        )

    @property
    def base_timesteps(self) -> tuple[int, ...] | None:
        # Read from `lora_path` on each use: serving swaps the adapter on a live pipeline without `__init__`.
        return bundle_base_timesteps(self.lora_path)

    def __call__(self, prompt: str, *, num_inference_steps: int | None = None, **kwargs):
        """`num_inference_steps=None` takes a HyperFlow adapter's or a FastH3 bundle's own grid; a plain
        Turbo adapter publishes none, so it keeps the base pipeline's default."""
        if num_inference_steps is None and self.hyperflow is not None:
            num_inference_steps = self.hyperflow.num_grid_points
        elif num_inference_steps is None and (rungs := self.base_timesteps) is not None:
            num_inference_steps = len(rungs) + 1
        if num_inference_steps is not None:
            kwargs["num_inference_steps"] = num_inference_steps
        return super().__call__(prompt, **kwargs)

    def _dit_weight_mode(self) -> str:
        mode = f"{super()._dit_weight_mode()}_{self.lora_path.stem}_{self._lora_digest[:12]}_x{self.lora_strength!r}"
        # Apart from the caches written before the adapter was merged onto a single file: those hold the file alone.
        return mode if self.transformer_file is None else f"{mode}_merged"

    def _lowres_weights(self) -> str | None:
        # The adapter as its clips were judged: at its own strength, over the plain weights. A job with a voice goes by
        # the sound's adapter, the reference model's.
        judged = self.lora_strength == 1.0 and self.transformer_file is None
        return (self._sound_lora_digest or self._lora_digest) if judged else None

    def _read_transformer_state(self) -> dict[str, torch.Tensor]:
        state = super()._read_transformer_state()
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
            source = self.transformer_file or self.transformer_subfolder
            raise KeyError(f"turbo adapter target {key} is not in the {source} checkpoint")
        if weight.shape != delta.shape:
            raise ValueError(f"turbo adapter target {key}: delta {tuple(delta.shape)} != {tuple(weight.shape)}")
        if weight.dtype == torch.bfloat16:
            state[key] = _round_bf16_stochastic(weight.float() + delta, generator)
        else:
            state[key] = weight + delta.to(weight.dtype)

    def _prepare_transformer(self):
        contract = self.hyperflow
        if contract is not None and self.transformer_file is not None:
            # Refused before the weights load. Both time embedders are fused onto the folder's, and a pruned file
            # has a table in their place.
            raise ValueError(
                f"hyperflow adapter {self.lora_path.name} cannot run on the single transformer file "
                f"{self.transformer_file}: it needs a checkpoint folder with a time embedder"
            )
        self._check_sound_column()
        transformer = super()._prepare_transformer()
        self._prepare_sound_column(transformer)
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

    def _task_subfolder(self, task: str) -> str:
        return super()._task_subfolder("t2va" if self.sound_lora_path is not None else task)

    def _check_sound_column(self) -> None:
        """Raises, before the weights load, where the sound rows cannot have a column of their own."""
        if self.sound_lora_path is None:
            return
        refused = {
            f"task {self.task}, not ref2va": self.task != "ref2va",
            f"the {self.transformer_subfolder} partition for the picture": self.transformer_subfolder != "transformer",
            "a traced denoise": self.trace_denoise,
            "weights split over the sequence axis (dit_fsdp)": self.dit_fsdp,
            f"{self.sp_factor} sequence column": self.sp_factor < 2,
            "a single transformer file": self.transformer_file is not None,
            "a HyperFlow adapter": self.hyperflow is not None,
            "VSA": self.vsa_config is not None,
            "Sol-Attn (H3_SOL_ATTN)": self._requested_sol_schedule() is not None,
            "a step cache (MINIMAX_H3_STEP_CACHE)": _step_cache_threshold() != 0,
        }
        if why := [reason for reason, holds in refused.items() if holds]:
            raise ValueError(f"{SOUND_LORA_PATH_ENV} does not run with {', '.join(why)}")

    def _sound_pipeline(self) -> MiniMaxH3TurboPipeline:
        """This pipeline with the sound's adapter as its own, to name that model's weights; nothing touches the
        device."""
        sound = copy.copy(self)
        sound.sound_lora_path = sound._sound_lora_digest = None
        sound.lora_path, sound._lora_digest, sound.lora_strength = self.sound_lora_path, self._sound_lora_digest, 1.0
        sound.transformer_subfolder = sound._task_subfolder(self.task)
        return sound

    def _prepare_sound_column(self, transformer, read=None) -> None:
        """Put the sound model's weights on the last column of a transformer that has just loaded the picture model's,
        here or in the server, which may give them itself (`load_sound_column`'s `read`). The weights' next eviction
        drops them."""
        held, asked = getattr(transformer, "sound_column", None), self._sound_lora_digest
        if held == asked:
            return
        if held is not None:
            raise RuntimeError(f"the transformer's last column holds the sound weights of {held[:12]}: load it again")
        spec = self._sound_pipeline()._transformer_spec()
        keys = ("model_name", "subfolder", "parallel_config", "mesh_shape", "mesh_device")
        leaf = cache.model_cache_dir(**{key: spec[key] for key in keys}, required=False)
        if leaf is None:
            raise ValueError(f"{SOUND_LORA_PATH_ENV} reads its weights from the weight cache: set TT_DIT_CACHE_DIR")
        if not cache._cache_is_complete(leaf, transformer, None):
            # Written once, through the transformer itself.
            transformer.deallocate_weights()
            try:
                cache.load_model(transformer, **spec)
            finally:
                transformer.deallocate_weights()
            super()._prepare_transformer()
        try:
            load_sound_column(transformer, leaf, sp_axis=self.sp_axis, ccl_manager=self.ccl_manager, read=read)
        except BaseException:
            transformer.deallocate_weights()  # half of each model: never served
            raise
        if not hasattr(transformer, "sound_column"):
            transformer.register_eviction_hook(lambda: setattr(transformer, "sound_column", None))
        transformer.sound_column = asked
        self._host_log(f"sound rows: {self.sound_lora_path.name} on the last of {self.sp_factor} columns")

    def sound_column_fits(self, prompt: int, given: int, picture: int, sound: int) -> bool:
        """Whether a request of these counts of rows (`sound_column.row_counts`) runs with the sound's own column."""
        length = sound_column_length(prompt, given, picture, sound, self.sp_factor, _FIRST_GIVEN_SHARE)
        return self.max_sequence_length is None or length <= self.max_sequence_length

    def _sound_column_geometry(
        self, layout: MiniMaxH3PackedSequence, after_lowres: bool = False
    ) -> SoundColumnGeometry | None:
        # Warmup forces a length to compile its programs, which are the packed order's; its clip is thrown away.
        if self.sound_lora_path is None or self._force_bucket is not None or self._force_pad_to is not None:
            return None
        share = 1 if after_lowres else _FIRST_GIVEN_SHARE
        padded_len = sound_column_length(*row_counts(layout), self.sp_factor, share)
        if self.max_sequence_length is not None and padded_len > self.max_sequence_length:
            raise ValueError(f"{padded_len} rows with the sound's own column are over {self.max_sequence_length}")
        return build_sound_column_geometry(layout, sp_factor=self.sp_factor, padded_len=padded_len)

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

    def _build_schedulers(self, num_inference_steps: int) -> tuple[MiniMaxH3Scheduler, MiniMaxH3Scheduler]:
        contract = self.hyperflow
        rungs = self.base_timesteps if contract is None else None
        if (contract is None and rungs is None) or self._warming:
            return super()._build_schedulers(num_inference_steps)
        scheduler = MiniMaxH3Scheduler(shift=self.video_shift)
        audio_scheduler = MiniMaxH3Scheduler(shift=self.audio_shift)
        if contract is None:
            if num_inference_steps != len(rungs) + 1:
                raise ValueError(
                    f"this FastH3 bundle runs {len(rungs)} forwards "
                    f"(num_inference_steps {len(rungs) + 1}), got {num_inference_steps}"
                )
            scheduler.set_timesteps(sigmas=bundle_sigmas(rungs, self.video_shift))
            audio_scheduler.set_timesteps(sigmas=bundle_sigmas(rungs, self.audio_shift))
            return scheduler, audio_scheduler
        contract.assert_forwards(num_inference_steps)
        scheduler.set_timesteps(sigmas=contract.modality_sigmas(self.video_shift))
        audio_scheduler.set_timesteps(sigmas=contract.modality_sigmas(self.audio_shift))
        return scheduler, audio_scheduler

    def _step_endpoints(
        self, scheduler: MiniMaxH3Scheduler, audio_scheduler: MiniMaxH3Scheduler
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.hyperflow is None:
            return None
        return self.hyperflow.endpoints(scheduler.sigmas), self.hyperflow.endpoints(audio_scheduler.sigmas)

    def _sol_preset(self) -> str | None:
        preset = "hyperflow" if self.hyperflow is not None else LIGHTX2V_SOL_PRESETS.get(self.lora_path.stem)
        # An adapter's preset is unmeasured on any task but its own, by `H3_SOL_ATTN=1` too.
        return preset if SOL_PRESET_TASK.get(preset, "t2va") == self.task else None


__all__ = ["HYPERFLOW_HOST_PREFIXES", "TURBO_NUM_FORWARDS", "MiniMaxH3TurboPipeline"]
