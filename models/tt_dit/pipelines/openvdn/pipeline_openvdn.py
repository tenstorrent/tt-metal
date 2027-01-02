# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""OpenVDN (VDN-MiniMax-H3) text-to-audio-video on a Blackhole mesh: the MiniMax-H3 pipeline with the hybrid-attention
transformer and the VDN checkpoint's weights.

Reference: OpenVDN/vdn-minimax-h3 @e262cb57. Its diffusers path (`src/inference/infer_diffusers.py`) is the stock
MiniMax-H3 modular pipeline with `VDNMiniMaxH3Transformer3DModel` as the transformer, so everything but the transformer
is the H3 pipeline's here too: prompt encoder, packing, schedulers (shifts 12 / 3), VAE and audio decode. The released
8-step checkpoint (`stage-dmd-step-250`) runs at `num_inference_steps=9` (sigma grid points; 8 model evaluations).

The transformer weights are built on the host the way `VDNMiniMaxH3Transformer3DModel.from_pretrained` builds them:
the H3 base transformer (bf16), the checkpoint's linear-branch tensors, then each LoRA adapter in the spec's order
folded in as `W += B @ A` (scale 1: alpha equals rank in both released adapters), the delta in fp32 and added in the
weight's dtype. The adapters' `attn.orig.*` targets are the H3 attention's own weights.

`weights_dir` is an H3 diffusers snapshot (transformer, text_encoder, tokenizer, processor, vae, audio_vae, schedulers;
the VDN repo's `h3-base/` plus MiniMax-H3's text encoder); `checkpoint_dir` is one VDN checkpoint, e.g.
`<vdn repo>/stage-dmd-step-250`.

Eager and unbucketed by default (a traced denoise is opt-in), no dynamic length; `create_pipeline(warmup=True)` warms
the served shapes for a server (`resolve_openvdn_preset`, `_warmup_on_init`). Coresident (every stage stays loaded
across requests): the hybrid layers never gather the whole hidden state, so it fits. The packed sequence goes to the
transformer frame-aligned (see `_denoise`).
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
from pathlib import Path

import torch

import ttnn
from models.common.utility_functions import is_blackhole

from ...models.transformers.openvdn.hybrid_attention_openvdn import HybridLayout
from ...models.transformers.openvdn.transformer_openvdn import OpenVDNTransformer3DModel
from ...utils import cache
from ..minimax_h3.packing import MiniMaxH3PackedSequence
from ..minimax_h3.pipeline_minimax_h3 import MiniMaxH3Output, MiniMaxH3Pipeline
from ..minimax_h3.policy import get_num_frames, resolve_canvas_size

#: Model evaluations the released DMD checkpoint was distilled for; `num_inference_steps` is one more.
OPENVDN_NUM_FORWARDS = 8
OPENVDN_NUM_INFERENCE_STEPS = OPENVDN_NUM_FORWARDS + 1

#: The request shapes a server deploys: the measured ones (t2va, 16:9 at 768p, 5 s). Warmup compiles each,
#: so no served request compiles; 10 s and 15 s and the other ratios are unmeasured (15 s is 3x the rows).
OPENVDN_SERVED_ASPECT_RATIOS = ((16, 9),)
OPENVDN_SERVED_DURATIONS_S = (5,)
#: Prompt lengths (tokens) warmup runs, one per 64-row class of the head globals; longer prompts compile on first use.
OPENVDN_WARMUP_PROMPT_TOKENS = tuple(range(1, 514, 64))

# Per-mesh-shape serving defaults over `MiniMaxH3Pipeline`'s own preset for the shape (axes, links, topology),
# Blackhole only. Eager and unbucketed: the frame-aligned length is the bucket (`_select_bucket`). A traced denoise
# (about 6 % faster per step, same output) is opt-in, with the persistent CCL buffers it needs.
_PRESETS_BH: dict[tuple[int, ...], dict] = {
    (4, 8): dict(
        dynamic_length=False,
        bucket_denoise=False,
        trace_denoise=False,
        trace_audio=False,
        use_persistent_ccl_buffers=False,
        dit_fsdp=False,
        # Every stage stays loaded (fits at 5 s on the 4x8, and halves the request time against reloading).
        coresident=True,
        # The tests warm themselves; a server passes warmup=True.
        warmup=False,
    ),
}

#: Device memory a traced denoise needs reserved on the 4x8.
OPENVDN_TRACE_REGION_BYTES = 1_175_000_000


def resolve_openvdn_preset(mesh_shape: tuple[int, ...]) -> dict:
    """The OpenVDN serving defaults for this mesh shape; only the Blackhole Galaxy 4x8 has run."""
    if not is_blackhole():
        raise NotImplementedError(f"OpenVDN has run on Blackhole only; this device reports {ttnn.get_arch_name()!r}")
    preset = _PRESETS_BH.get(tuple(mesh_shape))
    if preset is None:
        raise ValueError(f"no OpenVDN preset for mesh shape {tuple(mesh_shape)}; known shapes are {list(_PRESETS_BH)}")
    return dict(preset)


# The transform configuration this port implements (`stage-*/diffusers/config.json`, `vdn.transform`).
_SUPPORTED_TRANSFORM = {
    "anchor_frames": "both",
    "enable_softmax_gate": True,
    "linear_attention": {
        "a_fp32": True,
        "bridge": "alpha",
        "delta_rule": "vdn_solve",
        "enable_text_state": True,
        "short_conv": {"targets": ["k", "v"]},
    },
}


def _check_transform(transform: dict, head_dim: int) -> None:
    for key, value in _SUPPORTED_TRANSFORM.items():
        if key == "linear_attention":
            for sub, expected in value.items():
                if transform[key][sub] != expected:
                    raise NotImplementedError(f"vdn transform linear_attention.{sub}={transform[key][sub]!r}")
        elif transform[key] != value:
            raise NotImplementedError(f"vdn transform {key}={transform[key]!r}")
    if transform["linear_attention"]["linear_head_dim"] != head_dim:
        raise NotImplementedError("the linear branch's head_dim must equal the attention head_dim")


def checkpoint_weights_id(checkpoint_dir: Path, vdn_spec: dict) -> str:
    """Names the content of a VDN checkpoint's transformer weights for the converted-weight cache: its config, the
    linear-branch tensors and the adapters (`utils.cache.checkpoint_id`), so two checkpoints in directories of the same
    name, or one whose files changed, do not share an entry."""
    files = [checkpoint_dir / "diffusers" / "config.json", checkpoint_dir / vdn_spec["branch"]]
    files += [checkpoint_dir / adapter for adapter in vdn_spec["adapters"]]
    return cache.checkpoint_id(*files)


def hybrid_layout(layout: MiniMaxH3PackedSequence) -> HybridLayout:
    """The hybrid layers' view of a packed sequence, as the model repo's `_layout` derives it: the target video rows
    are the trailing contiguous run of `video_indices`, their (h, w) rotary coordinates the frame grid."""
    video = layout.video_indices
    breaks = (video[1:] != video[:-1] + 1).nonzero()
    target = video[int(breaks[-1]) + 1 :] if breaks.numel() else video
    grid = layout.position_ids[target, 1:]
    frame_height, frame_width = torch.unique(grid[:, 0]).numel(), torch.unique(grid[:, 1]).numel()
    per_frame = frame_height * frame_width
    if target.numel() % per_frame:
        raise ValueError(f"{target.numel()} target video rows do not fill {frame_height}x{frame_width} frames")
    text = layout.text_indices
    if text.numel() and not torch.equal(text, torch.arange(int(text[0]), int(text[0]) + text.numel())):
        raise ValueError("the prompt rows must be contiguous")
    return HybridLayout(
        seq_len=layout.sequence_length,
        video_start=int(target[0]),
        num_frames=target.numel() // per_frame,
        frame_height=frame_height,
        frame_width=frame_width,
        text_start=int(text[0]) if text.numel() else 0,
        text_len=text.numel(),
    )


class OpenVDNPipeline(MiniMaxH3Pipeline):
    """`t2va` (and `fl2va`) with the VDN transformer. Build with `create_pipeline`."""

    def __init__(self, *, checkpoint_dir: str | os.PathLike, **kwargs) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.vdn_spec = json.loads((self.checkpoint_dir / "diffusers" / "config.json").read_text())["vdn"]
        self.merged_adapter_pairs: int | None = None
        self.branch_tensors: int | None = None
        # The layouts a traced denoise has run (compiled and made their constants for); see `_denoise`.
        self._warm_layouts: set[HybridLayout] = set()
        if kwargs.get("task", "t2va") != "t2va":
            raise NotImplementedError("OpenVDN releases t2va/fl2va checkpoints only")
        super().__init__(**kwargs)

    @classmethod
    def create_pipeline(
        cls,
        *,
        mesh_device: ttnn.MeshDevice,
        checkpoint_dir: str | os.PathLike,
        weights_dir: str | os.PathLike | None = None,
        **kwargs,
    ) -> OpenVDNPipeline:
        """`MiniMaxH3Pipeline.create_pipeline` with this mesh shape's OpenVDN preset (`resolve_openvdn_preset`).

        A kwarg that is None takes the preset's value, so a server can pass its optional settings through unchanged.
        `checkpoint_dir` is a VDN checkpoint (e.g. `stage-dmd-step-250`); `weights_dir`, the base H3 weights, falls
        back to the H3 pipeline's own lookup. A traced denoise also turns on the persistent CCL buffers and
        needs `OPENVDN_TRACE_REGION_BYTES` reserved when the mesh is opened.
        """
        settings = resolve_openvdn_preset(tuple(mesh_device.shape))
        settings.update({key: value for key, value in kwargs.items() if value is not None})
        if settings["trace_denoise"] and kwargs.get("use_persistent_ccl_buffers") is None:
            settings["use_persistent_ccl_buffers"] = True
        return super().create_pipeline(
            mesh_device=mesh_device,
            weights_dir=weights_dir,
            checkpoint_dir=checkpoint_dir,
            **settings,
        )

    def __call__(
        self, prompt: str, *, num_inference_steps: int = OPENVDN_NUM_INFERENCE_STEPS, **kwargs
    ) -> MiniMaxH3Output:
        """`MiniMaxH3Pipeline.__call__`, by default at the schedule the released checkpoint was distilled for."""
        return super().__call__(prompt, num_inference_steps=num_inference_steps, **kwargs)

    def _warmup_on_init(self) -> None:
        """Quiet two-step generations at each served shape, one per prompt-length class in
        `OPENVDN_WARMUP_PROMPT_TOKENS`, so a served request of that size compiles nothing. The prompt rows are the
        head globals, padded to 64 rows, so each 64-token step is its own set of programs. A traced denoise runs
        the last class twice: the first run compiles, the second captures (other classes recapture on first use).
        The H3 warmup's forced rungs do not apply: the frame-aligned length is the bucket. Logs the DRAM in use after
        each class: an untraced denoise frees its per-length buffers (`_denoise`), so it stays flat."""
        self._log_dram("OpenVDN warmup start")
        for aspect_ratio in OPENVDN_SERVED_ASPECT_RATIOS:
            height, width = resolve_canvas_size(*aspect_ratio)
            for duration in OPENVDN_SERVED_DURATIONS_S:
                request = dict(num_frames=get_num_frames(duration), height=height, width=width, num_inference_steps=2)
                lengths = list(OPENVDN_WARMUP_PROMPT_TOKENS)
                if self.trace_denoise:
                    lengths.append(lengths[-1])
                for tokens in lengths:
                    with self.quiet():
                        self(self._filler_prompt(tokens), **request)
                    self._log_dram(f"OpenVDN warmup {aspect_ratio[0]}:{aspect_ratio[1]} {duration} s {tokens} tokens")
        self._host_log(f"OpenVDN warmup done: {self.mesh_device.num_program_cache_entries()} programs cached")

    def _log_dram(self, label: str) -> None:
        view = ttnn.get_memory_view(self.mesh_device, ttnn.BufferType.DRAM)
        mib = 1 << 20
        self._host_log(
            f"{label}: DRAM per bank {view.total_bytes_allocated_per_bank // mib} MiB in use, "
            f"{view.total_bytes_free_per_bank // mib} MiB free, largest free block "
            f"{view.largest_contiguous_bytes_free_per_bank // mib} MiB"
        )

    # ------------------------------------------------------------------ transformer

    #: Bump whenever the transformer's device parameters change (names or layout), so a weight cache written by
    #: earlier code is not loaded.
    PARAMETERS_VERSION = 1

    def _dit_weight_mode(self) -> str:
        checkpoint = f"{self.checkpoint_dir.name}_{checkpoint_weights_id(self.checkpoint_dir, self.vdn_spec)}"
        return f"{super()._dit_weight_mode()}_openvdn_{checkpoint}_p{self.PARAMETERS_VERSION}"

    def _build_transformer(self) -> OpenVDNTransformer3DModel:
        config = {k: v for k, v in self.transformer_config.items() if k not in ("rope_freq_dim", "rope_theta")}
        config["patch_size"] = tuple(config["patch_size"])
        transform = self.vdn_spec["transform"]
        _check_transform(transform, config["attention_head_dim"])
        self._host_log(
            f"building the {config['num_layers']}-layer OpenVDN transformer ({self.checkpoint_dir.name}), "
            f"TP={self.tp_factor}/SP={self.sp_factor}"
        )
        return OpenVDNTransformer3DModel(
            **config,
            radius=transform["softmax_attention"]["radius"],
            chunk=transform["softmax_attention"]["chunk"],
            anchor_frames=transform["anchor_frames"],
            enable_text_state=transform["linear_attention"]["enable_text_state"],
            mesh_device=self.mesh_device,
            ccl_manager=self.ccl_manager,
            parallel_config=self.dit_parallel_config,
            is_fsdp=self.dit_fsdp,
            kv_gather_capacity=self.kv_gather_capacity,
            dynamic_length=self.dynamic_length,
            agmm_mode=self.agmm_mode,
            ff1_output_dtype=self.ff1_output_dtype,
        )

    def _read_safetensors(self, subfolder: str) -> dict[str, torch.Tensor]:
        state = super()._read_safetensors(subfolder)
        if subfolder != self.transformer_subfolder:
            return state
        from safetensors.torch import load_file

        branch = load_file(str(self.checkpoint_dir / self.vdn_spec["branch"]))
        clash = sorted(set(branch) & set(state))
        if clash:
            raise RuntimeError(f"linear-branch keys already in the base checkpoint, e.g. {clash[:4]}")
        state.update({k: v.to(torch.bfloat16) for k, v in branch.items()})
        self.branch_tensors = len(branch)

        merged = 0
        for adapter in self.vdn_spec["adapters"]:
            lora = load_file(str(self.checkpoint_dir / adapter))
            for name, a in lora.items():
                if ".lora_A." not in name:
                    continue
                b = lora[name.replace(".lora_A.", ".lora_B.")]
                target = name.split(".lora_A.")[0].replace(".attn.orig.", ".attn.") + ".weight"
                if target not in state:
                    raise KeyError(f"adapter {adapter}: target {target} is not in the transformer checkpoint")
                weight = state[target]
                delta = b.float() @ a.float()
                if delta.shape != weight.shape:
                    raise ValueError(f"adapter {adapter}: {target} delta {tuple(delta.shape)} != {tuple(weight.shape)}")
                state[target] = weight + delta.to(weight.dtype)
                merged += 1
        self.merged_adapter_pairs = merged
        self._host_log(
            f"OpenVDN weights: {len(branch)} linear-branch tensors, {merged} LoRA pairs merged from "
            f"{len(self.vdn_spec['adapters'])} adapters"
        )
        return state

    # ------------------------------------------------------------------ frame-aligned packing
    #
    # The packed sequence goes to the transformer in the frame-aligned order (`HybridLayout.aligned_rows`): the head
    # globals padded to a multiple of 64 rows, each frame to its own slot, so the hybrid layers run their window and
    # linear branch on each device's own rows. The H3 assembly gathers rows by index, so only the indices change: pad
    # rows read source row 0 and copy the metadata (rotary position, modality tag) of the real row before them; the
    # output indices pick the real rows.

    def _denoise(self, transformer, layout, *args, **kwargs):
        hybrid = hybrid_layout(layout)
        self._aligned_rows, total = hybrid.aligned_rows(self.sp_factor)
        layout = _aligned_packed_sequence(layout, self._aligned_rows, total)
        # Untraced and unbucketed (the 4x8 preset), every prompt-length class is its own sequence length, and the
        # device state cached per length would stay resident for good: the sparse ring SDPA's K/V gather pair (keyed
        # by shape, no capacity) and the hybrid layers' masks, windows and per-length buffers, enough to fill the
        # 4x8's DRAM over the warmup classes. So the layers keep only the current layout's state, and the gather
        # buffers this denoise allocates are freed when it returns. A traced denoise keeps everything its captures
        # replay.
        transient = not self.trace_denoise and self.kv_gather_capacity is None
        if transient:
            transformer.release_layout_state(keep=hybrid)
        if self.trace_denoise:
            # The H3 denoise traces a length once it is warm (has run once). The hybrid layers' programs and constants
            # are the layout's, so a layout not run yet is cold whatever the length: it runs eagerly first.
            rung = self._padded_length(total)
            state = self._buckets.get(rung) if self.bucket_denoise else self._request_state
            if state is not None:
                state.warm = hybrid in self._warm_layouts
        transformer.set_layout(hybrid)
        try:
            with self.ccl_manager.transient_ping_pong_buffers() if transient else contextlib.nullcontext():
                result = super()._denoise(transformer, layout, *args, **kwargs)
            self._warm_layouts.add(hybrid)
            return result
        finally:
            transformer.set_layout(None)
            self._aligned_rows = None

    # The frame-aligned row order of the denoise in progress, None outside it. The H3 base class calls the three
    # hooks below from inside `_denoise` with fixed signatures, so they read it here rather than as an argument.
    _aligned_rows: torch.Tensor | None = None

    def _assembly_indices(self, condition_spec, caps, l_len, a_len, v_len, rung, vsa_geometry=None):
        if self._aligned_rows is None:
            return super()._assembly_indices(condition_spec, caps, l_len, a_len, v_len, rung, vsa_geometry)
        assert vsa_geometry is None
        # The logical order, as `MiniMaxH3Pipeline._assembly_indices` builds it, then moved to the aligned rows.
        src = self._assembly_source_offsets(caps)
        logical = [torch.arange(l_len)]
        cursors = {"video": 0, "audio": 0}
        for modality, rows in condition_spec:
            base = src[f"condition_{modality}"] + cursors[modality]
            cursors[modality] += rows
            logical.append(torch.arange(base, base + rows))
        logical.append(torch.arange(src["audio"], src["audio"] + a_len))
        logical.append(torch.arange(src["video"], src["video"] + v_len))
        logical = torch.cat(logical).to(torch.int32)
        indices = torch.zeros(rung, dtype=torch.int32)
        indices[self._aligned_rows] = logical
        if self._shard_assembly_indices:
            return self._row_indices(indices, rung)
        return self._replicated_indices(indices)

    def _select_bucket(self, seq_len: int) -> int:
        # The aligned length is already a multiple of 64 * SP and the hybrid layers take exactly it, so a traced
        # (bucketed) denoise runs at that length rather than the ladder's next rung.
        if self._aligned_rows is None:
            return super()._select_bucket(seq_len)
        return self._padded_length(seq_len)

    def _output_indices(self, start, count, capacity, vsa_geometry=None):
        if self._aligned_rows is None:
            return super()._output_indices(start, count, capacity, vsa_geometry)
        assert vsa_geometry is None
        rows = self._aligned_rows.to(torch.int32)
        indices = torch.full((capacity,), int(rows[start]), dtype=torch.int32)
        indices[:count] = rows[start : start + count]
        return self._replicated_indices(indices)


def _aligned_packed_sequence(
    layout: MiniMaxH3PackedSequence, rows: torch.Tensor, total: int
) -> MiniMaxH3PackedSequence:
    """`layout` with its rows at `rows` of a `total`-row sequence; every pad row copies the metadata of the real row
    before it."""
    valid = torch.zeros(total, dtype=torch.bool)
    valid[rows] = True
    source = (torch.cumsum(valid.long(), 0) - 1).clamp(min=0)
    return dataclasses.replace(
        layout,
        sequence_length=total,
        position_ids=layout.position_ids[source],
        token_tags=layout.token_tags[source],
        video_indices=rows[layout.video_indices],
        audio_indices=rows[layout.audio_indices],
        text_indices=rows[layout.text_indices],
    )


__all__ = [
    "OPENVDN_NUM_FORWARDS",
    "OPENVDN_NUM_INFERENCE_STEPS",
    "OPENVDN_SERVED_ASPECT_RATIOS",
    "OPENVDN_SERVED_DURATIONS_S",
    "OPENVDN_TRACE_REGION_BYTES",
    "OpenVDNPipeline",
    "hybrid_layout",
    "resolve_openvdn_preset",
]
