# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Kimi-K3 media module for the encoder service.

The service loads the class by import path (`models.experimental.kimi_k3_moonvit_v2.service.media:KimiK3Media`),
builds it with the checkpoint's config.json and calls only the members below. The media key, the store, request
limits, image and video decoding and batching belong to the service; this module enforces only the model's own rules,
in `prepare`.

Two kinds of media: an image (`K3Image`), resized to `in_patch_limit` patches, and a video (`K3Video`), whose
decoded frames are sampled, resized to `in_patch_limit_each_frame` patches each and grouped in chunks of up to 4 frames
(`tt/video_prep.py`). The kind decides the resize: a frame is resized to a quarter of an image's patches, so the item
carries its kind as its type, not as the shape of its pixels. A video is one item: one prompt, one slot, every chunk's
tokens back to back.

The encoder runs on a (1, 4) ring of Blackhole chips, since attention is ring attention. Every image is padded to
`max_patches` (73,728) patch rows and `logical_n` is a device tensor, so one encoder trace captured in `load` (patch
embed through the final norm, `TT_MoonViT_Vision_Model.encode`) serves every image size. The merger and projector
(`merge_and_project`) depend on the grid's frame count t, 1 for an image and up to `pos_emb_time` for a video chunk,
so `load` captures one small merge-and-project trace per t, each reading the encoder trace's output; encode replays
the encoder trace, then the merge-and-project trace of the item's t (`tt/trace.py:ModelTraces`). Only the encoder
trace has collectives (ring attention).

ttnn is imported only where the chips are used, in `device_params` and `load`: `prepare`, `expansion` and
`stored_nbytes` must also run in a process without ttnn. With the option `stub_embeddings`, `load` and `encode` write
seeded stand-in embeddings and use no chip, so the service and the prefill side can be tested without a ring.

The constructor builds Kimi's tokenizer (`KimiTokenizer`; it needs `tiktoken`) from data files of a local checkpoint folder,
its `weights_path` argument or else $KIMI_K3_HF_MODEL (`tokenizer_source`), and never downloads it. `expansion` uses
it to tokenize each item's prompt. Each folder is loaded once per process.

The service must not call `load`, `encode` or `close` from several threads at once: they share the device inputs and
the captured traces.
"""

from __future__ import annotations

import base64
import functools
import gc
import hashlib
import json
import os
import traceback
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image

from models.experimental.kimi_k3_moonvit_v2.reference.checkpoint import CHECKPOINT_ENV
from models.experimental.kimi_k3_moonvit_v2.service import format as media_format
from models.experimental.kimi_k3_moonvit_v2.tt.image_prep import resize_array, resize_image
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import RING_SIZE, MoonViTConfig
from models.experimental.kimi_k3_moonvit_v2.tt.video_prep import VideoPlan, chunk_timestamps, plan_video, video_chunks

if TYPE_CHECKING:
    from models.experimental.kimi_k3_moonvit_v2.tt.trace import ModelTraces
    from models.experimental.kimi_k3_moonvit_v2.tt.vision_model import TT_MoonViT_Vision_Model

# The ring is along mesh axis 1.
SP_AXIS = 1
TOKENIZER_FILES = ("tiktoken.model", "tokenizer_config.json")
RESERVED_SPECIAL_TOKENS = 256
PAT_STR = "|".join(
    [
        r"""[\p{Han}]+""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""\p{N}{1,3}""",
        r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
        r"""\s*[\r\n]+""",
        r"""\s+(?!\S)""",
        r"""\s+""",
    ]
)


def tokenizer_source(weights_path: str | None = None) -> str:
    """The local checkpoint folder Kimi's tokenizer is loaded from: `weights_path` if given, else the folder
    $KIMI_K3_HF_MODEL names. Nothing is downloaded: it raises when neither names a folder, or when the folder
    lacks one of TOKENIZER_FILES."""
    source = weights_path or os.environ.get(CHECKPOINT_ENV)
    if not source:
        raise ValueError(f"no checkpoint folder for Kimi's tokenizer: pass weights_path or set ${CHECKPOINT_ENV}")
    missing = [name for name in TOKENIZER_FILES if not os.path.isfile(os.path.join(source, name))]
    if missing:
        raise FileNotFoundError(f"{source} has no {', '.join(missing)}: Kimi's tokenizer needs {TOKENIZER_FILES}")
    return source


class KimiTokenizer:
    """Kimi-K3's tokenizer for the image prompt, built from two data files of the checkpoint folder: `tiktoken.model`
    (the BPE ranks) and `tokenizer_config.json` (the names of the special tokens). It gives the ids of the
    checkpoint's own `tokenization_kimi.py:TikTokenTokenizer.encode` without running that file."""

    def __init__(self, source: str) -> None:
        import tiktoken

        with open(os.path.join(source, "tiktoken.model")) as f:
            ranks = {base64.b64decode(token): int(rank) for token, rank in map(str.split, f.read().splitlines())}
        with open(os.path.join(source, "tokenizer_config.json")) as f:
            names = {int(i): token["content"] for i, token in json.load(f)["added_tokens_decoder"].items()}
        self.special_tokens = {
            names.get(i, f"<|reserved_token_{i}|>"): i for i in range(len(ranks), len(ranks) + RESERVED_SPECIAL_TOKENS)
        }
        self._model = tiktoken.Encoding(
            name="tiktoken.model", pat_str=PAT_STR, mergeable_ranks=ranks, special_tokens=self.special_tokens
        )

    def encode(self, text: str) -> list[int]:
        """Token ids of `text`, with every special token's name encoded as that token."""
        return self._model.encode(text, allowed_special="all")

    def decode(self, ids: list[int]) -> str:
        """The text of `ids`, with every special token written as its name."""
        return self._model.decode(ids)


@functools.cache
def load_tokenizer(source: str) -> KimiTokenizer:
    """Kimi-K3's tokenizer from the local folder `source`, loaded once per process."""
    return KimiTokenizer(source)


@dataclass(frozen=True)
class K3Image:
    pixels: np.ndarray
    """Resized and padded RGB image, uint8 [height, width, 3], alpha already composited; height and width are
    multiples of 28. encode normalizes it and cuts it into patches straight into the device inputs (`TT_MoonViT_Vision_Model.prepare_image`)."""
    grid_h: int
    """Image-token rows: height / 28 (14x14 patches merged 2x2)."""
    grid_w: int
    """Image-token columns: width / 28."""
    width: int
    """Width in pixels of the image given to prepare, before the resize. The prompt states it (expansion)."""
    height: int
    """Height in pixels of the image given to prepare, before the resize."""

    @property
    def n_tokens(self) -> int:
        return self.grid_h * self.grid_w

    @property
    def grids(self) -> tuple[np.ndarray, ...]:
        """The pixels of each grid encode runs: the image alone."""
        return (self.pixels,)


@dataclass(frozen=True)
class K3Video:
    chunks: tuple[np.ndarray, ...]
    """The video's chunks (`tt/video_prep.py:video_chunks`), each the resized and padded RGB frames of one grid,
    uint8 [t, height, width, 3] with t from 1 to 4 (only the last chunk may have fewer than 4), all of one size, height
    and width multiples of 28. encode runs each chunk as one grid; its t frames are averaged into one token per
    28x28 px."""
    timestamps: tuple[str, ...]
    """Each chunk's start time, `hh:mm:ss.fff`, which the prompt puts before the chunk's tokens (expansion)."""
    grid_h: int
    """Token rows of each chunk: a frame's height / 28."""
    grid_w: int
    """Token columns of each chunk: a frame's width / 28."""
    width: int
    """Width in pixels of the frames given to prepare, before the resize. The prompt states it (expansion)."""
    height: int
    """Height in pixels of the frames given to prepare, before the resize."""

    @property
    def chunk_tokens(self) -> int:
        return self.grid_h * self.grid_w

    @property
    def n_tokens(self) -> int:
        return len(self.chunks) * self.chunk_tokens

    @property
    def grids(self) -> tuple[np.ndarray, ...]:
        """The pixels of each grid encode runs: one per chunk, whose rows follow each other in the slot."""
        return self.chunks


K3Item = K3Image | K3Video
# The stored value's kind of each item type (`service/format.py`).
KIND_OF = {K3Image: "image", K3Video: "video"}
KINDS = tuple(KIND_OF.values())


def _clear_frames(error: BaseException) -> None:
    """Clear the local variables of the frames in error's traceback, and in those of the errors it chains.

    The frames of a failed load or encode hold device tensors, which the caller holding the error would keep alive
    after close. The tracebacks still show their lines."""
    pending, seen = [error], set()
    while pending:
        error = pending.pop()
        if error is None or id(error) in seen:
            continue
        seen.add(id(error))
        traceback.clear_frames(error.__traceback__)
        pending += [error.__cause__, error.__context__]


def _stub_rows(item: K3Item, hidden: int) -> np.ndarray:
    """Stand-in embeddings for item, seeded by its pixels: bf16 bits as uint16, [n_tokens, hidden]."""
    digest = hashlib.sha256()
    for grid in item.grids:
        digest.update(np.asarray(grid.shape).tobytes() + grid.tobytes())
    seed = int.from_bytes(digest.digest()[:8], "little")
    rows = torch.randn(item.n_tokens, hidden, generator=torch.Generator().manual_seed(seed)) * 0.02
    return rows.to(torch.bfloat16).view(torch.uint16).numpy()


def _check_options(options: dict) -> None:
    if not isinstance(options, dict):
        raise ValueError(f"options must be a dict, got {type(options).__name__}")
    cache_dir = options.get("cache_dir")
    if cache_dir is not None and not isinstance(cache_dir, (str, os.PathLike)):
        raise ValueError(f"cache_dir must be a folder path, got {cache_dir!r}")
    if not isinstance(options.get("stub_embeddings", False), bool):
        raise ValueError(f"stub_embeddings must be a bool, got {options['stub_embeddings']!r}")


class KimiK3Media:
    """The Kimi-K3 media module that the encoder service calls.

    Not thread safe: the service must not call load, encode or close from several threads at once."""

    @property
    def device_params(self) -> dict:
        """How the service opens the mesh: the ring's fabric and its router config (the packet size, passed to
        `ttnn.set_fabric_config` as `router_config`), and DRAM for the captured traces.

        Reading it imports ttnn (the fabric config is a ttnn enum); prepare, expansion and stored_nbytes do not."""
        from models.experimental.kimi_k3_moonvit_v2.tt.ccl import RING_FABRIC_CONFIG, ring_fabric_router_config
        from models.experimental.kimi_k3_moonvit_v2.tt.trace import TRACE_REGION_SIZE

        return {
            "fabric_config": RING_FABRIC_CONFIG,
            "fabric_router_config": ring_fabric_router_config(),
            "trace_region_size": TRACE_REGION_SIZE,
        }

    def __init__(self, hf_config: dict, weights_path: str | None = None):
        # Raises for a vision_config that is not MoonViT-V2.
        self.config = MoonViTConfig.from_hf_config(hf_config)
        self.hidden = self.config.text_hidden_size
        # <|media_pad|>: the frontend renders the chat with one <|media_pad|> per image or video as its media prompts,
        # so each item arrives as this one token. expansion replaces it with the item's whole prompt. A service takes
        # the kinds it serves from this map; "video" is listed because `stored_row_layout` tells it how to store a
        # video's chunks.
        pad = hf_config["media_placeholder_token_id"]
        self.placeholder_token_ids = dict.fromkeys(KINDS, pad)
        # Loaded here, not in load: the service also calls expansion in processes that never load the encoder.
        source = tokenizer_source(weights_path)
        self.tokenizer = load_tokenizer(source)
        pad = self.tokenizer.special_tokens.get("<|media_pad|>")
        if pad != self.placeholder_token_ids["image"]:
            raise ValueError(
                f"the tokenizer of {source} maps <|media_pad|> to {pad}, config.json's media_placeholder_token_id is"
                f" {self.placeholder_token_ids['image']}"
            )
        self._model: TT_MoonViT_Vision_Model | None = None
        # The encoder trace, and one merge-and-project trace per frame count t that reads its output (`load`).
        self._traces: ModelTraces | None = None
        self._stub = False

    def video_plan(self, num_frames: int, fps: float, width: int, height: int) -> VideoPlan:
        """Which of a video's `num_frames` source frames of width x height at `fps` frames a second prepare samples
        (`plan.indices`), and how each is resized (`tt/video_prep.py:plan_video`). A caller that decodes the video
        keeps only those frames and gives them to prepare with the plan. ValueError as prepare raises it for such a
        video."""
        return plan_video(num_frames, fps, width, height, self.config)

    def video_plan_expansion(self, plan: VideoPlan, fps: float, width: int, height: int) -> list[tuple[int, int]]:
        """`expansion` of the video `plan` was made for, from the plan alone: no frame is decoded or resized."""
        return self._video_expansion(chunk_timestamps(plan, fps), plan.chunk_tokens, width, height)

    def prepare(self, kind: str, media: np.ndarray, fps: float | None = None, plan: VideoPlan | None = None) -> K3Item:
        """Resize and pad one image or one video's frames on the CPU; encode does the rest (normalize, patchify), so
        the item stays uint8 and pickles small.

        kind "image": media is non-empty uint8 RGB [height, width, 3], any size, resized as HF's processor does, bit
        for bit (`tt/image_prep.py:resize_array`): the largest grid it makes (67,320 patches) fits the device's 73,728
        rows. fps must be None. An image converted to RGB before this call has lost its alpha and, if it is resized,
        may differ from HF in other modes too: `prepare_image` takes the image itself.

        kind "video": media is the video's decoded frames, non-empty uint8 RGB [N, height, width, 3], and fps their
        frame rate. The frames are sampled at up to 8 a second, each resized to 16,384 patches (fewer frames if the
        video is over 655,360 patches) and grouped in chunks of up to 4 (`tt/video_prep.py:video_chunks`); each chunk
        fits the device's rows as one grid. With `plan`, the video's `video_plan`, media is only the frames the plan
        samples, in order, and the item is the same as for every frame without it.
        """
        if kind not in KINDS:
            raise ValueError(f"Kimi-K3 does not accept {kind}")
        if kind == "video":
            if fps is None:
                raise ValueError("a video needs its frame rate, fps")
            chunks, timestamps, plan = video_chunks(media, fps, self.config, plan)
            height, width = media.shape[1:3]
            grid_h, grid_w = plan.frame.grid_h // 2, plan.frame.grid_w // 2
            return K3Video(tuple(chunks), tuple(timestamps), grid_h, grid_w, width, height)
        if fps is not None:
            raise ValueError(f"fps is for a video, got fps={fps} for an image")
        if plan is not None:
            raise ValueError("plan is for a video, got one for an image")
        pixels = resize_array(media, self.config)  # raises for anything but a non-empty uint8 RGB array
        height, width = media.shape[:2]
        return self._item(pixels, width, height)

    def prepare_image(self, image: Image.Image) -> K3Image:
        """`prepare` for the decoded PIL image, in whatever mode it was decoded to (`tt/image_prep.py:resize_image`).
        The image is resized in its own mode and only then made RGB, as HF does, so every mode matches HF bit for
        bit, with or without a resize. The item holds no reference to `image`, which the caller may close."""
        return self._item(resize_image(image, self.config), image.width, image.height)

    def _item(self, pixels: np.ndarray, width: int, height: int) -> K3Image:
        fh, fw = (k * self.config.patch_size for k in self.config.merge_kernel_size)
        return K3Image(pixels, pixels.shape[0] // fh, pixels.shape[1] // fw, width, height)

    def expansion(self, item: K3Item) -> list[tuple[int, int]]:
        """The tokens that replace the item's one <|media_pad|>; only the pads get embeddings.

        An image: the prompt HF's processor gives it (`reference/kimi_k3_vision_processing.py:make_image_prompt`, with
        the size before the resize), tokenized by Kimi's tokenizer, with its one <|media_pad|> repeated once per
        embedding, as the model widens it (`_merge_input_ids_with_image_features`).

        A video: `<|media_begin|>video WxH<|media_content|>` (the size before the resize), then for each chunk its
        start time and one <|media_pad|> per embedding, then `<|media_end|>`, each piece tokenized on its own: the
        layout SGLang matches to Moonshot's hosted K3 (`_k3_video_prompt_ids`). Moonshot has published no K3 video
        prompt of its own."""
        if isinstance(item, K3Video):
            return self._video_expansion(item.timestamps, item.chunk_tokens, item.width, item.height)
        from models.experimental.kimi_k3_moonvit_v2.reference.kimi_k3_vision_processing import KimiK3VisionProcessor

        pad = self.placeholder_token_ids["image"]
        ids = self.tokenizer.encode(KimiK3VisionProcessor.make_image_prompt(item.width, item.height))
        if ids.count(pad) != 1:
            raise ValueError(f"the image prompt has {ids.count(pad)} <|media_pad|> tokens, not 1: {ids}")
        at = ids.index(pad)
        return [*((t, 1) for t in ids[:at]), (pad, item.n_tokens), *((t, 1) for t in ids[at + 1 :])]

    def _video_expansion(self, timestamps, chunk_tokens: int, width: int, height: int) -> list[tuple[int, int]]:
        pad = self.placeholder_token_ids["video"]

        def tokens(text: str) -> list[tuple[int, int]]:
            ids = self.tokenizer.encode(text)
            if pad in ids:
                raise ValueError(f"{text!r} tokenizes to a <|media_pad|>: {ids}")
            return [(t, 1) for t in ids]

        out = tokens(f"<|media_begin|>video {width}x{height}<|media_content|>")
        for timestamp in timestamps:
            out += [*tokens(timestamp), (pad, chunk_tokens)]
        return out + tokens("<|media_end|>")

    def stored_nbytes(self, item: K3Item) -> int:
        return media_format.stored_nbytes(item.n_tokens, self.hidden)

    def stored_row_layout(self, item: K3Item) -> tuple[int, int]:
        """(header bytes, bytes per row) of encode's slot, available before load for images and videos.

        For each contiguous pad run in expansion order the service can store the same kind header followed by
        just that run's rows. Timestamps have no rows. Each resulting value is a whole block for one prefill ref.
        """
        return media_format.stored_row_layout(self.hidden)

    def load(self, mesh_device, weights_path: str, kind: str, options: dict) -> None:
        """Put the vision weights on `mesh_device`, run the model once for every frame count and capture its traces: the
        encoder trace, and a merge-and-project trace (merger and projector) per frame count t, 1 to `pos_emb_time`.

        mesh_device: the (1, 4) ring, opened by the service with `device_params`; it is not opened, closed or reset
        here, and any other width along axis 1, or 4 chips wired as a line, raises ValueError. weights_path: the
        Kimi-K3 checkpoint folder; only the shards that hold the vision tower and projector are read. options:
        - `cache_dir` (optional): a folder that keeps the converted weights for the next load
          (`tt/module.py:load_cached`); valid only for this mesh shape.
        - `stub_embeddings` (optional, bool): encode writes seeded stand-in embeddings; mesh_device and weights_path
          are not used.

        One load serves both kinds: kind is "image" or "video", and encode then takes items of either. Raises
        ValueError before ttnn is imported for another kind, bad options, a weights_path that is not a folder or a
        mesh_device of None; RuntimeError for a second load before close. A failed load frees what it put on the chips
        before it raises.
        """
        if kind not in KINDS:
            raise ValueError(f"Kimi-K3 does not accept {kind}")
        if self._stub or self._model is not None or self._traces is not None:
            raise RuntimeError("load after load: close first")
        _check_options(options)
        if options.get("stub_embeddings"):
            self._stub = True
            return
        if not weights_path or not os.path.isdir(weights_path):
            raise ValueError(f"weights_path must be a Kimi-K3 checkpoint folder, got {weights_path!r}")
        if mesh_device is None:
            raise ValueError("mesh_device is None: load runs the encoder on the ring that the service opened")
        import ttnn
        from models.experimental.kimi_k3_moonvit_v2.reference.checkpoint import load_vision_state_dict
        from models.experimental.kimi_k3_moonvit_v2.tt.ccl import (
            RING_NUM_LINKS,
            TT_CCL,
            ParallelFactor,
            check_ring,
        )
        from models.experimental.kimi_k3_moonvit_v2.tt.module import load_cached
        from models.experimental.kimi_k3_moonvit_v2.tt.trace import ModelTraces
        from models.experimental.kimi_k3_moonvit_v2.tt.vision_model import TT_MoonViT_Vision_Model

        ccl = model = inputs = None
        try:
            ccl = TT_CCL(mesh_device, num_links=RING_NUM_LINKS, topology=ttnn.Topology.Ring)
            model = self._model = TT_MoonViT_Vision_Model(
                self.config, mesh_device=mesh_device, sequence_parallel=ParallelFactor(RING_SIZE, SP_AXIS), ccl=ccl
            )
            check_ring(mesh_device, SP_AXIS)
            load_cached(model, options.get("cache_dir"), lambda: load_vision_state_dict(weights_path))
            # The inputs are written in place on every call, so traces captured on this image replay any other grid.
            # Allocated here, before any capture (`ModelTraces`). merge_and_project untilizes on the chips, inside its
            # trace, so the replay's output is read back as plain rows.
            inputs = model.prepare_image(np.zeros((28, 28, 3), np.uint8))
            self._traces = ModelTraces(model, inputs)
        except BaseException as error:
            # This frame is still running, so _clear_frames cannot clear it: drop its device objects here.
            ccl = model = inputs = None
            self.close()
            _clear_frames(error)  # the failed call's frames hold device tensors
            gc.collect()
            raise

    def encode(self, items: list[K3Item], out: list[memoryview]) -> None:
        """Write each item's stored value into its slot in out: a format.Header of its kind ("image" or "video"),
        then its bf16 embeddings, a video's chunk after chunk.

        out holds one slot per item: a writable, C-contiguous memoryview of `stored_nbytes(item)` bytes, in any format.
        Every slot is checked (writable, C-contiguous, the right size) before anything is written. For each grid (an
        image, or each chunk of a video), encode normalizes and patchifies it on the CPU straight into the device
        inputs (`TT_MoonViT_Vision_Model.prepare_image`; the position embeddings and RoPE tables are rebuilt and copied
        only when the grid differs from the previous one), replays the encoder trace and the merge-and-project trace of
        the grid's frame count, then the rows of the chips that hold them are copied straight into the grid's rows of
        the slot (`TT_MoonViT_Vision_Model.read_output`); the waits on the chips release the GIL. If encode raises, the
        caller must not use the slots of that call.

        Raises ValueError for a slot that is read-only, not C-contiguous or of the wrong size, and RuntimeError before
        load or after close.
        """
        if len(items) != len(out):
            raise ValueError(f"{len(items)} items for {len(out)} slots")
        for item, buf in zip(items, out):
            if buf.readonly:
                raise ValueError("a read-only slot: encode writes into its slots")
            if not buf.c_contiguous:
                raise ValueError("a slot that is not C-contiguous: a stored value is one run of bytes")
            size = self.stored_nbytes(item)
            if buf.nbytes != size:
                raise ValueError(
                    f"a slot of {buf.nbytes} B for an {KIND_OF[type(item)]} of {item.n_tokens} tokens, which needs"
                    f" {size} B"
                )
        if not self._stub and self._traces is None:
            raise RuntimeError("encode before load, or after close")
        for item, buf in zip(items, out):
            buf = buf.cast("B")  # the header and the rows are at byte offsets, whatever the slot's format
            media_format.Header(KIND_OF[type(item)]).write(buf)
            rows = media_format.embeddings(buf, self.hidden)
            if self._stub:
                rows[:] = _stub_rows(item, self.hidden)
                continue
            try:
                # Every grid of an item has the same token count: each fills the next rows.
                n = item.n_tokens // len(item.grids)
                for i, grid in enumerate(item.grids):
                    frames = self._model.prepare_image(grid)["frames"]
                    self._model.read_output(self._traces.replay(frames), rows[i * n : (i + 1) * n])
            except BaseException as error:
                _clear_frames(error)  # so that close, while the caller holds the error, frees the device tensors
                raise

    def close(self) -> None:
        """Release the traces and drop the weights and the device inputs. Safe after a failed load or encode, and
        when called twice. The mesh is the service's: it stays open."""
        traces, self._traces = self._traces, None
        loaded = traces is not None or self._model is not None
        self._model = None
        self._stub = False
        if traces is not None:
            traces.release()
        if loaded:
            gc.collect()  # device tensors that only reference cycles still hold
