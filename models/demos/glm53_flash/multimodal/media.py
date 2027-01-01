# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 media module for the encoder service: GLM-5.4's image processor and vision tower.

GLM-5.4's processor and tower are GLM-5.3-Flash's, with the tower projecting to 6144 and no SwiGLU clamp. Images go
through HF ``Glm5NextImageProcessor`` (its defaults are the shared ``processor_config.json``) and through the tower
built from the checkpoint at load's ``weights_path``: its ``config.json`` and its ``model.visual.*`` weights. The chat
template renders ``<|begin_of_image|><|image|><|end_of_image|>``, and ``expansion`` gives the number of image tokens
the one ``<|image|>`` expands to.

load builds the tower on the chip that the service opened. encode runs it on each image and writes the image's stored
value (format.py). With model_options.stub_embeddings, encode writes stand-in embeddings instead and needs no chip.
Only load and encode import ttnn, so a process that only prepares images runs without it.
"""

import gc
import hashlib
import os
import traceback
from dataclasses import dataclass

import numpy as np
import torch
from torchvision.transforms.v2 import functional as tvF
from transformers.models.glm5_next.image_processing_glm5_next import Glm5NextImageProcessor

from models.demos.glm53_flash.multimodal import format as media_format
from models.demos.glm53_flash.tt.mm_inputs import IMAGE_TOKEN_ID, MERGE_TOKENS

HIDDEN = 6144  # the tower's out_hidden_size: GLM-5.4's (and GLM-5.3's) embedding width
# The patch counts a tower call is padded to, each compiled by load; the largest holds the processor's 8000 tokens.
CALL_PATCHES = (*range(1024, 8192, 1024), *range(8192, 16384, 2048), *range(16384, 32769, 4096))
# Faster attention on large images. The first blocks stay on the accurate settings: their error grows through the rest.
TOWER_KW = {"fast_sdpa_from": 4}


def _pad_to(n_patches: int) -> int:
    """The rows of the tower call for n_patches: the smallest of CALL_PATCHES that holds them, and its pad tile."""
    from models.demos.glm53_flash.tt.multimodal import vision_pad_patches

    call = next((n for n in CALL_PATCHES if n >= n_patches), None)
    if call is None:
        raise ValueError(f"{n_patches} patches: the largest tower call holds {CALL_PATCHES[-1]}")
    return vision_pad_patches(call)


def _clear_frames(error: BaseException) -> None:
    """Clear the local variables of the frames in error's traceback, and in those of the errors it chains.

    The frames of a failed load or encode hold the tower's device tensors. The tracebacks still show their lines.
    """
    pending, seen = [error], set()
    while pending:
        error = pending.pop()
        if error is None or id(error) in seen:
            continue
        seen.add(id(error))
        traceback.clear_frames(error.__traceback__)
        pending += [error.__cause__, error.__context__]


@dataclass(frozen=True)
class GLMImage:
    pixels: np.ndarray
    """Resized and padded RGB image, uint8 [3, height, width]; height and width are multiples of 28."""

    @property
    def grid(self) -> tuple[int, int]:
        """Patch rows and columns (14x14 patches)."""
        return self.pixels.shape[1] // 14, self.pixels.shape[2] // 14

    @property
    def n_patches(self) -> int:
        return self.grid[0] * self.grid[1]

    @property
    def n_tokens(self) -> int:
        return self.n_patches // MERGE_TOKENS

    @property
    def token_grid(self) -> tuple[int, int]:
        """Token rows and columns: the patch grid after the 2x2 merge."""
        rows, cols = self.grid
        return rows // 2, cols // 2


def _stub_rows(item: GLMImage, hidden: int) -> np.ndarray:
    """Stand-in embeddings for item, seeded by its pixels: bf16 bits as uint16, [n_tokens, hidden]."""
    digest = hashlib.sha256(np.asarray(item.pixels.shape).tobytes() + item.pixels.tobytes()).digest()
    gen = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little"))
    rows = torch.randn(item.n_tokens, hidden, generator=gen) * 0.02
    return rows.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)


class GLM54Media:
    """The GLM-5.4 media module that the encoder service calls.

    The encoder service must not call load, encode or close from several threads at once.
    """

    def __init__(self, hf_config: dict):
        hidden = hf_config.get("text_config", hf_config)["hidden_size"]
        if hidden != HIDDEN:
            raise ValueError(f"the tower projects to {HIDDEN}; the model's hidden_size is {hidden}")
        self.hidden = HIDDEN
        self.placeholder_token_ids = {"image": IMAGE_TOKEN_ID}
        self.device_params = {}  # one chip, no fabric, no trace
        self._processor = Glm5NextImageProcessor()
        if self._processor.max_image_tokens * MERGE_TOKENS > CALL_PATCHES[-1]:
            raise ValueError(f"the processor's {self._processor.max_image_tokens} tokens exceed the largest tower call")
        self._stub = False
        self._tower = None

    def prepare_image(self, image) -> GLMImage:
        """The processor's RGB conversion, resize and pad, as uint8: normalizing and patchifying wait for encode."""
        p = self._processor
        rgb = tvF.pil_to_tensor(p.convert_to_rgb(image)).unsqueeze(0)
        resized = p.resize(
            rgb,
            resample=p.resample,
            factor=p.patch_size * p.merge_size * p.patch_expand_factor,
            temporal_factor=p.temporal_patch_size,
            min_image_tokens=p.min_image_tokens,
            max_image_tokens=p.max_image_tokens,
        )
        return GLMImage(resized[0].numpy())

    def expansion(self, item: GLMImage) -> list[tuple[int, int]]:
        return [(IMAGE_TOKEN_ID, item.n_tokens)]

    def position_grid(self, item: GLMImage) -> list[tuple[int, int, int]]:
        """The image's (t, h, w) in merged token positions, for M-RoPE: t * h * w == n_tokens."""
        return [(1, *item.token_grid)]

    def stored_nbytes(self, item: GLMImage) -> int:
        return media_format.stored_nbytes(item.n_tokens, self.hidden)

    def pixel_values(self, item: GLMImage) -> tuple[torch.Tensor, torch.Tensor]:
        """The processor's ``pixel_values`` [n_patches, 1176] and ``image_grid_thw`` [1, 3] of item."""
        p = self._processor
        x = p.rescale_and_normalize(
            torch.from_numpy(item.pixels).unsqueeze(0), True, p.rescale_factor, True, p.image_mean, p.image_std
        )
        patches, grid_h, grid_w = p.patchify(x, p.patch_size, p.merge_size, p.temporal_patch_size)
        return patches[0], torch.tensor([[1, grid_h, grid_w]])

    def load(self, mesh_device, weights_path: str, kind: str, options: dict) -> None:
        """Build the tower on mesh_device (one chip, opened with device_params) and compile it for every patch bucket.

        weights_path is GLM-5.4's checkpoint directory; one without model.visual.* weights is refused.
        options["synthetic_weights"] builds the tower on seeded synthetic weights instead (options["seed"], default 0)
        and reads no weights_path. options["stub_embeddings"] makes encode write stand-in embeddings, with no chip. Both
        are for tests only: nothing in a stored value tells their rows from the real tower's. If reading the weights,
        the build or the warm-up fails, load frees the host weights and what it put on the chip before it raises.
        """
        if kind not in self.placeholder_token_ids:
            raise ValueError(f"GLM-5.4 does not accept {kind}")
        if self._stub or self._tower is not None:
            raise RuntimeError("load after load: close first")
        if options.get("stub_embeddings"):
            self._stub = True
            return
        synthetic = options.get("synthetic_weights")
        if not synthetic and not (weights_path and os.path.isdir(weights_path)):
            raise ValueError(f"weights_path must be GLM-5.4's checkpoint directory, got {weights_path!r}")
        if mesh_device is None:
            raise ValueError("mesh_device is None: load runs the tower on the chip that the caller opened")
        from models.demos.glm53_flash.tt.multimodal import release_vision_tower

        try:
            self._build_tower(mesh_device, None if synthetic else weights_path, options.get("seed", 0))
        except BaseException as error:
            tower, self._tower = self._tower, None
            try:
                if tower is not None:
                    release_vision_tower(tower)
            finally:
                del tower  # the traceback keeps load's frame
                _clear_frames(error)
                gc.collect()
            raise

    def _build_tower(self, mesh_device, weights_path: str | None, seed: int) -> None:
        """Build the tower into self._tower from the checkpoint at weights_path (seeded synthetic weights if None), then
        compile it for every call size."""
        from models.demos.glm53_flash.tt.multimodal import _tower_call
        from models.demos.glm53_flash.tt.vision import (
            GLM53VisionConfig,
            TtVisionTower,
            load_vision_weights,
            synthetic_vision_weights,
        )

        if weights_path is None:
            cfg = GLM53VisionConfig(out_hidden_size=HIDDEN, swiglu_limit=None)
            weights = synthetic_vision_weights(cfg, seed=seed)
        else:
            try:
                cfg = GLM53VisionConfig.from_snapshot(weights_path)
            except KeyError as error:
                raise ValueError(f"{weights_path}/config.json is not a GLM-5.4 config: no {error}") from None
            if (cfg.out_hidden_size, cfg.image_token_id) != (HIDDEN, IMAGE_TOKEN_ID):
                raise ValueError(
                    f"the checkpoint's tower projects to {cfg.out_hidden_size} with image token {cfg.image_token_id}; "
                    f"this module splices {HIDDEN} at {IMAGE_TOKEN_ID}"
                )
            weights = load_vision_weights(weights_path)
            if not weights:
                raise ValueError(f"{weights_path} has no model.visual.* weights: not GLM-5.4's full checkpoint")
        self._tower = TtVisionTower(mesh_device, cfg, weights, **TOWER_KW)
        del weights
        for n in CALL_PATCHES:
            grid = torch.tensor([[1, 32, n // 32]])
            _tower_call(self._tower, torch.zeros(n, cfg.patch_dim), grid, pad_to=_pad_to(n))

    def encode(self, items: list[GLMImage], out: list[memoryview]) -> None:
        """Write each item's stored value into its slot in out: format.Header("image", its token grid), then its tokens'
        embeddings.

        A slot is a writable, C-contiguous memoryview of stored_nbytes(item) bytes. Every slot is checked before
        anything is written. If encode raises, the caller must not use the slots of that call.
        """
        for item, buf in zip(items, out, strict=True):
            if buf.readonly or not buf.c_contiguous or buf.nbytes != self.stored_nbytes(item):
                raise ValueError(
                    f"a slot of {buf.nbytes} B (readonly={buf.readonly}, c_contiguous={buf.c_contiguous}) for an image "
                    f"of {item.n_tokens} tokens: encode needs a writable, C-contiguous {self.stored_nbytes(item)} B"
                )
        if not (self._stub or self._tower is not None):
            raise RuntimeError("encode before load, or after close")
        for item, buf in zip(items, out):
            buf = buf.cast("B")
            media_format.Header(media_format.MediaKind.IMAGE, item.token_grid).write(buf)
            rows = media_format.embeddings(buf, self.hidden)
            rows[:] = _stub_rows(item, self.hidden) if self._stub else self._embeddings(item)

    def _embeddings(self, item: GLMImage) -> np.ndarray:
        """The tower's [n_tokens, hidden] embeddings of item, bf16 bits as uint16."""
        from models.demos.glm53_flash.tt.multimodal import _tower_call

        try:
            (rows,) = _tower_call(self._tower, *self.pixel_values(item), pad_to=_pad_to(item.n_patches))
        except BaseException as error:
            _clear_frames(error)
            raise
        return rows.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)

    def close(self) -> None:
        """Free the tower's device tensors. The chip is the caller's: close leaves it open."""
        tower, self._tower, self._stub = self._tower, None, False
        if tower is not None:
            from models.demos.glm53_flash.tt.multimodal import release_vision_tower

            release_vision_tower(tower)
