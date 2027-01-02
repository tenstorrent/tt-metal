# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1-Flash media module for the encoder service: the checkpoint's image preprocessing and stored value.

The service loads the class by import path (`models.demos.deepseek_v41_flash.multimodal.media:DeepSeekV41Media`),
builds it with the checkpoint's config.json and calls only the members below, as it does `KimiK3Media` and
`GLM54Media`: `prepare_image` takes the decoded PIL image, `expansion` and `stored_nbytes` take the item it returns,
`load`, `encode` and `close` own the device. The media key, the store, request limits and image decoding belong to the
service; this module enforces only the model's own rules.

An image is `inference/image_processor.py:load_image` of the checkpoint, without its last step: EXIF orientation is
not applied, the image is converted to RGB (an alpha channel is dropped, not composited), and resized to the canvas
`plan.plan_image_grid` plans with Pillow's `ImageOps.pad` (bicubic, grey 127 fill). `prepare_image` keeps the canvas
as uint8, so the item pickles small; `pixel_values` makes the bf16 ViT patches from it. Only a side that is not
positive, an image that cannot be decoded or one so thin that the resize leaves no pixel is refused: no aspect
ratio cap is applied.

The stored value is the image's folded span (`plan.py`): the aligner's rows with the learned IMAGE_START,
IMAGE_NEW_LINE and IMAGE_END embeddings folded in, `h * (w + 1) + 2` rows of 5120 bf16 behind a 16-byte header
(`format.py`), at most 10,485,776 B. Every position of the span carries `image_token_id` in the prompt, so `expansion`
is one (image_token_id, n_tokens) run.

The ViT and the aligner on one Blackhole chip are not wired yet (STEP-03/04): `load` and `encode` reach them through
`_load_device_encoder`, `_encode_item` and `_release_device_encoder`, which raise NotImplementedError here, and
`device_params` is where the chip's fabric and trace settings will be. ttnn is imported only there, so
`prepare_image`, `expansion`, `stored_nbytes`, `pixel_values` and the planner run in a process without ttnn and are
thread safe. With the option `stub_embeddings`, `load` and `encode` write seeded stand-in embeddings and use no chip,
so the service and the prefill side can be tested without one.

The service must not call `load`, `encode` or `close` from several threads at once.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

from models.demos.deepseek_v41_flash.multimodal import format as media_format
from models.demos.deepseek_v41_flash.multimodal.plan import (
    DOWNSAMPLE,
    IMAGE_TOKEN_ID,
    MAX_IMAGE_TOKENS,
    MIN_PIXELS,
    PATCH_SIZE,
    GridSpec,
    placed_size,
    plan_image_grid,
    span_tokens,
    token_types,
)

HIDDEN = media_format.HIDDEN
PAD_COLOR = (127, 127, 127)
NOT_WIRED = "STEP-03/04 Blackhole ViT device encoder not yet wired"

# What a DeepSeek-V4.1-Flash-1214 config.json holds, and what this module is built for.
TEXT_CONFIG = {"hidden_size": HIDDEN}
VISION_CONFIG = {
    "patch_size": PATCH_SIZE,
    "downsample_ratio": DOWNSAMPLE,
    "max_image_tokens": MAX_IMAGE_TOKENS,
    "min_pixels": MIN_PIXELS,
    "max_wh_ratio": None,
    "hidden_size": 1024,
    "num_hidden_layers": 32,
    "num_attention_heads": 16,
}


@dataclass(frozen=True)
class DeepSeekV41Image:
    pixels: np.ndarray
    """Resized and padded RGB image, uint8 [height, width, 3]; height and width are multiples of 14."""
    n_llm_h: int
    """Token rows after the aligner's 3x3 downsample."""
    n_llm_w: int
    """Token columns after the downsample."""
    width: int
    """Width in pixels of the image given to prepare_image, before the resize."""
    height: int
    """Height in pixels of the image given to prepare_image."""

    @property
    def n_vit_h(self) -> int:
        return self.pixels.shape[0] // PATCH_SIZE

    @property
    def n_vit_w(self) -> int:
        return self.pixels.shape[1] // PATCH_SIZE

    @property
    def grid(self) -> tuple[int, int]:
        """Token rows and columns, delimiters not counted: what the stored value's header records."""
        return self.n_llm_h, self.n_llm_w

    @property
    def n_tokens(self) -> int:
        """Rows of the stored value: the folded span, delimiters included."""
        return span_tokens(self.n_llm_h, self.n_llm_w)


def _check_config(hf_config: dict) -> None:
    for name, want, got in (
        ("text_config", TEXT_CONFIG, hf_config.get("text_config", hf_config)),
        ("vision_config", VISION_CONFIG, hf_config.get("vision_config")),
    ):
        if not isinstance(got, dict):
            raise ValueError(f"config.json has no {name}: this is not a DeepSeek-V4.1 checkpoint")
        for key, value in want.items():
            if key not in got and value is not None:
                raise ValueError(f"config.json's {name} has no {key}")
            # The type too: 14.0 == 14, but a float patch size would make float canvas sizes that Pillow refuses.
            if got.get(key) != value or type(got.get(key)) is not type(value):
                raise ValueError(f"config.json's {name}.{key} is {got.get(key)!r}; this module is built for {value!r}")
    if hf_config.get("image_token_id") != IMAGE_TOKEN_ID or type(hf_config["image_token_id"]) is not int:
        raise ValueError(f"config.json's image_token_id is {hf_config.get('image_token_id')!r}, not {IMAGE_TOKEN_ID}")


def _check_options(options: dict) -> None:
    if not isinstance(options, dict):
        raise ValueError(f"options must be a dict, got {type(options).__name__}")
    if not isinstance(options.get("stub_embeddings", False), bool):
        raise ValueError(f"stub_embeddings must be a bool, got {options['stub_embeddings']!r}")


def _bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 as bf16 bit patterns (uint16), rounded to nearest even; a NaN stays a (quiet) NaN, keeping its sign."""
    bits = np.ascontiguousarray(x, np.float32).view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    nan = (bits & 0x7FFFFFFF) > 0x7F800000  # the rounding add would carry a NaN into Inf or wrap it
    return np.where(nan, (bits >> 16) | 0x40, rounded).astype(np.uint16)


def _stub_rows(item: DeepSeekV41Image, hidden: int) -> np.ndarray:
    """Stand-in embeddings for item, seeded by its pixels: bf16 bits as uint16, [n_tokens, hidden]."""
    digest = hashlib.sha256(np.asarray(item.pixels.shape).tobytes() + item.pixels.tobytes()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    return _bf16_bits(rng.standard_normal((item.n_tokens, hidden), dtype=np.float32) * 0.02)


class DeepSeekV41Media:
    """The DeepSeek-V4.1-Flash media module that the encoder service calls.

    Not thread safe: the service must not call load, encode or close from several threads at once."""

    def __init__(self, hf_config: dict):
        _check_config(hf_config)
        self.hidden = HIDDEN
        self.placeholder_token_ids = {"image": IMAGE_TOKEN_ID}
        self.max_stored_nbytes = media_format.MAX_STORED_NBYTES
        # The checked config equals these constants (and has their types), so the planner is built from them.
        self._spec = GridSpec(
            patch_size=VISION_CONFIG["patch_size"],
            downsample=VISION_CONFIG["downsample_ratio"],
            min_pixels=VISION_CONFIG["min_pixels"],
            max_tokens=VISION_CONFIG["max_image_tokens"],
        )
        self._stub = False
        self._device_loaded = False

    @property
    def device_params(self) -> dict:
        """How the service opens the mesh: one Blackhole chip, no fabric and no trace, until the encoder is wired
        (STEP-03/04), which is where ttnn is imported if these settings need it."""
        return {}

    def prepare_image(self, image: Image.Image) -> DeepSeekV41Image:
        """The checkpoint's RGB conversion, resize and pad, as uint8: normalizing and patchifying wait for
        `pixel_values`. The item holds no reference to `image`, which the caller may close.

        ValueError for an image with no area (a side that is not positive), for one so thin (over about 85,000:1) that
        no pixel of it survives the resize to its canvas, and for one that cannot be decoded."""
        if not isinstance(image, Image.Image):
            raise TypeError(f"prepare_image takes a PIL image, got {type(image).__name__}")
        width, height = image.size
        plan = plan_image_grid(width, height, self._spec)
        canvas_h, canvas_w = plan.canvas
        if 0 in placed_size(width, height, plan.canvas):
            raise ValueError(
                f"a {width}x{height} image is too thin to leave a pixel on its {canvas_w}x{canvas_h} canvas"
            )
        try:
            rgb = image.convert("RGB")  # not exif_transpose: the checkpoint does not turn the image
            padded = ImageOps.pad(rgb, (canvas_w, canvas_h), method=Image.Resampling.BICUBIC, color=PAD_COLOR)
            pixels = np.asarray(padded, dtype=np.uint8).copy()
        except (OSError, SyntaxError, Image.DecompressionBombError) as error:
            raise ValueError(f"the image cannot be decoded: {error}") from error
        return DeepSeekV41Image(pixels, *plan.llm_grid, width, height)

    def expansion(self, item: DeepSeekV41Image) -> list[tuple[int, int]]:
        """The tokens of one item, which the service puts in place of its placeholder: every position of the span,
        delimiters included, carries image_token_id and gets a row of the stored value."""
        return [(IMAGE_TOKEN_ID, item.n_tokens)]

    def token_types(self, item: DeepSeekV41Image) -> np.ndarray:
        """The type of each position of item's span (`plan.IMAGE_START` and the others), int64 [n_tokens]."""
        return token_types(item.n_llm_h, item.n_llm_w)

    def stored_nbytes(self, item: DeepSeekV41Image) -> int:
        return media_format.stored_nbytes(item.n_tokens, self.hidden)

    def pixel_values(self, item: DeepSeekV41Image):
        """The checkpoint's ViT patches of item, bf16 [n_vit_h * n_vit_w, 3, 14, 14] in reading order: pixels scaled
        to [-1, 1]."""
        import torch  # only here: the planner and the item need no torch

        p, n_h, n_w = PATCH_SIZE, item.n_vit_h, item.n_vit_w
        x = torch.from_numpy(item.pixels.astype(np.float32)).permute(2, 0, 1) / 255
        x = ((x - 0.5) / 0.5).to(torch.bfloat16)
        return x.reshape(3, n_h, p, n_w, p).permute(1, 3, 0, 2, 4).reshape(n_h * n_w, 3, p, p)

    def load(self, mesh_device, weights_path: str, kind: str, options: dict) -> None:
        """Put the vision tower and aligner on mesh_device (one chip, opened with `device_params`).

        weights_path is the DeepSeek-V4.1-Flash checkpoint directory. options["stub_embeddings"] (bool) makes encode
        write stand-in embeddings, with no chip, mesh_device or weights_path: for tests only, since nothing in a stored
        value tells them from the real encoder's rows.

        ValueError for another kind, bad options, a weights_path that is not a directory or a mesh_device of None;
        RuntimeError for a second load before close; NotImplementedError until the device encoder is wired
        (STEP-03/04)."""
        if kind not in self.placeholder_token_ids:
            raise ValueError(f"DeepSeek-V4.1-Flash does not accept {kind}")
        if self._stub or self._device_loaded:
            raise RuntimeError("load after load: close first")
        _check_options(options)
        if options.get("stub_embeddings"):
            self._stub = True
            return
        if not weights_path or not os.path.isdir(weights_path):
            raise ValueError(f"weights_path must be a DeepSeek-V4.1-Flash checkpoint directory, got {weights_path!r}")
        if mesh_device is None:
            raise ValueError("mesh_device is None: load runs the encoder on the chip that the service opened")
        self._load_device_encoder(mesh_device, weights_path, options)
        self._device_loaded = True

    def encode(self, items: list[DeepSeekV41Image], out: list[memoryview]) -> None:
        """Write each item's stored value into its slot in out: format.Header("image", its token grid), then its
        span's n_tokens rows of bf16 embeddings.

        A slot is a writable, C-contiguous memoryview of stored_nbytes(item) bytes, in any format. Every slot is
        checked before anything is written. If encode raises, the caller must not use the slots of that call.

        ValueError for a slot that is read-only, not C-contiguous or of the wrong size; RuntimeError before load or
        after close."""
        if len(items) != len(out):
            raise ValueError(f"{len(items)} items for {len(out)} slots")
        for item, buf in zip(items, out):
            if buf.readonly or not buf.c_contiguous or buf.nbytes != self.stored_nbytes(item):
                raise ValueError(
                    f"a slot of {buf.nbytes} B (readonly={buf.readonly}, c_contiguous={buf.c_contiguous}) for an image "
                    f"of {item.n_tokens} tokens: encode needs a writable, C-contiguous {self.stored_nbytes(item)} B"
                )
        if not (self._stub or self._device_loaded):
            raise RuntimeError("encode before load, or after close")
        for item, buf in zip(items, out):
            # The rows first, and no view of the slot until they are in hand: an error keeps its frames, and a view in
            # one keeps the slot exported (a SharedMemory cannot close, a bytearray cannot grow).
            rows = _stub_rows(item, self.hidden) if self._stub else self._checked_rows(item)
            self._write(buf, item, rows)

    def _write(self, buf: memoryview, item: DeepSeekV41Image, rows: np.ndarray) -> None:
        """Header then rows into the validated slot, in any format: no view of it outlives a statement."""
        media_format.Header(media_format.MediaKind.IMAGE, item.grid).write(buf)
        media_format.embeddings(buf, self.hidden)[:] = rows

    def _checked_rows(self, item: DeepSeekV41Image) -> np.ndarray:
        rows = self._encode_item(item)
        if rows.dtype != np.uint16 or rows.shape != (item.n_tokens, self.hidden):
            raise RuntimeError(
                f"the device encoder gave {rows.dtype} {rows.shape}, not uint16 {(item.n_tokens, self.hidden)}"
            )
        return rows

    def _load_device_encoder(self, mesh_device, weights_path: str, options: dict) -> None:
        """Build the ViT and the aligner on mesh_device and read the three delimiter embeddings (STEP-03/04)."""
        raise NotImplementedError(NOT_WIRED)

    def _encode_item(self, item: DeepSeekV41Image) -> np.ndarray:
        """Run the ViT and the aligner on `pixel_values(item)` and fold the delimiters in (`plan.fold_span`): the
        span's [n_tokens, hidden] rows as bf16 bits (uint16) (STEP-03/04)."""
        raise NotImplementedError(NOT_WIRED)

    def _release_device_encoder(self) -> None:
        """Free the device tensors that _load_device_encoder put on the chip (STEP-03/04)."""

    def close(self) -> None:
        """Free the encoder's device tensors. The chip is the service's: close leaves it open. Safe when nothing is
        loaded and when called twice."""
        loaded, self._device_loaded, self._stub = self._device_loaded, False, False
        if loaded:
            self._release_device_encoder()
