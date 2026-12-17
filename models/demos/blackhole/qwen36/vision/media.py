# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.5 media module for tt-d-gen's encoder service, for PUP (the FLUX 3 Image Klein prompt upsampler, a Qwen3.5-9B
VLM). The service loads it as ``models.demos.blackhole.qwen36.vision.media:Qwen35Media``.

prepare reproduces the upsampler's own image path pixel for pixel (the FLUX 3 reference policy, then the HF Qwen2VL
image processor of the upsampler checkpoint):
- LANCZOS to multiples of 32 under the pixel cap of the request's image count (1 -> 1024^2, 2 -> 724^2, 3-10 ->
  512^2), then a JPEG q92 round trip (black-forest-labs flux3/pup.py; kept: the upsampler was trained on it);
- HF smart_resize (factor 32, 256^2 to 4096^2 pixels): a no-op on the policy's output unless it is under 256^2, then
  torchvision BICUBIC + antialias on uint8 like HF;
- the processor's patch rows. The item keeps them as uint8 [rows, 768] (one temporal copy, unnormalized: 1/8 of the
  bytes of HF's fp32 pixel_values); pixel_values() restores HF's values exactly through a 256-entry table.

The image count: the pixel cap depends on how many images the REQUEST has, so the service passes it to prepare
(``n_images``) and folds ``count_salt(n_images)`` (the cap bucket: 1, 2 or 3-10) into the media key; the same bytes in a
1-image and a 3-image request are two stored values, in a 3- and a 10-image request one.

encode runs main's qwen36 vision tower (tt/vision/model.py, DropInVisionTransformer: the blocks and patch merger on
the chip, patch embed and position interpolation on host; Qwen3.5 has no deepstack) in its high-precision mode (bf16
weights, fp32 accumulation: >= 0.997 PCC vs the HF fp32 tower on PUP's references, 0.97-0.99 without) and writes the
stored value of format.py: a 64-byte header with the grid (t, h, w), then the bf16 rows. grid(item) is HF's
image_grid_thw; position_grid(item) is the encoder's M-RoPE grid (merged, LLM positions), which the engine needs for
decode's M-RoPE offset (sum over images of max(t, h, w) - t * h * w).
"""

import gc
import glob
import hashlib
import io
import math
import os
import traceback
from dataclasses import dataclass

import numpy as np

from models.demos.blackhole.qwen36.vision import format as media_format

PATCH_SIZE = 16
MERGE_SIZE = 2
TEMPORAL_PATCH_SIZE = 2
FACTOR = PATCH_SIZE * MERGE_SIZE  # 32
CHANNELS = 3
ROW_U8 = CHANNELS * PATCH_SIZE * PATCH_SIZE  # 768: one temporal copy of a patch
# HF processor size bounds (preprocessor_config.json "size" of the upsampler checkpoint)
MIN_PIXELS = 65536
MAX_PIXELS = 16777216
MAX_RATIO = 200
# FLUX 3 upsampler reference policy (flux3/pup.py)
REFERENCE_MULTIPLE = 32
MAX_REFERENCES = 10
MAX_PIXELS_BY_REFS = {1: 1024 * 1024, 2: 724 * 724, **{n: 512 * 512 for n in range(3, MAX_REFERENCES + 1)}}
JPEG_QUALITY = 92
# Resized sizes that load encodes once, to compile the tower's programs early: the programs depend only on the padded
# patch count (multiples of 2048 patches), so 512^2 and 704^2 (the 3-10 and 2 image caps) share one, 1024^2 is the other.
WARMUP_SIZES = ((512, 512), (1024, 1024))


@dataclass(frozen=True)
class Qwen35Image:
    patches: np.ndarray
    """uint8 [grid_h * grid_w, 768]: HF's patch rows (2x2 merge-block order), one temporal copy, unnormalized."""
    grid_h: int
    """Patch rows: height / 16 (HF image_grid_thw[1])."""
    grid_w: int
    """Patch columns: width / 16."""
    n_refs: int = 1
    """The cap bucket of the request's image count: 1, 2, or 3 for 3-10 images."""

    @property
    def n_tokens(self) -> int:
        return self.grid_h * self.grid_w // (MERGE_SIZE * MERGE_SIZE)

    @property
    def grid_thw(self) -> tuple[int, int, int]:
        return (1, self.grid_h, self.grid_w)


def cap_bucket(n_images: int) -> int:
    """1, 2 or 3: images in the request, by the pixel cap they pick (3-10 share one)."""
    if n_images not in MAX_PIXELS_BY_REFS:
        raise ValueError(f"{n_images} images in the request; the upsampler takes 1 to {MAX_REFERENCES}")
    return min(n_images, 3)


def reference_size(width: int, height: int, n_refs: int) -> tuple[int, int]:
    """flux3/pup.py reference_size: (width, height), multiples of 32, under the pixel cap for n_refs images."""
    if max(width, height) / min(width, height) > MAX_RATIO:
        raise ValueError(f"aspect ratio of {width}x{height} exceeds {MAX_RATIO}:1")
    floor = lambda v: max(REFERENCE_MULTIPLE, int(math.floor(v / REFERENCE_MULTIPLE)) * REFERENCE_MULTIPLE)
    cap = MAX_PIXELS_BY_REFS[n_refs]
    w = max(REFERENCE_MULTIPLE, round(width / REFERENCE_MULTIPLE) * REFERENCE_MULTIPLE)
    h = max(REFERENCE_MULTIPLE, round(height / REFERENCE_MULTIPLE) * REFERENCE_MULTIPLE)
    if w * h > cap:
        beta = math.sqrt(width * height / cap)
        w, h = floor(width / beta), floor(height / beta)
    if w * h > cap:
        if w == REFERENCE_MULTIPLE:
            h = floor(cap / w)
        else:
            w = floor(cap / h)
    return w, h


def smart_resize(height: int, width: int) -> tuple[int, int]:
    """Hugging Face Qwen2VLImageProcessor's resized (height, width) with the upsampler's factor and bounds."""
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(f"aspect ratio {max(height, width) / min(height, width):.1f} exceeds {MAX_RATIO}:1")
    h = round(height / FACTOR) * FACTOR
    w = round(width / FACTOR) * FACTOR
    if h * w > MAX_PIXELS:
        beta = math.sqrt(height * width / MAX_PIXELS)
        h = max(FACTOR, math.floor(height / beta / FACTOR) * FACTOR)
        w = max(FACTOR, math.floor(width / beta / FACTOR) * FACTOR)
    elif h * w < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (height * width))
        h = math.ceil(height * beta / FACTOR) * FACTOR
        w = math.ceil(width * beta / FACTOR) * FACTOR
    return h, w


def reference_policy(rgb: np.ndarray, n_refs: int) -> np.ndarray:
    """flux3/pup.py policy on an RGB image: LANCZOS to reference_size, JPEG q92 round trip."""
    from PIL import Image

    image = Image.fromarray(rgb, "RGB")
    size = reference_size(image.width, image.height, n_refs)
    if image.size != size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("RGB"), dtype=np.uint8)


def hf_resize(rgb: np.ndarray) -> np.ndarray:
    """HF's resize (torchvision uint8 BICUBIC + antialias) when smart_resize changes the size, else rgb itself."""
    h, w = smart_resize(*rgb.shape[:2])
    if (h, w) == rgb.shape[:2]:
        return rgb
    import torch
    from torchvision.transforms.v2 import functional as tvF

    chw = torch.from_numpy(np.array(rgb)).permute(2, 0, 1)  # (a writable copy) HWC memory, CHW shape view
    out = tvF.resize(chw, [h, w], interpolation=tvF.InterpolationMode.BICUBIC, antialias=True)
    return out.permute(1, 2, 0).contiguous().numpy()


def patchify(rgb: np.ndarray) -> np.ndarray:
    """[H, W, 3] uint8 -> [H/16 * W/16, 768] uint8 in the HF processor's row order."""
    h, w, _ = rgb.shape
    gh, gw = h // PATCH_SIZE, w // PATCH_SIZE
    x = rgb.transpose(2, 0, 1).reshape(
        CHANNELS, gh // MERGE_SIZE, MERGE_SIZE, PATCH_SIZE, gw // MERGE_SIZE, MERGE_SIZE, PATCH_SIZE
    )
    x = x.transpose(1, 4, 2, 5, 0, 3, 6)  # [gh/2, gw/2, 2, 2, C, 16, 16]
    return np.ascontiguousarray(x).reshape(gh * gw, ROW_U8)


def unpatchify_pixel_values(pixel_values) -> np.ndarray:
    """HF pixel_values [rows, 1536] (fp32, from uint8 images) -> the uint8 patch rows [rows, 768] that give them."""
    import torch

    first = pixel_values.reshape(-1, CHANNELS, TEMPORAL_PATCH_SIZE, PATCH_SIZE * PATCH_SIZE)[:, :, 0]
    return torch.round(first.float() * 127.5 + 127.5).clamp(0, 255).to(torch.uint8).reshape(-1, ROW_U8).numpy()


def pixel_values(patches: np.ndarray, dtype=None):
    """uint8 patches [rows, 768] -> HF pixel_values [rows, 1536] (normalize (x - 127.5) / 127.5 in fp32, the image
    repeated over the temporal patch), bit-exact; dtype torch.float32 (default) or torch.bfloat16."""
    import torch

    dtype = dtype or torch.float32
    lut = (torch.arange(256, dtype=torch.float32) - 127.5) / 127.5
    rows = patches.shape[0]
    one = lut.to(dtype)[torch.from_numpy(patches).long()].reshape(rows, CHANNELS, 1, PATCH_SIZE * PATCH_SIZE)
    return one.expand(rows, CHANNELS, TEMPORAL_PATCH_SIZE, PATCH_SIZE * PATCH_SIZE).reshape(rows, -1)


def load_visual(weights_path: str):
    """The HF vision tower alone (no text weights): Qwen3_5VisionModel from config.json + the model.visual.* tensors."""
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    config = AutoConfig.from_pretrained(weights_path)
    visual = Qwen3_5VisionModel._from_config(config.vision_config).float()
    state = {}
    for path in sorted(glob.glob(os.path.join(weights_path, "*.safetensors"))):
        with safe_open(path, "pt") as f:
            for key in f.keys():
                for prefix in ("model.visual.", "visual."):
                    if key.startswith(prefix):
                        state[key[len(prefix) :]] = f.get_tensor(key).float()
    missing, unexpected = visual.load_state_dict(state, strict=False)
    missing = [k for k in missing if "inv_freq" not in k]
    if missing or unexpected:
        raise ValueError(f"vision weights in {weights_path}: missing {missing[:4]}, unexpected {unexpected[:4]}")
    return visual.eval()


def _clear_frames(error: BaseException) -> None:
    """Drop the locals of the failed call's frames (they hold device tensors), in error and the errors it chains."""
    pending, seen = [error], set()
    while pending:
        error = pending.pop()
        if error is None or id(error) in seen:
            continue
        seen.add(id(error))
        traceback.clear_frames(error.__traceback__)
        pending += [error.__cause__, error.__context__]


class Qwen35Media:
    """The Qwen3.5 PUP media module that the encoder service calls. load / encode / close are not thread-safe."""

    def __init__(self, hf_config: dict):
        vision = hf_config["vision_config"]
        if (vision["patch_size"], vision.get("spatial_merge_size"), vision.get("temporal_patch_size")) != (
            PATCH_SIZE,
            MERGE_SIZE,
            TEMPORAL_PATCH_SIZE,
        ):
            raise ValueError(f"patch / merge / temporal sizes {PATCH_SIZE} / {MERGE_SIZE} / 2 only, got {vision}")
        if vision.get("deepstack_visual_indexes"):
            raise ValueError("deepstack features are not part of the stored value (Qwen3.5 has none)")
        self.hidden = vision["out_hidden_size"]
        self.placeholder_token_ids = {"image": hf_config["image_token_id"]}
        # One chip, ttnn's defaults: the stock tower runs its patch embed on host (no L1_SMALL) and captures no trace.
        self.device_params = {}
        self._stub = False
        self._tower = None

    # ------------------------------------------------------------------------------------------- host side --
    @staticmethod
    def count_salt(n_images: int) -> bytes:
        """What the request's image count adds to the media key: its cap bucket (1, 2 or 3-10 images)."""
        return b"qwen35-pup-refs-%d" % cap_bucket(n_images)

    def prepare(self, kind: str, media: np.ndarray, *, n_images: int) -> Qwen35Image:
        if kind != "image":
            raise ValueError(f"Qwen3.5 PUP does not accept {kind}")
        if media.dtype != np.uint8 or media.ndim != 3 or media.shape[2] != 3 or 0 in media.shape:
            raise ValueError(f"expected a non-empty uint8 RGB [height, width, 3], got {media.dtype} {media.shape}")
        n_refs = cap_bucket(n_images)
        rgb = hf_resize(reference_policy(media, n_refs))
        h, w = rgb.shape[:2]
        return Qwen35Image(patchify(rgb), h // PATCH_SIZE, w // PATCH_SIZE, n_refs)

    def expansion(self, item: Qwen35Image) -> list[tuple[int, int]]:
        # The template already wraps the marker in <|vision_start|> ... <|vision_end|>; HF's processor expands only
        # the <|image_pad|> itself, so the run replacing it is the pads alone.
        return [(self.placeholder_token_ids["image"], item.n_tokens)]

    def grid(self, item: Qwen35Image) -> tuple[int, int, int]:
        """HF image_grid_thw (t, h, w) in patches."""
        return item.grid_thw

    def position_grid(self, item: Qwen35Image) -> list[tuple[int, int, int]]:
        """The encoder's M-RoPE grid (tt_encoder runners/model.py): one (t, h, w) per embedding block in LLM positions,
        after the 2 x 2 merge, so t * h * w is the image's tokens. Decode's offset is the sum over images of
        max(t, h, w) - t * h * w (HF get_rope_index)."""
        t, h, w = item.grid_thw
        return [(t, h // MERGE_SIZE, w // MERGE_SIZE)]

    def stored_nbytes(self, item: Qwen35Image) -> int:
        return media_format.stored_nbytes(item.n_tokens, self.hidden)

    # ------------------------------------------------------------------------------------------ device side --
    def load(self, mesh_device, weights_path: str, kind: str, options: dict) -> None:
        """Build the tower on mesh_device (the caller opens it with device_params) and compile its programs for the
        warm-up sizes. options: "stub_embeddings" (stand-in rows, no chip), "warmup_sizes" ([[h, w], ...]), "precision"
        ("high", the default: VisionModelArgs(high_precision=True) with bf16 weights; "stock": main's bf8 tower, whose
        rows are 0.97-0.99 PCC vs HF), "dtype" (the weights' dtype, "bfloat16" or "bfloat8_b"; default by precision)."""
        if kind not in self.placeholder_token_ids:
            raise ValueError(f"Qwen3.5 PUP does not accept {kind}")
        if self._stub or self._tower is not None:
            raise RuntimeError("load after load: close first")
        if options.get("stub_embeddings"):
            self._stub = True
            return
        if not weights_path or not os.path.isdir(weights_path):
            raise ValueError(f"weights_path must be the Qwen3.5 checkpoint directory, got {weights_path!r}")
        if mesh_device is None:
            raise ValueError("mesh_device is None: load runs the tower on the mesh that the caller opened")
        sizes = [tuple(s) for s in options.get("warmup_sizes", WARMUP_SIZES)]
        import ttnn

        precision = options.get("precision", "high")
        if precision not in ("high", "stock"):
            raise ValueError(f"precision must be 'high' or 'stock', got {precision!r}")
        high = precision == "high"
        dtype_name = options.get("dtype", "bfloat16" if high else "bfloat8_b")
        dtype = {"bfloat8_b": ttnn.bfloat8_b, "bfloat16": ttnn.bfloat16}[dtype_name]
        os.environ["HF_MODEL"] = weights_path  # ModelArgs (VisionModelArgs' base) reads the checkpoint from HF_MODEL
        from models.demos.blackhole.qwen36.tt.vision.model import DropInVisionTransformer
        from models.demos.blackhole.qwen36.tt.vision.vision_model_config import VisionModelArgs

        try:
            args = VisionModelArgs(mesh_device, max_batch_size=1, max_seq_len=4096, high_precision=high)
            self._tower = DropInVisionTransformer(load_visual(weights_path), args, dtype=dtype)
            for h, w in sizes:
                self._rows(Qwen35Image(np.zeros((h * w // PATCH_SIZE**2, ROW_U8), np.uint8), h // 16, w // 16))
        except BaseException as error:
            self._tower = None
            _clear_frames(error)
            gc.collect()
            raise

    def _rows(self, item: Qwen35Image):
        """The tower's merged rows for item: bf16 torch [n_tokens, hidden] on host."""
        import torch

        grid = torch.tensor([item.grid_thw], dtype=torch.long)
        rows = self._tower.forward(pixel_values(item.patches), grid_thw=grid, host_trim=True, to_host=True)
        if tuple(rows.shape) != (item.n_tokens, self.hidden):
            raise RuntimeError(f"the tower gave {tuple(rows.shape)} rows, expected {(item.n_tokens, self.hidden)}")
        return rows

    def encode(self, items: list[Qwen35Image], out: list[memoryview]) -> None:
        """Write each item's stored value (format.Header with the grid, then its rows) into its slot of out."""
        import torch

        for item, buf in zip(items, out, strict=True):
            if buf.readonly or not buf.c_contiguous:
                raise ValueError("a slot must be writable and C-contiguous")
            if buf.nbytes != self.stored_nbytes(item):
                raise ValueError(f"a slot of {buf.nbytes} B for {item.n_tokens} tokens ({self.stored_nbytes(item)} B)")
        if not (self._stub or self._tower is not None):
            raise RuntimeError("encode before load, or after close")
        for item, buf in zip(items, out):
            buf = buf.cast("B")
            media_format.write_header(
                buf, media_format.Header(item.n_tokens, self.hidden, item.grid_thw, item.n_refs, MERGE_SIZE)
            )
            rows = media_format.embeddings(buf, self.hidden)
            if self._stub:
                digest = hashlib.sha256(np.asarray(item.patches.shape).tobytes() + item.patches.tobytes()).digest()
                gen = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little"))
                stub = torch.randn(item.n_tokens, self.hidden, generator=gen) * 0.02
                rows[:] = stub.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
                continue
            try:
                rows[:] = self._rows(item).view(torch.int16).numpy().view(np.uint16)
            except BaseException as error:
                _clear_frames(error)
                raise

    def close(self) -> None:
        """Free the tower. The mesh is the caller's: close leaves it open."""
        loaded = self._tower is not None
        self._stub = False
        self._tower = None
        if loaded:
            gc.collect()
