# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""VAL-T0: host checks of the DeepSeek-V4.1-Flash media module. CPU only: no device, no ttnn, no checkpoint.

    python -m pytest --noconftest models/demos/deepseek_v41_flash/tests/test_media_host.py

`--noconftest` skips the root conftest, which imports ttnn at collection (the `expect_error` fixture below stands in
for its own); the suite also runs under it.

Covers the host-only import, the preprocessing against the checkpoint's `inference/image_processor.py`, the grid and
span bounds, the stored value's format, and the encode path of the plugin with a stand-in encoder. With
$DSV41_HF_MODEL (a checkpoint folder holding `inference/image_processor.py`) the preprocessing is also compared with
the checkpoint's own code.
"""

import ast
import contextlib
import copy
import importlib.util
import io
import json
import math
import os
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image, ImageOps

from models.demos.deepseek_v41_flash.multimodal import format as media_format
from models.demos.deepseek_v41_flash.multimodal import plan
from models.demos.deepseek_v41_flash.multimodal.media import (
    NOT_WIRED,
    VISION_CONFIG,
    DeepSeekV41Media,
    _bf16_bits,
    _stub_rows,
)


@pytest.fixture
def expect_error():
    """The root conftest's ``expect_error`` fixture (the CI triager's [EXPECTED_ERROR] markers), local to this module:
    the host suite runs with ``--noconftest`` because the root conftest imports ttnn at collection."""

    @contextlib.contextmanager
    def expect_error_(error, message):
        names = ", ".join(e.__name__ for e in (error if isinstance(error, tuple) else (error,)))
        logger.info(f'[EXPECTED_ERROR BEGIN] {names} message="{message}"')
        try:
            with pytest.raises(error, match=message) as exc_info:  # allow-pytest.raises: the fixture body, no conftest
                yield exc_info
        finally:
            logger.info(f'[EXPECTED_ERROR END] {names} message="{message}"')

    return expect_error_


PACKAGE = Path(media_format.__file__).parent
HF_MODEL_ENV = "DSV41_HF_MODEL"

# DeepSeek-V4.1-Flash-1214's config.json, the keys this module reads.
HF_CONFIG = {
    "model_type": "deepseek_v41",
    "image_token_id": 129264,
    "text_config": {"model_type": "deepseek_v41_text", "hidden_size": 5120, "num_hidden_layers": 40},
    "vision_config": {
        "model_type": "deepseek_v41_vision",
        "num_hidden_layers": 32,
        "hidden_size": 1024,
        "num_attention_heads": 16,
        "intermediate_size": 2816,
        "patch_size": 14,
        "rope_theta": 10000,
        "downsample_ratio": 3,
        "max_image_tokens": 1024,
        "min_pixels": 295936,
        "max_wh_ratio": None,
    },
}
HF_ARGS = SimpleNamespace(
    vision_patch_size=14,
    vision_max_wh_ratio=None,
    vision_min_pixels=295936,
    vision_downsample_ratio=3,
    vision_max_n_token=1024,
)
MAX_PAYLOAD = 1024 * 5120 * 2 + 16
HEADER = media_format.HEADER_NBYTES


def _noise(width, height, mode="RGB", seed=0):
    pixels = np.random.default_rng(seed + width * 31 + height).integers(0, 256, (height, width, 4), dtype=np.uint8)
    return Image.fromarray(pixels, "RGBA").convert(mode)


def _media():
    return DeepSeekV41Media(HF_CONFIG)


# The checkpoint's `inference/image_processor.py`, as of DeepSeek-V4.1-Flash-1214 (max_wh_ratio None), copied here so
# the host checks need no checkpoint.


def _hf_num_image_tokens(n_llm_h, n_llm_w):
    return n_llm_h * (n_llm_w + 1) + 2


def _hf_llm_grid(best_height, best_width, patch_size, downsample_ratio):
    return math.ceil((best_height // patch_size) / downsample_ratio), math.ceil(
        (best_width // patch_size) / downsample_ratio
    )


def _hf_solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token):
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio
    if max_w_float < 1.0:
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:
        return cell, (max_n_token - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return math.floor(height * beta / patch_size) * patch_size, math.floor(width * beta / patch_size) * patch_size


def _hf_plan_image_grid(width, height, args=HF_ARGS):
    p = args.vision_patch_size
    if 0 < width * height < args.vision_min_pixels:
        ratio = (args.vision_min_pixels / (width * height)) ** 0.5
        width = int(width * ratio)
        height = int(height * ratio)
    best_width = math.ceil(width / p) * p
    best_height = math.ceil(height / p) * p
    n_llm_h, n_llm_w = _hf_llm_grid(best_height, best_width, p, args.vision_downsample_ratio)
    if _hf_num_image_tokens(n_llm_h, n_llm_w) > args.vision_max_n_token:
        best_height, best_width = _hf_solve_resize_ratio(
            height, width, p, args.vision_downsample_ratio, args.vision_max_n_token
        )
        n_llm_h, n_llm_w = _hf_llm_grid(best_height, best_width, p, args.vision_downsample_ratio)
        assert _hf_num_image_tokens(n_llm_h, n_llm_w) <= args.vision_max_n_token
    return n_llm_h, n_llm_w, best_height, best_width


def _hf_load_image(image, plan_fn=_hf_plan_image_grid):
    """`load_image` of the checkpoint for a decoded image: patches bf16 [n, 3, 14, 14], and the grids."""
    p = 14
    image = image.convert("RGB")
    n_llm_h, n_llm_w, best_height, best_width = plan_fn(image.width, image.height)
    n_vit_h, n_vit_w = best_height // p, best_width // p
    image = ImageOps.pad(image, (best_width, best_height), color=(127, 127, 127))
    x = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255
    x = ((x - 0.5) / 0.5).to(torch.bfloat16)
    patches = x.reshape(3, n_vit_h, p, n_vit_w, p).permute(1, 3, 0, 2, 4).reshape(n_vit_h * n_vit_w, 3, p, p)
    return patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w


def _hf_checkpoint_module():
    folder = os.environ.get(HF_MODEL_ENV)
    path = Path(folder or "") / "inference" / "image_processor.py"
    if not folder or not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("dsv41_image_processor", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


# Host-only import


def test_host_paths_import_no_ttnn_and_no_torch():
    code = (
        "import sys, io, numpy as np\n"
        "from PIL import Image\n"
        "from models.demos.deepseek_v41_flash.multimodal import format, plan\n"
        "from models.demos.deepseek_v41_flash.multimodal.media import DeepSeekV41Media\n"
        "import json\n"
        f"media = DeepSeekV41Media(json.loads({json.dumps(HF_CONFIG)!r}))\n"
        "item = media.prepare_image(Image.new('RGB', (640, 480), (1, 2, 3)))\n"
        "media.expansion(item); media.token_types(item); media.stored_nbytes(item); assert media.device_params == {}\n"
        "plan.plan_image_grid(1000, 1); plan.fold_span(np.zeros((6, 8), np.uint16), np.zeros((3, 8), np.uint16), 2, 3)\n"
        "buf = memoryview(bytearray(media.stored_nbytes(item)))\n"
        "media.load(None, None, 'image', {'stub_embeddings': True}); media.encode([item], [buf]); media.close()\n"
        "format.Header.read(buf); format.embeddings(buf)\n"
        "assert 'ttnn' not in sys.modules, 'ttnn was imported'\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=PACKAGE.parents[3])
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("path", sorted(PACKAGE.glob("*.py")), ids=lambda p: p.name)
def test_no_module_level_ttnn_import(path):
    """ttnn may be imported only inside load, encode and device_params (and the hooks they call): a top-level import
    would open the stack in every process that only prepares images."""
    tree = ast.parse(path.read_text())
    for node in tree.body:
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        elif isinstance(node, (ast.If, ast.Try)):  # `if TYPE_CHECKING:` and guarded imports
            names = [n.module or "" for n in ast.walk(node) if isinstance(n, ast.ImportFrom)]
            names += [a.name for n in ast.walk(node) if isinstance(n, ast.Import) for a in n.names]
        assert not any(n == "ttnn" or n.startswith("ttnn.") for n in names), f"{path.name} imports {names} at top level"


def test_no_gpl_video_dependency():
    for path in PACKAGE.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            names += [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            assert not any(n == "av" or n.startswith("av.") for n in names), f"{path.name} imports PyAV"


# Config and constants


def test_locked_constants_are_the_checkpoints():
    assert VISION_CONFIG.items() <= {**HF_CONFIG["vision_config"]}.items()
    assert (plan.PATCH_SIZE, plan.DOWNSAMPLE, plan.MAX_IMAGE_TOKENS, plan.MIN_PIXELS) == (14, 3, 1024, 295936)
    assert (plan.IMAGE_TOKEN_ID, media_format.HIDDEN) == (129264, 5120)
    assert media_format.MAX_STORED_NBYTES == MAX_PAYLOAD == 10_485_776
    media = _media()
    assert media.placeholder_token_ids == {"image": 129264} and media.hidden == 5120
    assert media.device_params == {}


@pytest.mark.parametrize(
    "path, value, message",
    [
        (("text_config", "hidden_size"), 6144, "text_config.hidden_size is 6144"),
        (("vision_config", "patch_size"), 16, "vision_config.patch_size is 16"),
        (("vision_config", "downsample_ratio"), 2, "downsample_ratio is 2"),
        (("vision_config", "max_image_tokens"), 2048, "max_image_tokens is 2048"),
        (("vision_config", "min_pixels"), 0, "min_pixels is 0"),
        (("vision_config", "max_wh_ratio"), 200, "max_wh_ratio is 200"),
        (("vision_config", "hidden_size"), 1152, "vision_config.hidden_size is 1152"),
        (("image_token_id",), 100, "image_token_id is 100"),
    ],
)
def test_refuses_another_config(expect_error, path, value, message):
    config = copy.deepcopy(HF_CONFIG)
    target = config
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with expect_error(ValueError, message):
        DeepSeekV41Media(config)


@pytest.mark.parametrize(
    "path, value",
    [
        (("vision_config", "patch_size"), 14.0),
        (("vision_config", "downsample_ratio"), 3.0),
        (("vision_config", "max_image_tokens"), 1024.0),
        (("vision_config", "min_pixels"), 295936.0),
        (("vision_config", "max_wh_ratio"), 0),
        (("vision_config", "hidden_size"), 1024.0),
        (("text_config", "hidden_size"), 5120.0),
        (("vision_config", "patch_size"), "14"),
        (("image_token_id",), 129264.0),
    ],
)
def test_refuses_a_config_value_of_another_type(expect_error, path, value):
    """14.0 == 14, but a float patch size would give the planner float canvas sizes, which Pillow refuses."""
    config = copy.deepcopy(HF_CONFIG)
    target = config
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with expect_error(ValueError, f"{path[-1]} is {value!r}"):
        DeepSeekV41Media(config)


def test_the_planner_is_built_from_the_canonical_ints():
    media = _media()
    assert {type(v) for v in vars(media._spec).values()} == {int}
    item = media.prepare_image(Image.new("RGB", (640, 480)))  # Pillow takes the canvas sizes
    assert all(type(n) is int for n in (item.n_llm_h, item.n_llm_w, item.width, item.height))


def test_refuses_a_config_without_vision(expect_error):
    with expect_error(ValueError, "no vision_config"):
        DeepSeekV41Media({k: v for k, v in HF_CONFIG.items() if k != "vision_config"})
    with expect_error(ValueError, "vision_config has no patch_size"):
        DeepSeekV41Media({**HF_CONFIG, "vision_config": {"max_wh_ratio": None}})


# Preprocessing


GOLDEN = [  # (width, height) -> (n_llm_h, n_llm_w, canvas height, canvas width), from the checkpoint's plan_image_grid
    ((1, 1), (13, 13, 546, 546)),
    ((14, 14), (13, 13, 546, 546)),
    ((544, 544), (13, 13, 546, 546)),
    ((640, 480), (12, 16, 490, 644)),
    ((300, 200), (11, 16, 448, 672)),
    ((1920, 1080), (23, 41, 966, 1708)),
    ((1080, 1920), (41, 23, 1708, 966)),
    ((4000, 3000), (27, 36, 1134, 1512)),
    ((10000, 10000), (31, 31, 1302, 1302)),
    ((1024, 1024), (25, 25, 1036, 1036)),
    ((2048, 1024), (22, 44, 924, 1848)),
    ((1000, 1), (1, 410, 28, 17206)),
    ((1, 1000), (410, 1, 17206, 28)),
    ((100000, 1), (1, 1021, 42, 42882)),
    ((1, 100000), (511, 1, 21462, 42)),
    ((100000, 100000), (31, 31, 1302, 1302)),
    ((700, 5), (2, 154, 56, 6440)),
    ((3000, 50), (2, 101, 70, 4214)),
    ((1282, 8), (1, 164, 42, 6888)),
]


@pytest.mark.parametrize("size, want", GOLDEN, ids=[f"{w}x{h}" for (w, h), _ in GOLDEN])
def test_plan_matches_the_checkpoint(size, want):
    p = plan.plan_image_grid(*size)
    assert (*p.llm_grid, *p.canvas) == want
    assert p.vit_grid == (want[2] // 14, want[3] // 14)
    assert want[:2] + want[2:] == (*_hf_plan_image_grid(*size),)


def test_plan_matches_the_checkpoint_on_a_sweep():
    rng = np.random.default_rng(0)
    sizes = [tuple(int(v) for v in rng.integers(1, 6000, 2)) for _ in range(3000)]
    sizes += [(int(w), int(h)) for w in (1, 2, 3, 7, 41, 42, 43) for h in rng.integers(1, 200000, 30)]
    sizes += [(int(h), int(w)) for w in (1, 2, 3, 7, 41, 42, 43) for h in rng.integers(1, 200000, 30)]
    for size in sizes:
        p = plan.plan_image_grid(*size)
        assert (*p.llm_grid, *p.canvas) == _hf_plan_image_grid(*size), size


@pytest.mark.parametrize("size", [(448, 448), (333, 517), (60, 100), (1000, 1), (1, 1000), (97, 1013), (2500, 3100)])
@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P"])
def test_prepare_matches_the_checkpoint(size, mode):
    """The canvas, the grids and the bf16 patches are `load_image`'s, in every mode the service may decode to."""
    image = _noise(*size, mode)
    item = _media().prepare_image(image)
    patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = _hf_load_image(image)
    assert (item.n_vit_h, item.n_vit_w, item.n_llm_h, item.n_llm_w) == (n_vit_h, n_vit_w, n_llm_h, n_llm_w)
    assert item.pixels.dtype == np.uint8 and item.pixels.shape == (n_vit_h * 14, n_vit_w * 14, 3)
    assert (item.width, item.height) == size
    assert torch.equal(_media().pixel_values(item), patches)
    assert patches.dtype == torch.bfloat16 and patches.shape == (n_vit_h * n_vit_w, 3, 14, 14)


def test_prepare_matches_the_checkpoints_own_code():
    module = _hf_checkpoint_module()
    if module is None:
        pytest.skip(f"${HF_MODEL_ENV} is not a DeepSeek-V4.1-Flash checkpoint folder")
    media = _media()
    for size in [
        (1, 1),
        (640, 480),
        (1920, 1080),
        (4000, 3000),
        (1000, 1),
        (1, 1000),
        (1282, 8),
        (60000, 1),
        (73, 29),
    ]:
        image = _noise(*size)
        buf = io.BytesIO()
        image.save(buf, "PNG")
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = module.load_image({"data": buf.getvalue()}, HF_ARGS)
        item = media.prepare_image(image)
        assert (item.n_vit_h, item.n_vit_w, item.n_llm_h, item.n_llm_w) == (n_vit_h, n_vit_w, n_llm_h, n_llm_w)
        assert torch.equal(media.pixel_values(item), patches), size


def test_exif_orientation_is_not_applied():
    image = Image.new("RGB", (640, 480), (0, 0, 0))
    image.paste((255, 0, 0), (0, 0, 320, 480))  # left half red
    plain = _media().prepare_image(image)

    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 clockwise: PIL's exif_transpose would swap the sides
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=100, subsampling=0, exif=exif)
    tagged = Image.open(io.BytesIO(buf.getvalue()))
    assert tagged.getexif()[0x0112] == 6 and tagged.size == (640, 480)
    assert ImageOps.exif_transpose(tagged).size == (480, 640)  # what the checkpoint does not do

    item = _media().prepare_image(tagged)
    assert (item.width, item.height) == (640, 480) and item.grid == plain.grid == (12, 16)
    assert item.pixels.shape == plain.pixels.shape
    left, right = item.pixels[:, : item.pixels.shape[1] // 4], item.pixels[:, -item.pixels.shape[1] // 4 :]
    assert left[..., 0].mean() > 200 and right[..., 0].mean() < 50  # still red on the left


def test_rgba_alpha_is_dropped_not_composited():
    """The checkpoint's convert("RGB") keeps the colour under the alpha: a transparent black pixel is black."""
    media = _media()
    clear_black = media.prepare_image(Image.new("RGBA", (546, 546), (0, 0, 0, 0)))
    assert clear_black.pixels.shape == (546, 546, 3) and not clear_black.pixels.any()
    clear_red = media.prepare_image(Image.new("RGBA", (546, 546), (255, 0, 0, 0)))
    assert (clear_red.pixels == (255, 0, 0)).all()
    palette = Image.new("P", (546, 546), 0)
    palette.putpalette([0, 0, 0] + [9, 9, 9] * 255)
    palette.info["transparency"] = 0
    assert not media.prepare_image(palette).pixels.any()


def test_padding_is_grey_127_and_centered():
    white = Image.new("RGB", (81, 100), (255, 255, 255))
    canvas = _media().prepare_image(white).pixels
    assert canvas.shape[:2] == (616, 490)  # narrower than the picture: bands of fill above and below it
    picture = (canvas != 127).all(axis=(1, 2))  # rows that hold the picture
    top, bottom = int(picture.argmax()), int(picture[::-1].argmax())
    assert 0 < top and 0 < bottom and abs(top - bottom) <= 1  # centered
    assert (canvas[:top] == 127).all() and (canvas[canvas.shape[0] - bottom :] == 127).all()
    assert (canvas[top:-bottom] == 255).all()


@pytest.mark.parametrize("size", [(0, 0), (0, 10), (10, 0), (0, 4000)])
def test_zero_area_image_raises(expect_error, size):
    with expect_error(ValueError, "no area"):
        _media().prepare_image(Image.new("RGB", size))
    with expect_error(ValueError, "no area"):
        plan.plan_image_grid(*size)


@pytest.mark.parametrize("size", [(-1, 5), (5, -1), (-3, -3)])
def test_planner_refuses_a_negative_side(expect_error, size):
    with expect_error(ValueError, "no area"):
        plan.plan_image_grid(*size)


def test_undecodable_image_raises(expect_error):
    buf = io.BytesIO()
    _noise(300, 300).save(buf, "PNG")
    truncated = Image.open(
        io.BytesIO(buf.getvalue()[: len(buf.getvalue()) // 2])
    )  # the header decodes, the rows do not
    with expect_error(ValueError, "cannot be decoded"):
        _media().prepare_image(truncated)


def test_prepare_takes_a_pil_image(expect_error):
    with expect_error(TypeError, "PIL image"):
        _media().prepare_image(np.zeros((8, 8, 3), np.uint8))


@pytest.mark.parametrize("size", [(1000, 1), (1, 1000), (5000, 3), (20000, 7), (60000, 1), (1, 40000)])
def test_extreme_aspect_ratios_succeed(size):
    item = _media().prepare_image(Image.new("RGB", size, (10, 200, 30)))
    assert 4 <= item.n_tokens <= 1024
    assert item.pixels.shape == (item.n_vit_h * 14, item.n_vit_w * 14, 3)
    assert (item.pixels == (10, 200, 30)).all(axis=-1).any()  # the picture survived the resize


@pytest.mark.parametrize("size", [(100000, 1), (1, 100000), (10**6, 3)])
def test_an_image_too_thin_to_leave_a_pixel_is_refused(expect_error, size):
    """Past about 85,000:1 the resize leaves no pixel of the picture: Pillow 13 would pad a blank canvas, an older one
    raises, and the frontend's planner refuses it, so the module does too."""
    with expect_error(ValueError, "too thin to leave a pixel"):
        _media().prepare_image(Image.new("RGB", size))


def test_placed_size_is_pillows():
    for size in [(640, 480), (81, 100), (1000, 1), (1, 1000), (1920, 1080), (5000, 3), (60000, 1), (73, 29)]:
        canvas = plan.plan_image_grid(*size).canvas
        picture = ImageOps.contain(Image.new("RGB", size), (canvas[1], canvas[0]))
        assert plan.placed_size(*size, canvas) == (picture.height, picture.width), size


def test_item_pickles_and_keeps_no_image():
    media = _media()
    item = media.prepare_image(_noise(200, 300))
    # The service sends items to a worker process: the item must pickle. The bytes are this test's own.
    again = pickle.loads(pickle.dumps(item))
    assert again.grid == item.grid and np.array_equal(again.pixels, item.pixels)
    assert (again.width, again.height) == (200, 300)
    assert not any(isinstance(v, Image.Image) for v in vars(item).values())


# Grid and span bounds


def test_minimum_span_is_167_tokens():
    """The smallest span any image makes is one row of 164 cells; nothing smaller is reachable."""
    smallest = plan.plan_image_grid(1282, 8)
    assert smallest.llm_grid == (1, 164) and smallest.n_tokens == 167
    best = 10**9
    for h in range(1, 120):
        for w in range(1, 9000, 5):
            for size in ((w, h), (h, w)):
                best = min(best, plan.plan_image_grid(*size).n_tokens)
    assert best == 167
    item = _media().prepare_image(Image.new("RGB", (1282, 8)))
    assert item.n_tokens == 167 and _media().expansion(item) == [(129264, 167)]


def test_a_1x1_image_is_scaled_up_to_min_pixels():
    p = plan.plan_image_grid(1, 1)
    assert p.canvas == (546, 546) and p.llm_grid == (13, 13) and p.n_tokens == 184


def _size_of_span(n_tokens):
    return next(
        (w, h)
        for w in range(100, 5000, 43)
        for h in range(100, 5000, 47)
        if plan.plan_image_grid(w, h).n_tokens == n_tokens
    )


def test_the_largest_span_fits_and_is_reached():
    sizes = [(w, h) for w in range(100, 5000, 43) for h in range(100, 5000, 47)]
    assert max(plan.plan_image_grid(*s).n_tokens for s in sizes) == 1024
    p = plan.plan_image_grid(*_size_of_span(1024))
    assert p.n_tokens == 1024 == p.llm_grid[0] * (p.llm_grid[1] + 1) + 2
    assert media_format.stored_nbytes(p.n_tokens) == MAX_PAYLOAD


def test_bounds_hold_for_every_planned_size():
    rng = np.random.default_rng(1)
    sizes = [tuple(int(v) for v in rng.integers(1, 20000, 2)) for _ in range(4000)]
    sizes += [(int(w), 1) for w in rng.integers(1, 10**6, 200)] + [(1, int(h)) for h in rng.integers(1, 10**6, 200)]
    sizes += [(10**9, 1), (1, 10**9), (10**9, 10**9), (2**31, 3), (7, 2**31)]
    for size in sizes:
        p = plan.plan_image_grid(*size)
        n_h, n_w = p.llm_grid
        assert n_h * (n_w + 1) + 2 <= 1024, size
        assert 167 <= p.n_tokens <= 1024, size
        assert p.padded_vit_patches() == 9 * n_h * n_w <= 9216, size  # the aligner's 3x3 blocks, partial ones padded
        assert p.n_vit_patches <= p.padded_vit_patches(), size
        assert p.canvas[0] % 14 == 0 and p.canvas[1] % 14 == 0 and p.vit_grid == (p.canvas[0] // 14, p.canvas[1] // 14)
        assert -(-p.vit_grid[0] // 3) == n_h and -(-p.vit_grid[1] // 3) == n_w
        assert media_format.stored_nbytes(p.n_tokens, 5120) <= MAX_PAYLOAD, size
        assert p.n_cells == n_h * n_w and p.n_tokens == n_h * n_w + n_h + 2


def test_padded_patch_bound_is_tight_enough():
    assert 1024 * 9 == 9216
    sizes = [(w, h) for w in range(100, 5000, 43) for h in range(100, 5000, 47)]
    assert max(plan.plan_image_grid(*s).padded_vit_patches() for s in sizes) <= 9216


def test_every_prepared_image_fits_its_slot():
    media = _media()
    for size in [(1, 1), (640, 480), (4000, 3000), (1, 3000), (3000, 1)]:
        item = media.prepare_image(Image.new("RGB", size, (5, 5, 5)))
        assert media.stored_nbytes(item) <= MAX_PAYLOAD
        assert media.stored_nbytes(item) == HEADER + item.n_tokens * 5120 * 2
        assert media.expansion(item) == [(129264, item.n_tokens)]


def test_spec_validation(expect_error):
    with expect_error(ValueError, "at least 4 tokens"):
        plan.GridSpec(max_tokens=3)
    with expect_error(ValueError, "must be positive"):
        plan.GridSpec(patch_size=0)
    tiny = plan.GridSpec(max_tokens=4)  # one cell, one separator, two delimiters
    assert plan.plan_image_grid(5000, 10, tiny).n_tokens <= 4


# Token layout


def test_token_types_and_fold_span():
    types = plan.token_types(2, 3)
    assert types.tolist() == [0, 1, 1, 1, 2, 1, 1, 1, 2, 3]
    assert len(types) == plan.span_tokens(2, 3) == 10
    rows = np.arange(6 * 4, dtype=np.uint16).reshape(6, 4) + 100
    delimiters = np.array([[1] * 4, [2] * 4, [3] * 4], np.uint16)
    folded = plan.fold_span(rows, delimiters, 2, 3)
    assert folded.shape == (10, 4) and folded.dtype == np.uint16
    for position, kind in enumerate(types):
        if kind == plan.IMAGE:
            continue
        assert (folded[position] == {plan.IMAGE_START: 1, plan.IMAGE_NEW_LINE: 2, plan.IMAGE_END: 3}[kind]).all()
    assert np.array_equal(folded[types == plan.IMAGE], rows)  # reading order


def test_fold_span_rejects_bad_rows(expect_error):
    good = np.zeros((6, 4), np.uint16), np.zeros((3, 4), np.uint16)
    with expect_error(ValueError, "bf16 bit patterns"):
        plan.fold_span(good[0].astype(np.float32), good[1], 2, 3)
    with expect_error(ValueError, "aligner rows for a 2x3 grid"):
        plan.fold_span(good[0][:5], good[1], 2, 3)
    with expect_error(ValueError, "delimiters"):
        plan.fold_span(good[0], np.zeros((2, 4), np.uint16), 2, 3)


def test_padded_vit_patches_use_the_plans_downsample():
    spec = plan.GridSpec(patch_size=14, downsample=4, min_pixels=0, max_tokens=1024)
    p = plan.plan_image_grid(112, 112, spec)
    assert p.vit_grid == (8, 8) and p.llm_grid == (2, 2) and p.downsample == 4
    assert p.padded_vit_patches() == 64  # whole 4x4 blocks of the 8x8 grid
    odd = plan.plan_image_grid(98, 112, spec)  # 7x8 patches: the last column of blocks is partly padding
    assert odd.vit_grid == (8, 7) and odd.padded_vit_patches() == 64 > odd.n_vit_patches == 56
    default = plan.plan_image_grid(630, 630)  # the checkpoint's spec: 45x45 patches in 15x15 blocks of 3x3
    assert default.downsample == 3 and default.padded_vit_patches() == 2025 == default.n_vit_patches


def test_token_types_count_matches_the_planned_span():
    for size in [(640, 480), (1282, 8), (1, 1000)]:
        p = plan.plan_image_grid(*size)
        types = plan.token_types(*p.llm_grid)
        assert len(types) == p.n_tokens and (types == plan.IMAGE).sum() == p.n_cells
        assert types[0] == plan.IMAGE_START and types[-1] == plan.IMAGE_END
        assert (types == plan.IMAGE_NEW_LINE).sum() == p.llm_grid[0]


# format.py


def _value(grid, hidden=5120, fill=None):
    n = plan.span_tokens(*grid)
    buf = memoryview(bytearray(media_format.stored_nbytes(n, hidden)))
    media_format.Header(media_format.MediaKind.IMAGE, grid).write(buf)
    if fill is not None:
        media_format.embeddings(buf, hidden)[:] = fill
    return buf


@pytest.mark.parametrize("grid", [(1, 1), (13, 13), (1, 164), (511, 1), (14, 72), (31, 31)])
def test_header_round_trip(grid):
    buf = _value(grid)
    header = media_format.Header.read(buf)
    assert header == media_format.Header(media_format.MediaKind.IMAGE, grid)
    assert header.n_tokens == grid[0] * (grid[1] + 1) + 2
    assert len(bytes(buf)[:HEADER]) == 16 == media_format.HEADER_NBYTES
    assert media_format.Header.read(bytes(buf)) == header  # any buffer, not just a memoryview
    assert media_format.Header.read(bytearray(buf)) == header


def test_header_bytes_are_the_wire_format():
    buf = memoryview(bytearray(16))
    media_format.Header(media_format.MediaKind.IMAGE, (13, 17)).write(buf)
    assert bytes(buf) == bytes([0]) + bytes(7) + (13).to_bytes(4, "little") + (17).to_bytes(4, "little")


@pytest.mark.parametrize(
    "grid",
    [
        (0, 5),
        (5, 0),
        (-1, 5),
        (5, -1),
        (1.0, 5),
        ("3", 5),
        (3,),
        (1, 2, 3),
        (2**32, 1),
        (32, 32),
        (1, 1023),
        (512, 1),
    ],
)
def test_header_rejects_a_bad_grid(expect_error, grid):
    with expect_error(ValueError, "grid .* is not two positive token counts|folds to"):
        media_format.Header(media_format.MediaKind.IMAGE, grid)


def test_header_rejects_an_unknown_kind(expect_error):
    with expect_error(ValueError, "unknown media kind"):
        media_format.Header("video", (2, 2))
    raw = bytearray(_value((2, 2)))
    raw[0] = 7
    with expect_error(ValueError, "unknown media kind 7"):
        media_format.Header.read(raw)


def test_a_zeroed_slot_records_no_grid(expect_error):
    """A value that records no grid (zeros, as the prefill runtime's stub reader writes) is an image of no known grid."""
    zeros = bytes(HEADER + 5120 * 2 * 7)
    header = media_format.Header.read(zeros)
    assert header == media_format.Header("image") == media_format.Header(media_format.MediaKind.IMAGE, None)
    assert header.grid is None and header.n_tokens is None
    assert media_format.embeddings(memoryview(zeros)).shape == (7, 5120)  # no grid to check the 7 rows against
    buf = memoryview(bytearray(HEADER))
    media_format.Header("image").write(buf)
    assert bytes(buf) == bytes(HEADER)


@pytest.mark.parametrize("grid", [(0, 5), (5, 0)])
def test_a_half_zero_grid_is_refused(expect_error, grid):
    raw = bytearray(HEADER + 5120 * 2)
    raw[8:12], raw[12:16] = (grid[0]).to_bytes(4, "little"), (grid[1]).to_bytes(4, "little")
    with expect_error(ValueError, "is not two positive token counts"):
        media_format.Header.read(raw)
    with expect_error(ValueError, "is not two positive token counts"):
        media_format.embeddings(memoryview(raw))
    with expect_error(ValueError, "is not two positive token counts"):
        media_format.Header("image", grid)


def test_header_takes_the_kind_or_its_name(expect_error):
    assert media_format.Header("image", (2, 3)) == media_format.Header(media_format.MediaKind.IMAGE, (2, 3))
    assert media_format.Header("image").kind is media_format.MediaKind.IMAGE
    buf = memoryview(bytearray(HEADER))
    media_format.Header("image", (2, 3)).write(buf)
    assert media_format.Header.read(buf).kind is media_format.MediaKind.IMAGE
    for kind in ("video", "", None, 3):
        with expect_error(ValueError, "unknown media kind"):
            media_format.Header(kind)


def test_a_recorded_grid_still_checks_the_rows(expect_error):
    with expect_error(ValueError, "rows for a \\(2, 3\\) grid"):
        media_format.embeddings(_value((2, 3), 16)[: -16 * 2], 16)  # one row short of the grid's 10
    assert media_format.embeddings(_value((2, 3), 16), 16).shape == (10, 16)


def test_stub_embedding_reader_round_trips():
    """The prefill runtime's stub reader writes `Header(kind)` with kind "image" and no grid, then fills the rows."""
    from models.demos.common.prefill.media.fetch import media_rows
    from models.demos.common.prefill.media.stub_keys import stub_media_key
    from models.demos.common.prefill.media.stub_reader import StubEmbeddingReader

    reader = StubEmbeddingReader(media_format, 5120)
    for tokens in (167, 1024, 1):
        key = stub_media_key(tokens, 0)
        value = reader.fetch(key)
        assert len(value) == reader.size(key) == media_format.stored_nbytes(tokens, 5120)
        assert media_format.Header.read(value) == media_format.Header(media_format.MediaKind.IMAGE)
        rows = media_format.embeddings(value, 5120)
        assert rows.shape == (tokens, 5120) and rows.dtype == np.uint16 and rows.any()
        assert media_rows(media_format, 5120)(key, value).shape == (tokens, 5120)
    again = media_format.embeddings(reader.fetch(stub_media_key(167, 0)))  # kept, seeded by the key
    assert again.shape == (167, 5120) and np.array_equal(
        again, media_format.embeddings(reader.fetch(stub_media_key(167, 0)))
    )
    reader.close()


def test_format_errors_hold_no_view(expect_error):
    """A reader may close its shared memory while it still holds the error: no error may keep an export of the buffer."""
    stored = bytearray(media_format.stored_nbytes(1, 64) - 2)  # not whole rows
    stored[0] = len(media_format.KINDS)  # and an unknown kind
    padded = bytearray(media_format.stored_nbytes(1, 64))
    padded[3] = 1  # nonzero padding
    short = bytearray(8)
    views = [memoryview(buf) for buf in (stored, padded, short)]
    raised = []
    for view in views:
        with expect_error(ValueError, "") as error:
            media_format.Header.read(view)
        raised.append(error)
    with expect_error(ValueError, "unknown media kind") as error:
        media_format.embeddings(views[0], 64)
    raised.append(error)
    stored[0] = 0
    with expect_error(ValueError, "whole bf16 rows") as error:
        media_format.embeddings(views[0], 64)
    raised.append(error)
    with expect_error(ValueError, "is not a header and whole bf16 rows|shorter than") as error:
        media_format.embeddings(views[2], 64)
    raised.append(error)
    mismatched = bytearray(media_format.stored_nbytes(9, 64))
    media_format.Header("image", (2, 3)).write(mismatched)  # a grid of 10 rows over 9
    mismatched_view = memoryview(mismatched)
    with expect_error(ValueError, "folds to 10 tokens") as error:
        media_format.embeddings(mismatched_view, 64)
    raised.append(error)
    for view in (*views, mismatched_view):
        view.release()  # as SharedMemory.close does
    for buf in (stored, padded, short, mismatched):
        buf.append(0)  # a bytearray cannot grow while any view of it is alive, such as one an error's frames hold
    assert all(error.value.__traceback__ for error in raised)  # the errors were held until here


def test_a_view_that_is_not_c_contiguous_is_a_value_error(expect_error):
    strided = memoryview(bytearray(2 * (HEADER + 5120 * 2)))[::2]
    assert not strided.c_contiguous
    with expect_error(ValueError, "C-contiguous"):
        media_format.Header.read(strided)
    with expect_error(ValueError, "C-contiguous"):
        media_format.embeddings(strided)
    two_d = memoryview(np.zeros((4, 16), np.uint8)[:, :8])
    with expect_error(ValueError, "C-contiguous"):
        media_format.Header.read(two_d)


@pytest.mark.parametrize("nbytes", [0, 1, 15])
def test_short_buffers_are_rejected(expect_error, nbytes):
    with expect_error(ValueError, "shorter than its 16 B header"):
        media_format.Header.read(bytes(nbytes))
    with expect_error(ValueError, "shorter than its 16 B header"):
        media_format.embeddings(memoryview(bytearray(nbytes)))


def test_nonzero_padding_is_rejected(expect_error):
    for at in range(1, 8):
        raw = bytearray(_value((2, 2), hidden=16))
        raw[at] = 1
        with expect_error(ValueError, "padding is not zero"):
            media_format.Header.read(raw)


def test_embeddings_reject_malformed_rows(expect_error):
    hidden = 16
    good = bytes(_value((2, 3), hidden))
    assert media_format.embeddings(memoryview(bytearray(good)), hidden).shape == (10, 16)
    with expect_error(ValueError, "not a header and whole bf16 rows"):
        media_format.embeddings(memoryview(bytearray(good[:-1])), hidden)
    with expect_error(ValueError, "not a header and whole bf16 rows"):
        media_format.embeddings(memoryview(bytearray(good[:HEADER])), hidden)  # a header and no rows
    with expect_error(ValueError, "9 rows for a \\(2, 3\\) grid, which folds to 10"):
        media_format.embeddings(memoryview(bytearray(good[: -hidden * 2])), hidden)
    with expect_error(ValueError, "11 rows for a \\(2, 3\\) grid, which folds to 10"):
        media_format.embeddings(memoryview(bytearray(good + bytes(hidden * 2))), hidden)
    strided = memoryview(bytearray(2 * len(good)))[::2]
    with expect_error(ValueError, "C-contiguous"):
        media_format.embeddings(strided, hidden)


def test_embeddings_are_bf16_rows_that_write_through():
    grid = (4, 5)
    buf = _value(grid)
    rows = media_format.embeddings(buf)
    assert rows.shape == (plan.span_tokens(*grid), 5120) == (26, 5120) and rows.dtype == np.uint16
    assert rows.flags.writeable and rows.flags.c_contiguous
    rows[3, 7] = 0x3F80  # 1.0 in bf16
    assert np.frombuffer(buf, np.uint8, offset=HEADER + (3 * 5120 + 7) * 2, count=2).tolist() == [0x80, 0x3F]
    assert media_format.embeddings(memoryview(bytes(buf)))[3, 7] == 0x3F80  # a read-only value reads too


def test_row_alignment():
    """The header and each row are multiples of 16 B, so every row starts 16-byte aligned behind the header."""
    row = 5120 * 2
    assert HEADER % 16 == 0 and row % 16 == 0
    buf = _value((6, 7))
    rows = media_format.embeddings(buf)
    assert rows.strides == (row, 2) and rows.shape == (6 * 8 + 2, 5120)
    start = np.frombuffer(buf, np.uint8).__array_interface__["data"][0]
    assert rows.__array_interface__["data"][0] - start == HEADER  # row i starts at 16 + i * 10240
    assert [HEADER + i * row for i in (0, 1, 25)] == [16, 10256, 256016]


def test_stored_nbytes():
    assert media_format.stored_nbytes(167) == 16 + 167 * 10240
    assert media_format.stored_nbytes(1024) == media_format.MAX_STORED_NBYTES == 10_485_776
    assert media_format.stored_nbytes(1024) == 10 * 2**20 + 16  # 10.0 MiB + 16 B
    assert media_format.stored_nbytes(3, 8) == 16 + 48


def test_value_of_the_largest_span_round_trips():
    p = plan.plan_image_grid(*_size_of_span(1024))
    buf = _value(p.llm_grid, fill=0x4000)
    assert buf.nbytes == MAX_PAYLOAD
    rows = media_format.embeddings(buf)
    assert rows.shape == (1024, 5120) and (rows == 0x4000).all()


def test_bf16_helper_matches_torch():
    x = np.random.default_rng(3).standard_normal(5000).astype(np.float32) * 10
    want = torch.from_numpy(x).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    assert np.array_equal(_bf16_bits(x), want)
    assert _bf16_bits(np.array([1.0, -2.0], np.float32)).tolist() == [0x3F80, 0xC000]


def test_bf16_helper_keeps_nans_and_specials():
    # NaN payloads whose rounding add would carry into Inf or wrap past 2**32, a quiet NaN, Inf and the extremes.
    patterns = np.array(
        [
            0x7F800001,
            0x7FFFFFFF,
            0xFFFFFFFF,
            0xFF800001,
            0x7FC00000,
            0xFFC00000,
            0x7F800000,
            0xFF800000,
            0x00000001,
            0x80000001,
            0x007FFFFF,
            0x7F7FFFFF,
            0x7F7F8000,
            0x7F7FC000,
        ],
        np.uint32,
    )
    x = patterns.view(np.float32)
    got = _bf16_bits(x)
    want = torch.from_numpy(x.copy()).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    nan = np.isnan(x)
    assert nan.sum() == 6
    assert np.array_equal(got[~nan], want[~nan])
    assert np.isnan((got[nan].astype(np.uint32) << 16).view(np.float32)).all()
    assert np.array_equal(got[nan] >> 15, (patterns[nan] >> 31).astype(np.uint16))  # the sign survives
    assert _bf16_bits(np.array([0x7FC00000], np.uint32).view(np.float32)).tolist() == [0x7FC0]


# Plugin: contract and encode with a stand-in encoder


def _slot(media, item):
    return memoryview(bytearray(media.stored_nbytes(item)))


def test_stub_encode_writes_a_value_prefill_reads(expect_error):
    media = _media()
    item = media.prepare_image(_noise(448, 672))
    media.load(None, None, "image", {"stub_embeddings": True})
    buf = _slot(media, item)
    with expect_error(ValueError, "C-contiguous"):
        media.encode([item], [buf[:-1]])
    assert not any(buf)
    media.encode([item], [buf])
    assert media_format.Header.read(buf) == media_format.Header(media_format.MediaKind.IMAGE, item.grid)
    assert np.array_equal(media_format.embeddings(buf), _stub_rows(item, 5120))
    assert media_format.embeddings(buf).shape == (item.n_tokens, 5120)
    other = _slot(media, item)
    media.encode([item], [other.cast("H")])  # a slot of another format
    assert bytes(other) == bytes(buf)
    media.close()


def test_stub_rows_are_seeded_by_the_pixels():
    media = _media()
    a, b = media.prepare_image(_noise(300, 300, seed=1)), media.prepare_image(_noise(300, 300, seed=2))
    assert np.array_equal(_stub_rows(a, 64), _stub_rows(a, 64)) and not np.array_equal(
        _stub_rows(a, 64), _stub_rows(b, 64)
    )


def _encode_error_leaves_the_slot_free(media, item, expect_error, error, message):
    slot = bytearray(media.stored_nbytes(item))
    view = memoryview(slot)
    with expect_error(error, message) as held:
        media.encode([item], [view])
    view.release()  # as SharedMemory.close does
    slot.append(0)  # a bytearray cannot grow while any view of it is alive, such as one the error's frames hold
    assert held.value.__traceback__  # the error was held until here


def test_encode_errors_hold_no_view_of_the_slot(monkeypatch, expect_error, tmp_path):
    media = _media()
    monkeypatch.setattr(media, "_load_device_encoder", lambda *args: None)
    media.load(object(), str(tmp_path), "image", {})
    item = media.prepare_image(_noise(300, 300))

    def raises(_item):
        raise RuntimeError("the chip hung")

    monkeypatch.setattr(media, "_encode_item", raises)
    _encode_error_leaves_the_slot_free(media, item, expect_error, RuntimeError, "the chip hung")
    for bad in (np.zeros((item.n_tokens - 1, 5120), np.uint16), np.zeros((item.n_tokens, 5120), np.float32)):
        monkeypatch.setattr(media, "_encode_item", lambda _item, bad=bad: bad)
        _encode_error_leaves_the_slot_free(media, item, expect_error, RuntimeError, "the device encoder gave")
    monkeypatch.undo()
    monkeypatch.setattr(media, "_load_device_encoder", lambda *args: None)
    _encode_error_leaves_the_slot_free(media, item, expect_error, NotImplementedError, "STEP-03/04")


def test_encode_leaves_the_slot_free_when_it_succeeds_and_when_the_slot_is_refused(expect_error):
    media = _media()
    media.load(None, None, "image", {"stub_embeddings": True})
    item = media.prepare_image(_noise(300, 300))
    slot = bytearray(media.stored_nbytes(item))
    view = memoryview(slot)
    media.encode([item], [view])
    assert media_format.Header.read(slot).grid == item.grid
    view.release()
    slot.append(0)
    short = bytearray(media.stored_nbytes(item) - 2)
    view = memoryview(short)
    with expect_error(ValueError, "a slot of") as held:
        media.encode([item], [view])
    view.release()
    short.append(0)
    assert held.value.__traceback__


def test_encode_checks_every_slot_before_writing(expect_error):
    media = _media()
    media.load(None, None, "image", {"stub_embeddings": True})
    a, b = media.prepare_image(_noise(300, 300)), media.prepare_image(_noise(640, 480))
    good, short = _slot(media, a), memoryview(bytearray(media.stored_nbytes(b) - 2))
    with expect_error(ValueError, "a slot of"):
        media.encode([a, b], [good, short])
    assert not any(good)
    with expect_error(ValueError, "readonly=True"):
        media.encode([a], [memoryview(bytes(media.stored_nbytes(a)))])
    with expect_error(ValueError, "2 items for 1 slots"):
        media.encode([a, b], [good])
    media.encode([a, b], [good, _slot(media, b)])


def test_encode_needs_a_load(expect_error):
    media = _media()
    item = media.prepare_image(_noise(100, 100))
    with expect_error(RuntimeError, "encode before load"):
        media.encode([item], [_slot(media, item)])
    media.load(None, None, "image", {"stub_embeddings": True})
    media.close()
    with expect_error(RuntimeError, "encode before load, or after close"):
        media.encode([item], [_slot(media, item)])
    media.close()  # twice is safe


def test_load_checks(expect_error, tmp_path):
    media = _media()
    with expect_error(ValueError, "does not accept video"):
        media.load(None, None, "video", {})
    with expect_error(ValueError, "options must be a dict"):
        media.load(None, None, "image", None)
    with expect_error(ValueError, "stub_embeddings must be a bool"):
        media.load(None, None, "image", {"stub_embeddings": "yes"})
    with expect_error(ValueError, "checkpoint directory"):
        media.load(object(), str(tmp_path / "missing"), "image", {})
    with expect_error(ValueError, "mesh_device is None"):
        media.load(None, str(tmp_path), "image", {})
    media.load(None, None, "image", {"stub_embeddings": True})
    with expect_error(RuntimeError, "load after load"):
        media.load(None, None, "image", {"stub_embeddings": True})


def test_device_encoder_is_not_wired_yet(expect_error, tmp_path):
    media = _media()
    with expect_error(NotImplementedError, "STEP-03/04 Blackhole ViT device encoder not yet wired"):
        media.load(object(), str(tmp_path), "image", {})
    assert NOT_WIRED == "STEP-03/04 Blackhole ViT device encoder not yet wired"
    item = media.prepare_image(_noise(100, 100))
    with expect_error(RuntimeError, "encode before load"):  # a failed load leaves nothing loaded
        media.encode([item], [_slot(media, item)])
    with expect_error(NotImplementedError, "STEP-03/04"):
        media._encode_item(item)
    media.close()


def test_encode_with_a_mocked_device_encoder(monkeypatch, expect_error, tmp_path):
    """The seam STEP-03/04 fills: load builds the encoder, encode writes the rows `_encode_item` gives."""
    media = _media()
    calls = []
    delimiters = np.array([[1], [2], [3]], np.uint16).repeat(5120, axis=1)

    def encode_item(item):
        aligner = np.full((item.n_llm_h * item.n_llm_w, 5120), 9, np.uint16)
        calls.append(item.grid)
        return plan.fold_span(aligner, delimiters, *item.grid)

    monkeypatch.setattr(media, "_load_device_encoder", lambda mesh, path, options: calls.append(("load", path)))
    monkeypatch.setattr(media, "_encode_item", encode_item)
    monkeypatch.setattr(media, "_release_device_encoder", lambda: calls.append("release"))
    media.load(object(), str(tmp_path), "image", {})
    item = media.prepare_image(_noise(640, 480))
    buf = _slot(media, item)
    media.encode([item], [buf])
    rows = media_format.embeddings(buf)
    types = plan.token_types(*item.grid)
    assert (rows[types == plan.IMAGE_START] == 1).all() and (rows[types == plan.IMAGE_NEW_LINE] == 2).all()
    assert (rows[types == plan.IMAGE_END] == 3).all() and (rows[types == plan.IMAGE] == 9).all()
    assert media_format.Header.read(buf).grid == item.grid == (12, 16)
    with expect_error(RuntimeError, "load after load"):
        media.load(object(), str(tmp_path), "image", {})
    media.close()
    media.close()
    assert calls == [("load", str(tmp_path)), (12, 16), "release"]


def test_a_wrongly_shaped_device_result_is_refused(monkeypatch, expect_error, tmp_path):
    media = _media()
    monkeypatch.setattr(media, "_load_device_encoder", lambda *args: None)
    item = media.prepare_image(_noise(300, 300))
    media.load(object(), str(tmp_path), "image", {})
    for bad in (np.zeros((item.n_tokens - 1, 5120), np.uint16), np.zeros((item.n_tokens, 5120), np.float32)):
        monkeypatch.setattr(media, "_encode_item", lambda _item, bad=bad: bad)
        with expect_error(RuntimeError, "the device encoder gave"):
            media.encode([item], [_slot(media, item)])


def test_pixel_values_are_bf16_in_minus_one_to_one():
    media = _media()
    item = media.prepare_image(Image.new("RGB", (546, 546), (255, 0, 127)))
    patches = media.pixel_values(item)
    assert patches.shape == (39 * 39, 3, 14, 14) and patches.dtype == torch.bfloat16
    assert (patches[:, 0] == 1).all() and (patches[:, 1] == -1).all()
    assert torch.allclose(patches[:, 2].float(), torch.tensor(((127 / 255) - 0.5) / 0.5), atol=1e-2)
