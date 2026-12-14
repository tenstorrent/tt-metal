# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""CPU: the Kimi-K3 media module (`service/media.py`) and its stored-value format, against the HF processor
copied into `reference/`. The device side, load and encode, is `test_media_encoder.py`."""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from models.experimental.kimi_k3_moonvit_v2.reference.checkpoint import CHECKPOINT_ENV
from models.experimental.kimi_k3_moonvit_v2.reference.kimi_k3_vision_processing import KimiK3VisionProcessor
from models.experimental.kimi_k3_moonvit_v2.service import format as media_format
from models.experimental.kimi_k3_moonvit_v2.service.media import (
    TOKENIZER_FILES,
    K3Image,
    K3Video,
    KimiK3Media,
    _stub_rows,
    tokenizer_source,
)
from models.experimental.kimi_k3_moonvit_v2.tests.common import (
    MEDIA_CONFIG,
    MEDIA_PAD,
    random_array,
    write_synthetic_tokenizer,
)
from models.experimental.kimi_k3_moonvit_v2.tests.test_image_prep import NON_RGB, NON_RGB_IDS, mode_image
from models.experimental.kimi_k3_moonvit_v2.tt import video_prep
from models.experimental.kimi_k3_moonvit_v2.tt.image_prep import pixels_to_patches
from models.experimental.kimi_k3_moonvit_v2.tt.vision_model import check_output_rows

requires_checkpoint = pytest.mark.skipif(
    not os.environ.get(CHECKPOINT_ENV), reason=f"set ${CHECKPOINT_ENV} to a Kimi-K3 checkpoint folder"
)
REFERENCE_DIR = Path(__file__).parents[1] / "reference"
TEXT_HIDDEN = 7168


@pytest.fixture(scope="module")
def media_args(tmp_path_factory):
    directory = tmp_path_factory.mktemp("tokenizer")
    return write_synthetic_tokenizer(directory), str(directory)


@pytest.fixture
def media(media_args) -> KimiK3Media:
    return KimiK3Media(*media_args)


@pytest.fixture(scope="module")
def processor() -> KimiK3VisionProcessor:
    cfg = json.loads((REFERENCE_DIR / "preprocessor_config.json").read_text())["media_proc_cfg"]
    return KimiK3VisionProcessor(media_proc_cfg=cfg)


# (height, width): unresized, odd sizes the padding rounds up, resized by the side limit (7168 px), and the
# largest grid HF makes (510x132 patches, over `in_patch_limit` after the padding).
@pytest.mark.parametrize("hw", [(1024, 1024), (20, 33), (48, 49), (1080, 1920), (300, 8000), (1, 1), (7377, 1889)])
def test_prepare_matches_hf(media, processor, hw):
    array = random_array(*hw)
    item = media.prepare("image", array)

    # The item holds uint8 pixels; encode makes the patches from them.
    assert item.pixels.dtype == np.uint8
    pixel_values, grid_thws = pixels_to_patches(item.pixels, media.config)
    want = processor.preprocess([{"type": "image", "image": Image.fromarray(array)}])
    assert torch.equal(pixel_values, want["pixel_values"])
    assert grid_thws.tolist() == want["grid_thws"].tolist()
    _, h, w = grid_thws[0].tolist()
    assert (item.grid_h, item.grid_w) == (h // 2, w // 2)
    assert item.n_tokens == h * w // 4
    pad = media.placeholder_token_ids["image"]
    assert media.placeholder_token_ids == {"image": pad, "video": pad}
    assert (item.height, item.width) == hw
    assert media.stored_nbytes(item) == 16 + item.n_tokens * TEXT_HIDDEN * 2


@requires_checkpoint
def test_expansion_matches_hf_prompt():
    """The frontend renders the chat with one <|media_pad|> per image, and expansion replaces each: that must give
    the ids HF gets from the same chat with its processor's image prompts, each <|media_pad|> widened to the image's
    embeddings as the model does."""
    media = KimiK3Media(MEDIA_CONFIG)
    tokenizer = hf_tokenizer()
    # (height, width): unresized, padded, resized by the side limit, and sizes whose digits cross 3-digit groups.
    items = [media.prepare("image", random_array(*hw)) for hw in [(1080, 1920), (20, 33), (300, 8000), (1, 1)]]
    content = [{"type": "image_url", "image_url": {"url": f"file://{i}.png"}} for i in range(len(items))]
    messages = [{"role": "user", "content": [*content, {"type": "text", "text": "What is in these images?"}]}]

    hf_prompts = [KimiK3VisionProcessor.make_image_prompt(item.width, item.height) for item in items]
    hf_ids, widths = [], iter(item.n_tokens for item in items)
    for token in tokenizer.apply_chat_template(messages, image_prompts=hf_prompts, tokenize=True):
        hf_ids += [token] * (next(widths) if token == MEDIA_PAD else 1)

    ours, runs = [], iter(media.expansion(item) for item in items)
    pads = ["<|media_pad|>"] * len(items)
    for token in tokenizer.apply_chat_template(messages, image_prompts=pads, tokenize=True):
        ours += [t for t, n in next(runs) for _ in range(n)] if token == MEDIA_PAD else [token]
    assert ours == hf_ids


def hf_tokenizer():
    """The checkpoint's own tokenizer, which runs its `tokenization_kimi.py`."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(os.environ[CHECKPOINT_ENV], trust_remote_code=True, local_files_only=True)


@requires_checkpoint
def test_tokenizer_matches_the_checkpoints_own():
    """KimiTokenizer, built from the data files, gives the ids of the checkpoint's own tokenizer: image prompts of
    many sizes, text around special tokens, and every special token's id."""
    ours, hf = KimiK3Media(MEDIA_CONFIG).tokenizer, hf_tokenizer()
    rng = np.random.default_rng(0)
    sizes = [(1, 1), (999, 1000), (1889, 7377), (65536, 100000), *rng.integers(1, 20000, (500, 2)).tolist()]
    texts = [KimiK3VisionProcessor.make_image_prompt(width, height) for width, height in sizes]
    texts += ["", "hello <|media_pad|> world\n", "图像 1x2", "<|im_end|>[EOS]<|reserved_token_163700|>"]
    for text in texts:
        assert ours.encode(text) == hf.encode(text), text
        assert ours.decode(ours.encode(text)) == text, text
    for token, token_id in ours.special_tokens.items():
        assert hf.convert_tokens_to_ids(token) == token_id, token


def test_tokenizer_source(monkeypatch, tmp_path, expect_error):
    """The folder given, else the one $KIMI_K3_HF_MODEL names; an error, not a download, when a file is missing."""
    for name in TOKENIZER_FILES:
        (tmp_path / name).touch()
    other = tmp_path / "other"
    other.mkdir()
    (other / "tiktoken.model").touch()
    monkeypatch.setenv(CHECKPOINT_ENV, str(other))
    assert tokenizer_source(str(tmp_path)) == str(tmp_path)
    with expect_error(FileNotFoundError, f"{other} has no tokenizer_config.json"):
        tokenizer_source()
    monkeypatch.setenv(CHECKPOINT_ENV, str(tmp_path))
    assert tokenizer_source() == str(tmp_path)
    monkeypatch.delenv(CHECKPOINT_ENV)
    with expect_error(ValueError, "no checkpoint folder for Kimi's tokenizer: pass weights_path or set"):
        tokenizer_source()


def test_constructor_takes_the_checkpoint_folder(monkeypatch, media_args):
    """`weights_path` alone is enough: the tokenizer loads with $KIMI_K3_HF_MODEL unset."""
    config, folder = media_args
    monkeypatch.delenv(CHECKPOINT_ENV, raising=False)
    media = KimiK3Media(config, weights_path=folder)
    pad = config["media_placeholder_token_id"]
    assert media.placeholder_token_ids == {"image": pad, "video": pad}
    assert media.tokenizer.special_tokens["<|media_pad|>"] == media.placeholder_token_ids["image"]


def test_constructor_loads_the_tokenizer(monkeypatch, media_args, expect_error):
    """The constructor loads the tokenizer, once per process, and checks it against config.json's placeholder."""
    config, folder = media_args
    monkeypatch.setenv(CHECKPOINT_ENV, folder)
    media = KimiK3Media(config)
    assert media.tokenizer is KimiK3Media(config).tokenizer
    pad = config["media_placeholder_token_id"]
    with expect_error(ValueError, f"to {pad}, config.json's media_placeholder_token_id is {pad + 1}"):
        KimiK3Media({**config, "media_placeholder_token_id": pad + 1})


@pytest.mark.parametrize(
    "kind,array,message",
    [
        ("audio", random_array(28, 28), "does not accept audio"),
        ("image", np.zeros((28, 28, 4), np.uint8), "RGB"),
        ("image", np.zeros((28, 28, 3), np.float32), "uint8"),
        ("image", np.zeros((28, 28), np.uint8), "uint8"),
        ("image", random_array(0, 28), "non-empty"),
    ],
)
def test_prepare_rejects(media, expect_error, kind, array, message):
    with expect_error(ValueError, message):
        media.prepare(kind, array)


@pytest.mark.parametrize(
    "kind,array,fps,message",
    [
        ("video", np.zeros((2, 28, 28, 3), np.uint8), None, "needs its frame rate"),
        ("video", random_array(28, 28), 8.0, r"\[N, height, width, 3\]"),
        ("video", np.zeros((2, 28, 28, 3), np.uint8), 0.0, "positive frame rate"),
        ("image", random_array(28, 28), 8.0, "fps is for a video"),
    ],
)
def test_prepare_rejects_by_kind(media, expect_error, kind, array, fps, message):
    """The kind decides the input: a video needs its frames as [N, H, W, 3] and their frame rate, an image no fps."""
    with expect_error(ValueError, message):
        media.prepare(kind, array, fps=fps)


def test_prepare_video(media):
    """A video item: its frames sampled, resized at the per-frame limit and chunked (video_prep.video_chunks), a grid
    per chunk, and one slot for every chunk's tokens."""
    frames = np.stack([random_array(200, 300, seed=s) for s in range(10)])
    item = media.prepare("video", frames, fps=10.0)
    chunks, timestamps, plan = video_prep.video_chunks(frames, 10.0, media.config)
    assert isinstance(item, K3Video)
    assert len(item.chunks) == len(chunks) == 2
    assert all(np.array_equal(a, b) for a, b in zip(item.chunks, chunks))
    assert item.timestamps == tuple(timestamps) == ("00:00:00.000", "00:00:00.500")
    assert (item.grid_h, item.grid_w) == (plan.frame.grid_h // 2, plan.frame.grid_w // 2)
    assert (item.height, item.width) == (200, 300)
    assert item.chunk_tokens == plan.chunk_tokens and item.n_tokens == 2 * plan.chunk_tokens
    assert media.stored_nbytes(item) == 16 + item.n_tokens * TEXT_HIDDEN * 2


def test_prepare_video_from_its_plan_and_sampled_frames(media, expect_error):
    """A caller that decodes a video asks for its plan, keeps the frames the plan samples and prepares those: the item
    and its expansion are those of every frame, and the expansion also comes from the plan alone."""
    frames = np.stack([random_array(200, 300, seed=s) for s in range(30)])
    whole = media.prepare("video", frames, fps=30.0)
    plan = media.video_plan(30, 30.0, 300, 200)
    assert plan == video_prep.plan_video(30, 30.0, 300, 200, media.config) and len(plan.indices) == 8
    item = media.prepare("video", frames[list(plan.indices)], fps=30.0, plan=plan)
    assert len(item.chunks) == len(whole.chunks) == 2
    assert all(np.array_equal(a, b) for a, b in zip(item.chunks, whole.chunks))
    assert (item.timestamps, item.grid_h, item.grid_w, item.width, item.height) == (
        whole.timestamps,
        whole.grid_h,
        whole.grid_w,
        whole.width,
        whole.height,
    )
    assert media.expansion(item) == media.expansion(whole) == media.video_plan_expansion(plan, 30.0, 300, 200)
    with expect_error(ValueError, "the plan samples 8 frames, got 30"):
        media.prepare("video", frames, fps=30.0, plan=plan)
    with expect_error(ValueError, "plan is for a video"):
        media.prepare("image", frames[0], plan=plan)


def test_same_picture_as_image_and_as_video_frame(media):
    """The kind decides the resize: a 4K picture as an image keeps 4x the patches it has as a video frame."""
    picture = np.zeros((2160, 3840, 3), np.uint8)
    image = media.prepare("image", picture)
    video = media.prepare("video", picture[None], fps=30.0)
    assert isinstance(image, K3Image) and isinstance(video, K3Video)
    assert (image.grid_h, image.grid_w) == (78, 138)
    assert (video.grid_h, video.grid_w) == (49, 86)


def test_video_expansion(media):
    """<|media_begin|>video WxH<|media_content|>, each chunk's start time and its pads, then <|media_end|>: the pads
    are the item's embeddings, chunk after chunk, and the rest is that text, tokenized."""
    frames = np.stack([random_array(200, 300, seed=s) for s in range(10)])
    item = media.prepare("video", frames, fps=10.0)
    runs = media.expansion(item)
    pad = media.placeholder_token_ids["image"]
    assert [n for token, n in runs if token == pad] == [item.chunk_tokens] * len(item.chunks)
    assert all(n == 1 for token, n in runs if token != pad)
    text = media.tokenizer.decode([token for token, _ in runs])
    want = "<|media_begin|>video 300x200<|media_content|>"
    want += "".join(f"{ts}<|media_pad|>" for ts in item.timestamps) + "<|media_end|>"
    assert text == want
    # The pieces are tokenized on their own; here that is the same as the whole prompt tokenized at once.
    assert [token for token, _ in runs] == media.tokenizer.encode(want)


@pytest.mark.parametrize("size", [(100, 57), (8000, 300)], ids=["100x57", "8000x300_resized"])
@pytest.mark.parametrize("mode, transparency", (("RGB", False), *NON_RGB), ids=["RGB", *NON_RGB_IDS])
def test_prepare_image_matches_hf(media, processor, mode, transparency, size):
    """prepare_image takes the decoded image in its own mode and matches HF for every mode, resized or not; the
    item outlives the image."""
    image = mode_image(mode, *size, transparency=transparency)
    hf = processor.preprocess([{"type": "image", "image": image.copy()}])
    item = media.prepare_image(image)
    if mode == "RGB":
        assert np.array_equal(item.pixels, media.prepare("image", np.asarray(image)).pixels)
    image.close()
    assert (item.width, item.height) == size and item.pixels.shape[2] == 3
    pixel_values, grid_thws = pixels_to_patches(item.pixels, media.config)
    assert torch.equal(grid_thws, hf["grid_thws"]) and torch.equal(pixel_values, hf["pixel_values"])


def test_prepare_image_concurrently(media):
    """The service shares one media module across requests and closes each image as soon as prepare returns."""

    def prepare(seed):
        with mode_image("RGBA", 96, 65, seed=seed) as image:
            return media.prepare_image(image)

    seeds = range(8)
    expected = [prepare(seed).pixels.copy() for seed in seeds]
    with ThreadPoolExecutor(max_workers=4) as pool:
        items = list(pool.map(prepare, seeds))
    for item, pixels in zip(items, expected):
        assert np.array_equal(item.pixels, pixels)


def test_prepare_takes_read_only_and_flipped_images(media):
    """prepare takes a read-only image, and a flipped or channel-swapped view like its copy."""
    image = random_array(100, 60)
    read_only = image.copy()
    read_only.flags.writeable = False
    assert np.array_equal(media.prepare("image", read_only).pixels, media.prepare("image", image).pixels)
    for view in (image[::-1], image[:, ::-1], image[..., ::-1]):
        assert np.array_equal(media.prepare("image", view).pixels, media.prepare("image", view.copy()).pixels)


def test_video_pickles_out_of_band(media):
    """A video item's chunks go out of band too."""
    item = media.prepare("video", np.stack([random_array(224, 280, seed=s) for s in range(6)]), fps=8.0)
    buffers = []
    stream = pickle.dumps(item, protocol=5, buffer_callback=buffers.append)
    assert len(stream) < 4096
    back = pickle.loads(stream, buffers=buffers)
    assert back.timestamps == item.timestamps and back.n_tokens == item.n_tokens
    assert all(np.array_equal(a, b) for a, b in zip(back.chunks, item.chunks))


def test_image_pickles_out_of_band(media):
    """The service sends items between processes: the pixels go out of band, so the stream stays small."""
    item = media.prepare("image", random_array(672, 896))
    buffers = []
    stream = pickle.dumps(item, protocol=5, buffer_callback=buffers.append)
    assert len(stream) < 4096
    back = pickle.loads(stream, buffers=buffers)
    assert (back.grid_h, back.grid_w) == (item.grid_h, item.grid_w)
    assert np.array_equal(back.pixels, item.pixels)


def test_prepare_does_not_import_ttnn(media_args):
    """The constructor, prepare and stored_nbytes run where the service prepares images, which may have no ttnn
    (expansion too; the constructor imports only tiktoken). A fresh interpreter, since this one
    has ttnn imported already."""
    code = (
        "import sys, numpy as np\n"
        "from models.experimental.kimi_k3_moonvit_v2.service.media import KimiK3Media\n"
        f"media = KimiK3Media(*{media_args!r})\n"
        "item = media.prepare('image', np.zeros((30, 40, 3), np.uint8))\n"
        "assert media.stored_row_layout(item) == (16, 2 * media.hidden)\n"
        "media.stored_nbytes(item)\n"
        "assert 'ttnn' not in sys.modules, 'ttnn imported'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parents[4])


def test_device_params(media):
    import ttnn
    from models.experimental.kimi_k3_moonvit_v2.tt.ccl import RING_MAX_PACKET_PAYLOAD_BYTES

    params = media.device_params
    assert params["fabric_config"] == ttnn.FabricConfig.FABRIC_2D_TORUS_X
    assert params["fabric_router_config"].max_packet_payload_size_bytes == RING_MAX_PACKET_PAYLOAD_BYTES
    assert params["trace_region_size"] > 0


def test_encode_before_load(media, expect_error):
    item = media.prepare("image", random_array(28, 28))
    with expect_error(RuntimeError, "encode before load"):
        media.encode([item], [memoryview(bytearray(media.stored_nbytes(item)))])
    media.close()  # without a load: a no-op


def test_format_rejects_bad_values(expect_error):
    assert media_format.stored_nbytes(6, 64) == 16 + 6 * 64 * 2
    buf = memoryview(bytearray(media_format.stored_nbytes(6, 64)))
    media_format.Header("image").write(buf)
    assert media_format.Header.read(buf) == media_format.Header("image")
    rows = media_format.embeddings(buf, 64)
    assert rows.shape == (6, 64)
    rows[:] = 0xFFFF
    assert bytes(buf[:16]) == bytes(16)  # the rows start after the header
    with expect_error(ValueError, "whole bf16 rows"):
        media_format.embeddings(buf[:-2], 64)
    with expect_error(ValueError, "whole bf16 rows"):
        media_format.embeddings(buf[:16], 64)
    with expect_error(ValueError, "shorter than its 16 B header"):
        media_format.Header.read(buf[:15])
    buf[0] = len(media_format.KINDS)
    with expect_error(ValueError, "unknown media kind"):
        media_format.Header.read(buf)


@pytest.mark.parametrize("dtype", ["uint16", "int16", "bfloat16"])
def test_output_rows_take_bf16_holders(dtype):
    """read_output copies into an array of any dtype that holds bf16 bits, as format.embeddings returns uint16."""
    if dtype == "bfloat16":
        dtype = pytest.importorskip("ml_dtypes").bfloat16
    check_output_rows(np.zeros((3, 8), dtype))


def _read_only(array: np.ndarray) -> np.ndarray:
    array.flags.writeable = False
    return array


@pytest.mark.parametrize(
    "rows,error,message",
    [
        (torch.zeros(3, 8, dtype=torch.int16), TypeError, "numpy array of uint16, int16, bfloat16"),
        (np.zeros((3, 8), np.float32), TypeError, "got float32"),
        (np.zeros((3, 8, 1), np.uint16), ValueError, "shape \\(3, 8, 1\\)"),
        (np.zeros((0, 8), np.uint16), ValueError, "logical_n > 0"),
        (np.zeros((3, 16), np.uint16)[:, ::2], ValueError, "C-contiguous False"),
        (_read_only(np.zeros((3, 8), np.uint16)), ValueError, "writable False"),
    ],
    ids=["torch", "float32", "3d", "empty", "strided", "read_only"],
)
def test_output_rows_rejects(expect_error, rows, error, message):
    """read_output raises for these before it reads the chips."""
    with expect_error(error, message):
        check_output_rows(rows)


@pytest.fixture
def stub_media(media) -> KimiK3Media:
    media.load(None, "", "image", {"stub_embeddings": True})
    return media


def slot(media: KimiK3Media, item, extra: int = 0) -> memoryview:
    return memoryview(bytearray(media.stored_nbytes(item) + extra))


def test_stub_encode_is_deterministic(media_args):
    """With stub_embeddings, load and encode use no chip: the stored value is a header and seeded rows."""
    values = []
    for _ in range(2):
        media = KimiK3Media(*media_args)
        media.load(None, "", "image", {"stub_embeddings": True})
        items = [media.prepare("image", random_array(56, 84, seed=s)) for s in (0, 1)]
        bufs = [slot(media, item) for item in items]
        media.encode(items, bufs)
        media.close()
        values.append([bytes(buf) for buf in bufs])
    assert values[0] == values[1]
    first, second = values[0]
    assert first != second  # seeded by the image
    assert media_format.Header.read(memoryview(first)).kind == "image"
    rows = torch.from_numpy(media_format.embeddings(memoryview(first), TEXT_HIDDEN).copy()).view(torch.bfloat16)
    assert rows.shape == (items[0].n_tokens, TEXT_HIDDEN)
    assert torch.isfinite(rows).all() and rows.abs().max() > 0


def test_encode_checks_every_slot_first(stub_media, expect_error):
    """A slot of the wrong size, read-only or not C-contiguous raises before any slot is written."""
    media = stub_media
    items = [media.prepare("image", random_array(56, 84, seed=s)) for s in (0, 1)]
    good, size = slot(media, items[0]), media.stored_nbytes(items[1])
    bad_slots = (
        ("a slot of", slot(media, items[1], extra=2)),
        ("read-only", memoryview(bytes(size))),
        ("not C-contiguous", memoryview(bytearray(2 * size))[::2]),  # the right size, every other byte
    )
    for message, bad in bad_slots:
        with expect_error(ValueError, message):
            media.encode(items, [good, bad])
        assert bytes(good) == bytes(len(good)), "encode wrote into a slot before it checked them all"
    bufs = [good, slot(media, items[1])]
    with expect_error(ValueError, "2 items for 1 slots"):
        media.encode(items, bufs[:1])
    media.close()


def test_encode_takes_slots_of_any_format(stub_media):
    """A slot is cast to bytes: a uint16 memoryview gets the same value as a byte one."""
    media = stub_media
    item = media.prepare("image", random_array(56, 84))
    as_bytes, as_uint16 = slot(media, item), slot(media, item).cast("H")
    media.encode([item, item], [as_bytes, as_uint16])
    assert bytes(as_bytes) == as_uint16.tobytes()
    media.close()


def test_load_twice(stub_media, expect_error):
    media = stub_media
    with expect_error(RuntimeError, "load after load: close first"):
        media.load(None, "", "image", {"stub_embeddings": True})
    media.close()
    media.load(None, "", "image", {"stub_embeddings": True})  # after close, a load is fine
    media.close()
    item = media.prepare("image", random_array(28, 28))
    with expect_error(RuntimeError, "after close"):
        media.encode([item], [slot(media, item)])


@pytest.mark.parametrize(
    "weights_path,mesh,options,message",
    [
        ("", object(), {}, "weights_path must be a Kimi-K3 checkpoint folder"),
        ("/nonexistent/k3", object(), {}, "weights_path must be a Kimi-K3 checkpoint folder"),
        (".", None, {}, "mesh_device is None"),
        (".", object(), {"cache_dir": 3}, "cache_dir must be a folder path"),
        (".", object(), {"stub_embeddings": "yes"}, "stub_embeddings must be a bool"),
    ],
)
def test_load_rejects_before_ttnn(media, expect_error, weights_path, mesh, options, message):
    """Bad inputs raise before load touches ttnn or the chips."""
    with expect_error(ValueError, message):
        media.load(mesh, weights_path, "image", options)
    with expect_error(ValueError, "does not accept audio"):
        media.load(mesh, weights_path, "audio", options)


@pytest.mark.parametrize(
    "directions,message",
    [
        ({(0, 1): 0, (1, 2): 3, (2, 3): 1, (3, 0): 2, (1, 0): 1, (2, 1): 2, (3, 2): 0, (0, 3): 3}, None),
        ({(0, 1): 0, (1, 2): 0, (2, 3): 0, (3, 0): 0, (1, 0): 1, (2, 1): 1, (3, 2): 1, (0, 3): 1}, None),
        ({(0, 1): 3, (1, 2): 3, (2, 3): 3, (3, 0): 2, (1, 0): 2, (2, 1): 2, (3, 2): 2, (0, 3): 3}, "chip 0 reaches"),
        ({(0, 1): 0, (1, 2): 0, (2, 3): 0, (3, 0): None, (1, 0): 1, (2, 1): 1, (3, 2): 1, (0, 3): None}, "chip 0"),
    ],
    ids=["galaxy_square", "torus", "galaxy_line", "no_route"],
)
def test_check_ring(monkeypatch, expect_error, directions, message):
    """A ring passes and a line raises: on a line an end chip leaves for both neighbours in one direction. The
    square and line tables are what a Galaxy reports for device ids 0,4,8,12 and 0,1,2,3."""
    import ttnn

    from models.experimental.kimi_k3_moonvit_v2.tt.ccl import check_ring

    class Mesh:
        shape = (1, 4)

        def get_fabric_node_id(self, coord):
            return coord[1]

    monkeypatch.setattr(ttnn, "get_eth_forwarding_direction", lambda mesh, src, dst: directions[(src, dst)])
    if message is None:
        check_ring(Mesh(), 1)
    else:
        with expect_error(ValueError, message):
            check_ring(Mesh(), 1)


def test_check_ring_takes_one_row(expect_error):
    """A mesh of more than one row is refused before any route is read: only one row would be checked."""
    from models.experimental.kimi_k3_moonvit_v2.tt.ccl import check_ring

    class Mesh:
        shape = (2, 4)

    with expect_error(ValueError, r"one row of chips along mesh axis 1, got a \(2, 4\) mesh"):
        check_ring(Mesh(), 1)


def test_stub_does_not_import_ttnn(media_args):
    """A stub load and encode, as the service runs them without a ring, import no ttnn."""
    code = (
        "import sys, numpy as np\n"
        "from models.experimental.kimi_k3_moonvit_v2.service.media import KimiK3Media\n"
        f"media = KimiK3Media(*{media_args!r})\n"
        "media.load(None, '', 'image', {'stub_embeddings': True})\n"
        "item = media.prepare('image', np.zeros((30, 40, 3), np.uint8))\n"
        "video = media.prepare('video', np.zeros((5, 168, 224, 3), np.uint8), fps=8.0)\n"
        "media.encode([item, video], [memoryview(bytearray(media.stored_nbytes(i))) for i in (item, video)])\n"
        "media.close()\n"
        "assert 'ttnn' not in sys.modules, 'ttnn imported'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parents[4])


def test_encode_writes_every_item_of_a_call(stub_media):
    """An encode call of two images writes each slot in full, header and rows, as a call of that image alone does."""
    media = stub_media
    items = [media.prepare("image", random_array(56, 84)), media.prepare("image", random_array(84, 140, seed=1))]
    together = [memoryview(bytearray(b"\xff" * media.stored_nbytes(item))) for item in items]
    media.encode(items, together)
    for item, value in zip(items, together):
        alone = memoryview(bytearray(b"\xff" * media.stored_nbytes(item)))
        media.encode([item], [alone])
        assert bytes(value) == bytes(alone)
        assert bytes(value[:16]) == bytes(16)  # the header: kind 0 ("image"), then zero padding
        assert np.array_equal(media_format.embeddings(value, TEXT_HIDDEN), _stub_rows(item, TEXT_HIDDEN))
    media.close()


def test_stub_encode_writes_a_value_prefill_reads(stub_media):
    """The prefill reads a stored value from the store, read-only, with format.Header.read and format.embeddings, and
    expects one row per <|media_pad|> of the image's expansion (the media ref's num_tokens)."""
    media = stub_media
    item = media.prepare("image", random_array(100, 60))
    buf = memoryview(bytearray(media.stored_nbytes(item)))
    media.encode([item], [buf])
    media.close()

    fetched = memoryview(bytes(buf))  # as the store hands it back
    assert media_format.Header.read(fetched).kind == "image"
    rows = media_format.embeddings(fetched, TEXT_HIDDEN)
    (pads,) = [n for token, n in media.expansion(item) if token == media.placeholder_token_ids["image"]]
    assert rows.shape == (pads, TEXT_HIDDEN) == (item.n_tokens, TEXT_HIDDEN)
    assert np.array_equal(rows, _stub_rows(item, TEXT_HIDDEN))


@pytest.mark.parametrize("num_frames", [1, 5, 9])
def test_stub_encode_writes_a_video_value_prefill_reads(media, num_frames):
    """Split encode's slot using only the descriptor and pad counts, as the service does for independent refs."""
    item = media.prepare("video", np.stack([random_array(168, 224, seed=s) for s in range(num_frames)]), fps=8.0)
    header, row = media.stored_row_layout(item)  # available to expansion before the encoder is loaded
    counts = [n for token, n in media.expansion(item) if token == media.placeholder_token_ids["video"]]
    assert counts == [48] * ((num_frames + 3) // 4)
    assert (header, row) == (16, 2 * TEXT_HIDDEN)
    media.load(None, "", "video", {"stub_embeddings": True})
    buf = memoryview(bytearray(media.stored_nbytes(item)))
    media.encode([item], [buf])
    media.close()

    expected = _stub_rows(item, TEXT_HIDDEN)
    first = 0
    for count in counts:
        block = memoryview(bytes(buf[:header]) + bytes(buf[header + first * row : header + (first + count) * row]))
        assert media_format.Header.read(block).kind == "video" and bytes(block[:16]) == bytes([1]) + bytes(15)
        np.testing.assert_array_equal(media_format.embeddings(block, TEXT_HIDDEN), expected[first : first + count])
        first += count
    assert header + first * row == len(buf)
