# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Image calls on the traced path give the same bits whatever ran before them: other images, other batch sizes, other
grids with the same number of patches, text calls, pixels that are not 8-bit values. Reference: the same call right after
all traces were released (eager)."""

import numpy as np
import pytest
import torch
from PIL import Image

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tt.vision import fast
from models.demos.pplx_embed_v2_context.tt.vision.tilize_pieces import tilize_pieces

DOC = [["Curiosity begins in childhood.", "The rover explores Mars searching for ancient life."]]


@pytest.fixture(scope="module")
def embedder():
    dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
    yield em.TtPplxContextualEmbedder(dev)
    ttnn.close_device(dev)


def photo(seed, size=(1024, 1024)):
    a = np.random.default_rng(seed).integers(0, 256, (12, 12, 4), dtype=np.uint8)
    a[..., 3] = 255
    return Image.fromarray(a, "RGBA").resize(size, Image.BICUBIC)


def feats(m, images):
    return m.inputs.prepare_images(images, chunks=8, min_pixels=16384, max_pixels=1800000)


def same(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


def test_uint8_pixels_equal_bf16_pixels(embedder):
    dev = embedder.device
    p = torch.arange(256, dtype=torch.uint8).repeat(3 * 256).view(1, 1, 256, 768)
    p = torch.cat([p, p.flip(-1)], dim=2)
    x = ((p.float() / 255 - 0.5) / 0.5).to(torch.bfloat16)
    up = lambda t, dt: [
        ttnn.from_torch(q, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev) for q in t.chunk(2, 2)
    ]  # noqa: E731
    a = ttnn.to_torch(tilize_pieces(up(p, ttnn.uint8), 512))
    b = ttnn.to_torch(tilize_pieces(up(x, ttnn.bfloat16), 512))
    assert torch.equal(b, x)
    print(
        "differing values:", int((a != x).sum()), "of", x.numel(), "largest", float((a.float() - x.float()).abs().max())
    )
    assert torch.equal(a, x)


def test_any_order(embedder):
    m = embedder
    wide = [photo(20, (2048, 512)), photo(21, (2048, 512))]  # 4096 patches like 1024 x 1024, another grid
    sq = [photo(i) for i in range(8)]
    cases = {f"b1.{i}": feats(m, [sq[i]]) for i in range(3)}
    cases |= {f"wide.{i}": feats(m, [wide[i]]) for i in range(2)}
    cases["small"] = feats(m, [photo(22, (512, 512))])  # fewer tile rows than cores in a group of attention_ring
    cases |= {"b4.0": feats(m, sq[:4]), "b4.1": feats(m, sq[4:]), "b3": feats(m, sq[2:5])}
    noisy = dict(cases["b1.0"])
    noisy["pixel_values"] = noisy["pixel_values"] * 0.99  # no 8-bit values
    cases["float"] = noisy
    want = {}
    for k, f in cases.items():
        m.model.release_traces()
        want[k] = m.run_features(f, "image")
    assert not same(want["b1.0"], want["b1.1"]) and not same(want["b1.0"], want["float"])
    m.model.release_traces()
    text = m.encode(DOC, convert_to_numpy=False)
    order = (
        "b1.0 b1.1 b1.2 b1.0 wide.0 wide.1 b1.1 b1.2 wide.0 text b1.0 b1.1 b4.0 b4.1 b4.0 b1.2 b1.1 b3 b3 text b4.1 b4.0 "
        "float float b1.0 b1.1 float b1.2 small b1.0 b1.1 small small text text b1.0 b1.2"
    ).split()
    for i, k in enumerate(order):
        got = m.encode(DOC, convert_to_numpy=False) if k == "text" else m.run_features(cases[k], "image")
        assert same(got, text if k == "text" else want[k]), f"call {i} ({k}) differs"
    # calls queued without waiting for the previous one
    for _ in range(2):
        m.run_features(cases["b4.0"], "image")
    ins = [m.model.prepare(cases[k], "image") for k in ("b4.0", "b4.1", "b4.0", "b4.1")]
    outs = [m.model(x) for x in ins]
    for x, o, k in zip(ins, outs, ("b4.0", "b4.1", "b4.0", "b4.1")):
        assert same(m.model.to_torch(o, x), want[k])


def test_wrong_frames_raise(embedder):
    f = feats(embedder, [photo(1)])
    embedder.run_features(f, "image")
    bad = dict(f)
    bad["pixel_values"] = f["pixel_values"].clone()
    bad["pixel_values"][7, 300] += 0.5
    with pytest.raises(ValueError):
        embedder.run_features(bad, "image")
    want = embedder.run_features(f, "image")
    assert same(want, embedder.run_features(f, "image")) and fast.BYTE_PIXELS


def test_large_call_runs_in_groups(embedder):
    """16 images have more rows than the fast text path takes: the call equals two calls with 8 images."""
    ims = [photo(i) for i in range(16)]
    got, projected = embedder.run_features(feats(embedder, ims), "image", return_projected=True)
    halves = [embedder.run_features(feats(embedder, ims[i : i + 8]), "image") for i in (0, 8)]
    assert len(got) == len(projected) == 16 and same(got, halves[0] + halves[1])
    mixed = feats(embedder, ims[:15] + [photo(20, (2048, 512))])
    assert len(em.image_groups(mixed)) == 1
