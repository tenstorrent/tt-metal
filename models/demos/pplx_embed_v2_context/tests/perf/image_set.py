# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Test images for image_variants.py: 1024x1024 RGBA PNGs (varying alpha) from photos, crops and rendered text, by seed."""
import io, random
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from models.demos.pplx_embed_v2_context.reference import hf_vision_reference as V


def make(kind_seed):
    kind, seed = kind_seed.split(":")
    r = random.Random(f"{kind}{seed}")
    n = r.randrange(1 << 30)
    if kind in ("dog_512", "cat_640x480", "max_pixels", "ocr_248x76"):  # random crop of a real image, maybe mirrored
        im = V.load_test_image(kind)
        w, h = im.size
        f = r.uniform(0.55, 1.0)
        cw, ch = int(w * f), int(h * f)
        x, y = r.randint(0, w - cw), r.randint(0, h - ch)
        im = im.crop((x, y, x + cw, y + ch))
        if r.random() < 0.5:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
    elif kind == "page":  # rendered text, words shuffled, random size and colours
        words = V._page_text().split()
        r.shuffle(words)
        s = r.randint(16, 40)
        bg = r.choice(["white", "#f4ecd8", "#202428"])
        im = Image.new("RGB", (1024, 1024), bg)
        d = ImageDraw.Draw(im)
        font = ImageFont.load_default(size=s)
        y = 30
        while y < 980:
            line = ""
            while words and d.textlength(line + words[-1], font=font) < 940:
                line += words.pop() + " "
            if not line:
                break
            d.text((40, y), line, fill="white" if bg == "#202428" else "black", font=font)
            y += int(s * 1.35)
    elif kind == "chart":  # flat colours, bars and lines
        im = Image.new("RGB", (1024, 1024), "white")
        d = ImageDraw.Draw(im)
        for i in range(12):
            h = r.randint(60, 860)
            d.rectangle((60 + i * 76, 960 - h, 116 + i * 76, 960), fill=tuple(r.randrange(256) for _ in range(3)))
        d.line([(60 + i * 76, r.randint(80, 900)) for i in range(12)], fill="black", width=5)
    else:
        raise ValueError(kind)
    rgb = np.asarray(im.convert("RGB").resize((1024, 1024), Image.BICUBIC))
    a = np.random.default_rng(n).integers(0, 256, (8, 8), dtype=np.uint8)
    a = np.asarray(Image.fromarray(a).resize((1024, 1024), Image.BILINEAR))
    b = io.BytesIO()
    Image.fromarray(np.dstack([rgb, a]), "RGBA").save(b, "PNG")
    b.seek(0)
    im = Image.open(b)
    im.load()
    assert im.mode == "RGBA" and im.size == (1024, 1024)
    return im


KINDS = ["dog_512", "cat_640x480", "max_pixels", "ocr_248x76", "page", "page", "chart", "dog_512"]


def image_set(name):
    base = {"dev": 100, "extra": 500}[name]
    return {f"{k}:{base + i}": make(f"{k}:{base + i}") for i, k in enumerate(KINDS)}
