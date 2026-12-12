# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks for the model-free H3 picture measures (tests/models/ltx/tools/h3_clip_measures.py): tiny synthetic frames."""

import numpy as np
from scipy.ndimage import gaussian_filter

from models.tt_dit.tests.models.ltx.tools import h3_clip_measures as m

H, W = 96, 128


def texture(seed=0, h=H, w=W):
    return np.random.default_rng(seed).uniform(40, 200, (h, w)).astype(np.float32)


def test_held_frames_and_cadence():
    base = [texture(i) for i in range(20)]
    held = np.stack([base[i // 2] for i in range(40)])  # every picture shown twice
    even = np.stack([base[i % 20] for i in range(40)])
    r_held, r_even = m.cadence(held), m.cadence(even)
    assert r_held["period"] % 2 == 0 and r_held["held"] > 0.4 and r_held["pulse"] > 3
    assert r_even["held"] == 0 and r_even["pulse"] < 1.5


def test_tail_step():
    y = np.stack([texture(i) for i in range(30)] + [texture(29)] * 6)  # last six frames frozen
    r = m.tail_step(y)
    assert r["frames"] == 36 and max(r["last_six"][:5]) < 1e-6


def test_first_frames_luma_and_detail():
    pic = texture(1)
    y = np.stack([pic] * 8 + [pic + 10] * 20)  # +10 grey levels from frame 8 on
    r = m.first_frames(y, pic, margin=2)
    assert abs(r["luma_delta"][8] - 10) < 1e-3 and r["luma_delta"][4] == 0
    assert abs(r["soft"][0] - 1) < 1e-6 and r["soft_of"] == "pic"
    assert m.first_frames(y, None, margin=2)["soft_of"] == "f24"


def test_picture_offsets_luma_and_detail():
    pic = texture(2)
    y = np.stack([pic + 5] * 30)
    r = m.picture_offsets(y, pic, margin=2)
    assert r["still"] == 1 and abs(r["luma"][0] - 5) < 1e-4 and abs(r["detail"][3] - 1) < 1e-4
    box = m.picture_offsets(y, pic, margin=2, box=(200, 200, 600, 400))  # a window in 1344x768 units
    assert abs(box["luma"][0] - 5) < 1e-4
    flat = m.picture_offsets(np.stack([gaussian_filter(pic, 2) + 5] * 30), pic, margin=2)
    assert flat["detail"][0] < 0.2


def test_still_pixel_flicker():
    pic = texture(3)
    y = np.stack([pic + (2 if i % 2 else 0) for i in range(60)])
    assert abs(m.still_flicker(y, margin=2) - 2) < 1e-4
    quiet = m.window_flicker(y, {"all": (0, 0, 1344, 768)})["all"]
    only = y.copy()
    only[:, :, W // 2 :] = pic[:, W // 2 :]  # flicker only in the left half
    wins = m.window_flicker(only, {"left": (0, 0, 600, 768), "right": (700, 0, 600, 768)})
    assert quiet < 0.1  # a flicker of the whole frame is removed with the frame mean
    assert wins["right"] < 1e-6 and wins["left"] > wins["right"]


def test_bands_by_scale():
    pic = texture(4)
    same = m.bands(np.stack([pic]), pic, margin=2)
    soft = m.bands(np.stack([gaussian_filter(pic, 1.5)]), pic, margin=2)
    assert all(abs(v[0] - 1) < 1e-4 for v in same.values())
    assert soft["finest"][0] < 0.5 * soft["coarse"][0] or soft["finest"][0] < 0.3


def test_edge_steepness_crisp_over_soft():
    f = np.zeros((96, 128), np.float32)
    f[:, 64:] = 200
    crisp, soft = m.steepness(f), m.steepness(gaussian_filter(f, 3))
    assert crisp > 40 > 25 > soft
    r = m.edge_steepness(np.stack([f, gaussian_filter(f, 3)]), f, margin=2, box=(40, 20, 50, 50))
    assert r["whole"][0] > r["whole"][1] and r["box"][0] > r["box"][1]


def test_thin_lines_share_of_picture():
    pic = texture(5)
    wins = {"win": (336, 192, 672, 384)}
    same = m.thin_lines(np.stack([pic] * 26), pic, wins, frames=(0, 8, 24))
    noisy = m.thin_lines(np.stack([texture(10 + i) for i in range(26)]), pic, wins, frames=(0, 8, 24))
    assert abs(same["win"]["f0"] - 1) < 1e-4 and abs(same["lap"]["f24"] - 1) < 1e-4
    assert noisy["win"]["f8"] < 0.3 < same["win"]["f8"]
