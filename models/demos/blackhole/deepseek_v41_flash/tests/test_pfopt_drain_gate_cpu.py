# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSV41_PFOPT_DRAIN_GATE (CPU only): ``p_vision.tower_update`` waits for P's in-flight chunks only when the step can run the tower.

The tower (``VisionBook.update_many`` -> ``image_rows_many``) runs only for rows that carry pixel values, so a step without pixels issues no
tower collective and P's chunks may stay in flight. Checked against the real VisionBook: a text-only step with the gate on calls neither the
sync nor the tower, a step with pixels still syncs before the tower, and the flag off keeps the sync on every step.
"""

import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import p_vision as PV
from models.demos.blackhole.deepseek_v41_flash.tt.vision_state import VisionBook

IMG = 129264


class _A:
    ratio, patch = 2, 2


class _Vision:
    a = _A()

    def __init__(self, log):
        self.log = log
        self.wave_keys = None

    def image_rows_many(self, jobs):
        self.log.append(("tower", len(jobs)))
        return [torch.zeros(h // 2 * (w // 2 + 1) + 2, 8) for _, h, w, _ in jobs]


def _image_request(user=2):
    h = w = 4  # (ViT grid 4 x 4 -> LLM grid 2 x 2: span 2 * 3 + 2 = 8 tokens)
    span = (h // 2) * (w // 2 + 1) + 2
    toks = torch.cat([torch.full((10,), 7), torch.full((span,), IMG), torch.full((6,), 7)])
    pv = torch.randn(h * w, 3, 2, 2)
    grids = torch.tensor([[1, h, w]])
    return (user, toks, toks.numel(), pv, grids, 0), {user: [(10, span, "img")]}


def _text_request(user=1, n=64):
    return (user, torch.full((n,), 7), n, None, None, 0)


@pytest.mark.parametrize("gate", ["0", "1"])
def test_text_step_with_p_in_flight(monkeypatch, gate):
    monkeypatch.setenv("DSV41_PFOPT_DRAIN_GATE", gate)
    log = []
    vb = VisionBook(_Vision(log), IMG, cache_images=0)
    out = PV.tower_update(vb, [_text_request()], p_inflight=True, sync=lambda: log.append(("sync",)))
    assert out == {1: None}
    assert log == ([] if gate == "1" else [("sync",)])


@pytest.mark.parametrize("gate", ["0", "1"])
def test_image_step_syncs_before_the_tower(monkeypatch, gate):
    monkeypatch.setenv("DSV41_PFOPT_DRAIN_GATE", gate)
    log = []
    vb = VisionBook(_Vision(log), IMG, cache_images=0)
    req, spans = _image_request()
    out = PV.tower_update(
        vb, [_text_request(), req], mm_spans=spans, p_inflight=True, sync=lambda: log.append(("sync",))
    )
    assert out[2] is not None and out[1] is None
    assert log == [("sync",), ("tower", 1)]


def test_nothing_in_flight_never_syncs(monkeypatch):
    monkeypatch.setenv("DSV41_PFOPT_DRAIN_GATE", "1")
    log = []
    vb = VisionBook(_Vision(log), IMG, cache_images=0)
    req, spans = _image_request()
    PV.tower_update(vb, [req], mm_spans=spans, p_inflight=False, sync=lambda: log.append(("sync",)))
    assert log == [("tower", 1)]


def test_gate_matches_when_the_book_can_run_the_tower(monkeypatch):
    """the gate's condition (a row with pixels) is exactly the condition under which update_many can queue a tower job"""
    monkeypatch.setenv("DSV41_PFOPT_DRAIN_GATE", "1")
    log = []
    vb = VisionBook(_Vision(log), IMG, cache_images=0)
    req, spans = _image_request(user=3)
    vb.update_many([req], mm_spans=spans)
    assert log == [("tower", 1)]
    log.clear()
    # (a later text piece of the same image request: no pixels -> no tower, the user's VisionSeq kept)
    u, toks, n, _, _, _ = req
    out = PV.tower_update(vb, [(u, toks, n, None, None, 10)], p_inflight=True, sync=lambda: log.append(("sync",)))
    assert log == [] and out[3] is not None
