# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the rendered-text fidelity metric (`perf.text_fidelity`, `quality.text.*`).

Matching and scoring run on given OCR reads; the metric plumbing runs with OCR replaced by a stand-in
that reads a frame's text from a lookup. One test runs the real OCR on drawn text when
rapidocr_onnxruntime is installed."""

from __future__ import annotations

import numpy as np
import pytest

from models.tt_dit.perf import metrics
from models.tt_dit.perf import text_fidelity as tf
from models.tt_dit.perf.output import Output
from models.tt_dit.tests.unit.test_model_perf_harness import make_spec


def test_similarity_ignores_space_punctuation_and_by_default_case():
    assert tf.similarity("Iron Fox, Garage!", "IronFoxGarage") == 1.0
    assert tf.similarity("IRON FOX", "Iron Fox") == 1.0
    assert tf.similarity("IRON FOX", "Iron Fox", case=True) == pytest.approx(2 / 7)
    assert tf.similarity("Kettle", "Keitle") == pytest.approx(5 / 6)
    assert tf.similarity("", "") == 1.0 and tf.similarity("abc", "") == 0.0


def test_sample_indices_three_per_second_with_both_ends():
    indices = tf.sample_indices(81, 16)  # Wan2.2: 81 frames at 16 fps, 5.06 s
    assert len(indices) == 16 and indices[0] == 0 and indices[-1] == 80
    assert len(tf.sample_indices(1000, 16)) == tf.MAX_FRAMES
    assert tf.sample_indices(1, 16) == [0]


def test_fragments_drop_unsure_and_repeated_reads():
    assert tf.fragments([("Fresh", 0.99), ("Grill", 0.5), ("Fresh.", 0.9), ("fresh", 0.9)]) == ["Fresh", "fresh"]


def test_match_joins_fragments_and_keeps_them_with_their_target():
    targets = ["A Quiet Evening Between Two Friends", "Scene One"]
    assert tf.match(["Copper Kettle"], ["Kettle", "Copper"]) == ["CopperKettle"]
    # "Scene One" would raise the long target's similarity a little; it stays with its own target.
    assert tf.match(targets, ["A Quiet Evieing", "Betthen Two Friends", "Scene One"]) == [
        "A Quiet EvieingBetthen Two Friends",
        "Scene One",
    ]
    assert tf.match(["Torque 22"], ["zzzz"]) == [""]  # below MIN_SIMILARITY: no match
    assert tf.match(["MX-7"], []) == [""]


def test_score_reads():
    perfect = tf.score_reads(["Fresh Grill"], [["Fresh Grill"]] * 4)
    assert perfect["score"] == perfect["score_case"] == 100.0 and perfect["extra"] == 0.0
    assert perfect["reads"] == ["Fresh Grill"]

    capitals = tf.score_reads(["Iron Fox"], [["IRON FOX"]] * 4)
    # Case-sensitive, 2 of 7 letters match in every frame; the misspelling is steady, so temporal stays 1.
    assert capitals["score"] == 100.0 and capitals["score_case"] == pytest.approx(harmonic(2 / 7, 1.0))

    # Text that appears in half the frames: spatial 0.5; temporal counts only pairs that both matched.
    blinking = tf.score_reads(["Nova"], [["Nova"], [], ["Nova"], []])
    assert blinking["spatial"] == 0.5 and blinking["temporal"] == 0.0 and blinking["score"] == 0.0

    # Longer targets weigh more; text matching no target is extra.
    mixed = tf.score_reads(["City Cup 2024", "Go"], [["City Cup 2024", "adidas"]] * 2)
    assert mixed["spatial"] == pytest.approx(11 / 13) and mixed["extra"] == pytest.approx(6 / 17)


def harmonic(spatial: float, temporal: float) -> float:
    return 100 * 2 * spatial * temporal / (spatial + temporal)


def clip_of(frame_ids: list[int]) -> np.ndarray:
    """Frames whose first pixel is an id the stand-in OCR looks up."""
    clip = np.zeros((len(frame_ids), 8, 8, 3), np.uint8)
    clip[:, 0, 0, 0] = frame_ids
    return clip


@pytest.fixture
def fake_ocr(monkeypatch):
    reads = {1: [("Fresh Grill", 0.99)], 2: [("Fresh Gril", 0.99)], 3: []}
    calls = []

    def ocr(frame):
        calls.append(int(frame[0, 0, 0]))
        return reads[int(frame[0, 0, 0])]

    monkeypatch.setattr(tf, "ocr", ocr)
    return calls


def test_reference_free_text_metrics(fake_ocr):
    spec = make_spec(output_spec={"kind": "video", "metrics": ["quality.text.*"]})
    output = Output(
        kind="video",
        clips=[clip_of([1] * 16), clip_of([2] * 16), clip_of([3] * 16)],
        text_targets=[["Fresh Grill"], ["Fresh Grill"], None],  # the third clip's prompt asks for no text
    )
    info: dict = {}
    values = metrics.reference_free(spec, output, info=info)
    misspelled = harmonic(9 / 10, 1.0)  # "Fresh Gril": one letter short in every frame
    assert values["quality.text.score"] == pytest.approx((100 + misspelled) / 2)
    assert values["quality.text.score_worst"] == pytest.approx(misspelled)
    assert values["quality.text.extra"] == 0.0
    assert [row["clip"] for row in info["text_per_clip"]] == [0, 1]
    assert info["text_per_clip"][1]["reads"] == ["Fresh Gril"]
    assert 3 not in fake_ocr  # the clip with no targets is not read

    fake_ocr.clear()
    plain = Output(kind="video", clips=[clip_of([1] * 16)])
    assert not any(k.startswith("quality.text") for k in metrics.reference_free(spec, plain))
    assert fake_ocr == []


def test_text_delta_only_when_asked(fake_ocr):
    reference = Output(kind="video", clips=[clip_of([1] * 16), clip_of([1] * 16)])
    test = Output(kind="video", clips=[clip_of([1] * 16), clip_of([2] * 16)], text_targets=[["Fresh Grill"]] * 2)
    assert "quality.text.score_delta" not in metrics.comparison(reference, test)
    values = metrics.comparison(reference, test, {"quality.text.score_delta": {}})
    lost = harmonic(9 / 10, 1.0) - 100
    assert values["quality.text.score_delta"] == pytest.approx(lost / 2)
    assert values["quality.text.score_delta_worst"] == pytest.approx(lost)


def test_real_ocr_reads_drawn_text():
    pytest.importorskip("rapidocr_onnxruntime")
    cv2 = pytest.importorskip("cv2")
    frame = np.full((240, 640, 3), 255, np.uint8)
    cv2.putText(frame, "Iron Fox Garage", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
    clip = np.stack([frame] * 4)
    scores = tf.score_clip(clip, ["Iron Fox Garage", "MX-7"], fps=16)
    assert scores["reads"][0].replace(" ", "") == "IronFoxGarage" and scores["reads"][1] == ""
    assert scores["spatial"] == pytest.approx(13 / 16)  # the first target, weighted by length; MX-7 missing
