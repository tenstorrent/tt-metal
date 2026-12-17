# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Rendered-text fidelity: how well a clip writes the words its prompt asks for.

A prompt names the text it wants on screen as `text_targets` ("Iron Fox Garage", "MX-7"). Frames are
sampled at 3 per second (at most 30), OCR reads every frame (RapidOCR, PP-OCRv4 ONNX models that ship
inside the wheel, on the CPU), and each target is matched to the OCR fragments that spell it best.

The score follows TextVBench's T2V metric (Apache-2.0, https://github.com/zhang-zrq/TextVBench):

- similarity of two strings is 1 - Levenshtein distance / the longer length, after removing whitespace
  and punctuation;
- spatial fidelity S of a target is its mean similarity over the sampled frames (0 where nothing matched);
- temporal fidelity T is the mean similarity between the text matched in consecutive frames (0 for a pair
  where either frame matched nothing), so text that changes from frame to frame scores low;
- S and T of a clip are means over its targets weighted by target length, and the score is their
  harmonic mean, 100 * 2ST / (S + T);
- extra text is the share of OCR'd characters that match no target, averaged over frames.

TextVBench asks a VLM which OCR fragments belong to which target and whether the carrier (the sign, the
shirt) is in view. Here the fragments are chosen deterministically: each fragment goes to the target it
spells part of best, then each target, longest first, takes its best fragment and grows it one fragment
at a time (on either side) while that raises the similarity; a match below `MIN_SIMILARITY` counts as no
match. Every sampled frame counts, as if every carrier were always in view. Scores are therefore not the
paper's numbers, but they are deterministic, need no model server, and cost about 0.15 s of CPU per frame
(about 2.5 s per 81-frame clip). On ten TextVBench prompts rendered by Wan2.2 in three configs they track
TextVBench's own evaluator (with the same rule in place of its VLM) within a few points on most clips;
the gaps are OCR model differences (RapidOCR's PP-OCRv4 mobile against PaddleOCR's PP-OCRv6).

Case is ignored by default (`score`): Wan2.2 often writes a target in capitals ("IRON FOX"), which a
case-sensitive score counts as misspelled; `score_case` keeps case, as TextVBench does, using the same
fragments.

onnxruntime and rapidocr_onnxruntime (pinned in perf/requirements-text.txt) are imported only when a clip
has targets.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np

SAMPLE_FPS = 3.0
MAX_FRAMES = 30
MIN_CONFIDENCE = 0.80  # OCR detections below this are ignored, as in TextVBench
MIN_SIMILARITY = 0.3  # a target's best fragments must reach this to count as a match


def normalize(text: str, case: bool = False) -> str:
    """Without whitespace and punctuation, and casefolded unless `case`."""
    out = "".join(c for c in str(text) if not c.isspace() and not unicodedata.category(c).startswith("P"))
    return out if case else out.casefold()


def similarity(a: str, b: str, case: bool = False) -> float:
    """1 - normalized Levenshtein distance of the normalized strings; 1 for two empty strings."""
    a, b = normalize(a, case), normalize(b, case)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return 1.0 - previous[-1] / max(len(a), len(b))


def sample_indices(frame_count: int, fps: float) -> list[int]:
    """Frames at `SAMPLE_FPS` (at most `MAX_FRAMES`), evenly spaced and including the first and last."""
    if frame_count <= 1:
        return [0] * frame_count
    count = min(MAX_FRAMES, frame_count, max(1, math.ceil(frame_count / fps * SAMPLE_FPS)))
    return sorted({int(round(i)) for i in np.linspace(0, frame_count - 1, count)})


def fragments(detections: Sequence[tuple[str, float]]) -> list[str]:
    """The OCR texts to match: confident ones, each distinct (normalized) text once."""
    out, seen = [], set()
    for text, confidence in detections:
        key = normalize(text, case=True)
        if confidence >= MIN_CONFIDENCE and key and key not in seen:
            seen.add(key)
            out.append(text)
    return out


def partial_similarity(fragment: str, target: str) -> float:
    """How well `fragment` spells some part of `target`: its best similarity to a window of the target
    as long as the fragment (to the whole target if the fragment is longer)."""
    f, t = normalize(fragment), normalize(target)
    if len(f) >= len(t):
        return similarity(f, t)
    return max(similarity(f, t[i : i + len(f)]) for i in range(len(t) - len(f) + 1))


def match(targets: Sequence[str], frame_fragments: Sequence[str]) -> list[str]:
    """For each target, the joined fragments that spell it best ("" for no match).

    Each fragment first goes to the target it spells part of best (`partial_similarity`, ties to the
    longer target), so a long target cannot absorb a fragment that is another target's text; a target
    then joins its own fragments, as `match` describes in the module docstring."""
    owner = {}
    for i, fragment in enumerate(frame_fragments):
        best = max(range(len(targets)), key=lambda t: (partial_similarity(fragment, targets[t]), len(targets[t])))
        owner[i] = best
    used: set[int] = set()
    chosen = [""] * len(targets)
    for t in sorted(range(len(targets)), key=lambda i: -len(normalize(targets[i]))):
        free = [i for i in range(len(frame_fragments)) if i not in used and owner[i] == t]

        def score(ids: list[int]) -> float:
            return similarity(targets[t], "".join(frame_fragments[i] for i in ids))

        if not free:
            continue
        ids = max(([i] for i in free), key=score)
        while True:
            options = [o for i in free if i not in ids for o in ([i, *ids], [*ids, i])]
            better = max(options, key=score, default=None)
            if better is None or score(better) <= score(ids):
                break
            ids = better
        if score(ids) >= MIN_SIMILARITY:
            used.update(ids)
            chosen[t] = "".join(frame_fragments[i] for i in ids)
    return chosen


def score_reads(targets: Sequence[str], frames: Sequence[Sequence[str]]) -> dict[str, Any]:
    """The clip's scores from each sampled frame's fragments (see the module docstring)."""
    weights = [len(normalize(t)) for t in targets]
    matched = [match(targets, f) for f in frames]
    out: dict[str, Any] = {}
    for suffix, case in (("", False), ("_case", True)):
        spatial, temporal = [], []
        for t, target in enumerate(targets):
            reads = [m[t] for m in matched]
            spatial.append(float(np.mean([similarity(target, r, case) if r else 0.0 for r in reads])))
            pairs = [similarity(a, b, case) if a and b else 0.0 for a, b in zip(reads, reads[1:])]
            temporal.append(float(np.mean(pairs)) if pairs else spatial[-1])
        s = float(np.average(spatial, weights=weights)) if sum(weights) else 0.0
        tt = float(np.average(temporal, weights=weights)) if sum(weights) else 0.0
        out[f"score{suffix}"] = 100.0 * 2 * s * tt / (s + tt) if s > 0 and tt > 0 else 0.0
        out[f"spatial{suffix}"] = s
        out[f"temporal{suffix}"] = tt
    extra = []
    for f, m in zip(frames, matched):
        total = sum(len(normalize(x)) for x in f)
        hit = sum(len(normalize(x)) for x in m)
        extra.append((total - hit) / total if total else 0.0)
    out["extra"] = float(np.mean(extra)) if extra else 0.0
    # The read each target got most often, for result.json: what the clip actually wrote.
    out["reads"] = [_most_common([m[t] for m in matched if m[t]]) for t in range(len(targets))]
    return out


def _most_common(values: list[str]) -> str:
    return max(set(values), key=lambda v: (values.count(v), v)) if values else ""


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def ocr(frame: np.ndarray) -> list[tuple[str, float]]:
    """(text, confidence) of every line RapidOCR finds in an RGB uint8 frame."""
    result, _ = _engine()(np.ascontiguousarray(frame[..., ::-1]))  # RapidOCR takes BGR, as cv2 reads
    return [(text, float(confidence)) for _, text, confidence in result or []]


def score_clip(clip: np.ndarray, targets: Sequence[str], fps: float) -> dict[str, Any]:
    """OCR the sampled frames of a (T, H, W, 3) uint8 clip and score them against `targets`."""
    frames = [fragments(ocr(clip[i])) for i in sample_indices(len(clip), fps)]
    return score_reads(targets, frames)
