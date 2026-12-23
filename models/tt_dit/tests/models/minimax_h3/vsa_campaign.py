# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The campaign inputs VSA vs dense is measured on, and their packed layouts computed from the inputs themselves.

A VSA perf case is its VSA segments: the dense prefix runs, each reference video a region (its token grid), and the
target video grid last. Rather than copying those from a pipeline log, ``campaign_layout`` rebuilds them from the
request -- prompt file, reference files, duration, canvas -- with
``ref2va_layout_from_inputs``, the same host-side steps the pipeline runs before its first device op. It needs the H3
benchmark asset pack (``H3BENCH_ASSETS``) and the checkpoint's tokenizer / processor / VAE configs
(``MINIMAX_H3_MODEL_PATH``); no device and no weights beyond those configs.

``LOGGED_LAYOUTS`` are the same 12 requests as the BH 4x8 pipeline logged them (2026-12-02, main of 2026-11-30), as
``(1D prefix, video grid)`` with reference videos as plain runs; they are the fallback when the assets are absent and
the reference the regeneration is checked against (its regions flattened). A request the
current pipeline refuses (``campaign_request_rejection``) is not measured. REF2VA-M's two videos carry soundtracks, which
the reference limits count as audio since #67999 (4 > 3), so its case loads the second video without one
(``video_audio=[True, False]``); its layouts here are the pipeline's for that request (logged 2026-12-04), and the
earlier both-soundtracks layouts are kept as data in ``HISTORICAL_LAYOUTS``.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from ....models.vae.minimax_h3.vae_minimax_h3 import MiniMaxH3VaeConfig
from ....pipelines.minimax_h3.packing import MINIMAX_H3_AUDIO_LATENTS_PER_SECOND
from ....pipelines.minimax_h3.pipeline_minimax_h3 import ref2va_layout_from_inputs
from ....pipelines.minimax_h3.references import check_references
from ....pipelines.minimax_h3.vsa_geometry import Segment
from .test_pdd_bench_samples_minimax_h3 import CASES as BENCH_CASES
from .test_pdd_bench_samples_minimax_h3 import FRAMES, HEIGHT, WIDTH, _references

BENCH_SECONDS = (5, 10, 15)


class CampaignCase(NamedTuple):
    """One H3 benchmark request at one duration: a ``test_vsa_attention`` case resolved to its layout at run time."""

    name: str
    seconds: int


CAMPAIGN_CASES = [CampaignCase(name, seconds) for name in BENCH_CASES for seconds in BENCH_SECONDS]

# (benchmark case, seconds) -> (prefix segments, target video grid), as the pipeline packed them on BH 4x8: main of
# 2026-11-30, and REF2VA-M (video_audio=[True, False]) from this branch on 2026-12-04.
LOGGED_LAYOUTS: dict[tuple[str, int], tuple[tuple[int, ...], tuple[int, int, int]]] = {
    ("REF2VA-L", 5): ((6, 1010, 17, 1010, 6, 1010, 16, 1008, 162, 12096, 574), (37, 24, 42)),
    ("REF2VA-L", 10): ((6, 1010, 17, 1010, 6, 1010, 16, 1008, 162, 12096, 970), (72, 24, 42)),
    ("REF2VA-L", 15): ((6, 1010, 17, 1010, 6, 1010, 16, 1008, 162, 12096, 1366), (107, 24, 42)),
    ("REF2VA-M", 5): ((6, 1010, 6, 1010, 6, 1010, 17, 1010, 6, 1010, 12, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 123, 3024, 162, 44352, 974), (37, 24, 42)),
    ("REF2VA-M", 10): ((6, 1010, 6, 1010, 6, 1010, 17, 1010, 6, 1010, 12, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 123, 3024, 162, 44352, 1370), (72, 24, 42)),
    ("REF2VA-M", 15): ((6, 1010, 6, 1010, 6, 1010, 17, 1010, 6, 1010, 12, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 123, 3024, 162, 44352, 1766), (107, 24, 42)),
    ("REF2VA-H", 5): ((6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 12, 1010, 6, 1010, 12, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 12, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 1533, 87696, 1388), (37, 24, 42)),
    ("REF2VA-H", 10): ((6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 12, 1010, 6, 1010, 12, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 12, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 1533, 97776, 1934), (72, 24, 42)),
    ("REF2VA-H", 15): ((6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 12, 1010, 6, 1010, 12, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 12, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 1533, 97776, 2330), (107, 24, 42)),
    ("SIZE-V", 5): ((17, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 113, 414, 37296, 414), (37, 24, 42)),
    ("SIZE-V", 10): ((17, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 113, 640, 57456, 810), (72, 24, 42)),
    ("SIZE-V", 15): ((17, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 113, 640, 57456, 1206), (107, 24, 42)),
}  # fmt: skip


# Earlier layouts of requests the case table has since changed, kept as data: REF2VA-M with both video soundtracks, as
# the pipeline packed it on main of 2026-11-30, before #67999 counted soundtracks against the 3-audio limit.
HISTORICAL_LAYOUTS: dict[tuple[str, int], tuple[tuple[int, ...], tuple[int, int, int]]] = {
    ("REF2VA-M", 5): ((6, 1010, 6, 1010, 6, 1010, 17, 1010, 6, 1010, 17, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 123, 3024, 162, 12096, 402, 32256, 974), (37, 24, 42)),
    ("REF2VA-M", 10): ((6, 1010, 6, 1010, 6, 1010, 17, 1010, 6, 1010, 17, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 123, 3024, 162, 12096, 402, 32256, 1370), (72, 24, 42)),
    ("REF2VA-M", 15): ((6, 1010, 6, 1010, 6, 1010, 17, 1010, 6, 1010, 17, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 123, 3024, 162, 12096, 402, 32256, 1766), (107, 24, 42)),
}  # fmt: skip


@lru_cache(maxsize=None)
def _processors(weights: str):
    from transformers import AutoImageProcessor, AutoTokenizer, AutoVideoProcessor

    return (
        AutoTokenizer.from_pretrained(weights, subfolder="tokenizer"),
        AutoImageProcessor.from_pretrained(weights, subfolder="text_encoder"),
        AutoVideoProcessor.from_pretrained(weights, subfolder="text_encoder"),
    )


@lru_cache(maxsize=None)
def _geometry_config(weights: str) -> dict:
    vae = MiniMaxH3VaeConfig.from_pretrained(Path(weights) / "vae")
    audio = json.loads((Path(weights) / "audio_vae" / "config.json").read_text())
    return dict(
        spatial_compression_ratio=vae.spatial_compression_ratio,
        latent_channels=vae.latent_channels,
        audio_sampling_rate=math.prod(audio["decoder_rates"]) * MINIMAX_H3_AUDIO_LATENTS_PER_SECOND,
        audio_latent_channels=audio["latent_channels"],
    )


def campaign_request_rejection(case: str, *, assets: str, weights: str) -> str | None:
    """Why the current pipeline refuses H3 benchmark ``case`` (its reference-limit checks), or None when it accepts it."""
    try:
        check_references(_references(Path(assets), BENCH_CASES[case]), _geometry_config(weights)["audio_sampling_rate"])
    except ValueError as error:
        return str(error)
    return None


@lru_cache(maxsize=None)
def campaign_layout(
    case: str, seconds: int, *, assets: str, weights: str
) -> tuple[tuple[Segment, ...], tuple[int, int, int]]:
    """``(segments, video_grid)`` of H3 benchmark ``case`` at ``seconds``, computed from its input files: the VSA
    segments with each reference video a region and the generated video last."""
    spec = BENCH_CASES[case]
    tokenizer, image_processor, video_processor = _processors(weights)
    _, grid, segments = ref2va_layout_from_inputs(
        (Path(assets) / spec["prompt"]).read_text().strip(),
        _references(Path(assets), spec),
        num_frames=FRAMES[seconds],
        height=HEIGHT,
        width=WIDTH,
        tokenizer=tokenizer,
        image_processor=image_processor,
        video_processor=video_processor,
        **_geometry_config(weights),
    )
    return segments, grid
