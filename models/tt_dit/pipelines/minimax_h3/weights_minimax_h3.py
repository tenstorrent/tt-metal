# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Resolve the MiniMax-H3 diffusers snapshot, optionally fetching it from HuggingFace.

Resolution order matches the lightx2v loader (`experimental/utils/lightx2v_loader.py`): an explicit
path first, then the HuggingFace cache (first linked in from the local mirror, see
`utils/hf_local_mirror.py`), then a download -- and the download only happens when it has been opted
into with `TT_DIT_ALLOW_HF_DOWNLOAD=1`, so no test run pulls 144 GB by surprise.

Only the diffusers partitions the caller asks for are fetched. The repo's top-level `FL2VA/` and
`Ref2VA/` trees are self-contained original-format bundles that duplicate the root partitions and
are never read here, so skipping them takes the full 498 GB repo down to ~144 GB for `t2va`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from ...utils.hf_local_mirror import ensure_cached, hf_hub_cache_dir

if TYPE_CHECKING:
    from ...models.transformers.minimax_h3.vsa_prepass import MiniMaxH3VSAConfig

MINIMAX_H3_REPO_ID = "MiniMaxAI/MiniMax-H3"

MODEL_PATH_ENV = "MINIMAX_H3_MODEL_PATH"
ALLOW_DOWNLOAD_ENV = "TT_DIT_ALLOW_HF_DOWNLOAD"

# Cheap assets (~20 MB together) that the pipeline reads for any task: the model index, the two
# scheduler configs, the tokenizer, and the processor. Always fetched so a partition-scoped download
# still runs, and required of a cached snapshot for the same reason: a snapshot that another tool
# fetched with its own `allow_patterns` can hold every weight partition and still lack them.
_ALWAYS_FILES = ("model_index.json",)
_ALWAYS_DIRS = ("scheduler", "audio_scheduler", "tokenizer", "processor")
_ALWAYS_PATTERNS = (*_ALWAYS_FILES, *(f"{name}/*" for name in _ALWAYS_DIRS))

# Approximate on-disk cost per partition, for the pre-download log line.
_PARTITION_GB = {
    "transformer": 66.3,
    "transformer_ref": 66.3,
    "text_encoder": 66.7,
    "vae": 10.4,
    "audio_vae": 0.6,
}


class WeightsNotFoundError(FileNotFoundError):
    """Raised when the MiniMax-H3 snapshot is not on disk and downloads are disabled."""


def _missing_partitions(directory: Path, required: tuple[str, ...]) -> list[str]:
    return [name for name in required if not (directory / name).is_dir()]


def _missing_always_assets(directory: Path) -> list[str]:
    missing = [name for name in _ALWAYS_FILES if not (directory / name).is_file()]
    missing += [name for name in _ALWAYS_DIRS if not (directory / name).is_dir()]
    return missing


def _is_complete(directory: Path, required: tuple[str, ...]) -> bool:
    """Whether `directory` holds every required partition and every always-fetched asset."""
    return directory.is_dir() and not _missing_partitions(directory, required) and not _missing_always_assets(directory)


def _cached_snapshot(required: tuple[str, ...]) -> Path | None:
    """A cached snapshot that already holds every required partition and the always-fetched assets.

    The revision `refs/main` points at is preferred, then the most recently modified snapshot. A
    partial snapshot (weights present, tokenizer absent) is passed over rather than returned, so the
    caller falls through to a download that completes it instead of failing later at the tokenizer.
    """
    repo_dir = hf_hub_cache_dir() / f"models--{MINIMAX_H3_REPO_ID.replace('/', '--')}"
    snapshots = repo_dir / "snapshots"
    if not snapshots.is_dir():
        return None
    candidates = sorted((s for s in snapshots.iterdir() if s.is_dir()), key=lambda s: s.stat().st_mtime, reverse=True)
    main_ref = repo_dir / "refs" / "main"
    if main_ref.is_file():
        revision = main_ref.read_text().strip()
        candidates.sort(key=lambda s: s.name != revision)  # stable: refs/main first, then by mtime
    for snapshot in candidates:
        if _is_complete(snapshot, required):
            return snapshot
    return None


def _download(required: tuple[str, ...]) -> Path:
    from huggingface_hub import snapshot_download

    allow_patterns = [*_ALWAYS_PATTERNS, *(f"{name}/*" for name in required)]
    estimate = sum(_PARTITION_GB.get(name, 0.0) for name in required)
    logger.info(
        f"Downloading MiniMax-H3 partitions {list(required)} (~{estimate:.0f} GB) from "
        f"HuggingFace: {MINIMAX_H3_REPO_ID} -> {hf_hub_cache_dir()}"
    )
    return Path(snapshot_download(repo_id=MINIMAX_H3_REPO_ID, allow_patterns=allow_patterns))


def resolve_weights_dir(
    *required_subdirs: str,
    weights_dir: str | os.PathLike | None = None,
    allow_download: bool | None = None,
) -> Path:
    """The snapshot directory holding every partition in `required_subdirs`.

    `weights_dir` (or `$MINIMAX_H3_MODEL_PATH`) wins when it is set; otherwise the HuggingFace cache
    (after linking in the local mirror, if it holds the repo) is searched and then, with
    `$TT_DIT_ALLOW_HF_DOWNLOAD=1`, fetched. Raises `WeightsNotFoundError`
    when nothing resolves and downloads are off.

    An explicit directory is checked for the required partitions only: it is the caller's own layout,
    and a partition-only directory is a legitimate way to run one component's tests. A cached or
    downloaded snapshot must also hold the always-fetched assets, since a snapshot missing them can
    be completed by the download this resolver gates.
    """
    if allow_download is None:
        allow_download = os.environ.get(ALLOW_DOWNLOAD_ENV) == "1"

    required = tuple(required_subdirs)
    explicit = weights_dir or os.environ.get(MODEL_PATH_ENV)

    if explicit:
        directory = Path(explicit)
        if not directory.is_dir():
            raise WeightsNotFoundError(f"{MODEL_PATH_ENV} points at {directory}, which is not a directory")
        missing = _missing_partitions(directory, required)
        if missing:
            raise WeightsNotFoundError(f"MiniMax-H3 snapshot at {directory} is missing {missing}")
        return directory

    ensure_cached(MINIMAX_H3_REPO_ID)
    cached = _cached_snapshot(required)
    if cached is not None:
        return cached

    if not allow_download:
        raise WeightsNotFoundError(
            f"MiniMax-H3 weights not found (needed partitions: {list(required) or ['<any>']}).\n"
            f"Point {MODEL_PATH_ENV} at a diffusers snapshot, or re-run with {ALLOW_DOWNLOAD_ENV}=1 "
            f"to fetch {MINIMAX_H3_REPO_ID} into {hf_hub_cache_dir()}."
        )

    snapshot = _download(required)
    missing = _missing_partitions(snapshot, required) + _missing_always_assets(snapshot)
    if missing:
        raise WeightsNotFoundError(f"downloaded MiniMax-H3 snapshot at {snapshot} is missing {missing}")
    return snapshot


# Fallbacks for the Turbo factory's adapter arguments when the caller passes nothing.
LORA_PATH_ENV = "MINIMAX_H3_LORA_PATH"
LORA_STRENGTH_ENV = "MINIMAX_H3_LORA_STRENGTH"
VIDEO_SHIFT_ENV = "MINIMAX_H3_VIDEO_SHIFT"
AUDIO_SHIFT_ENV = "MINIMAX_H3_AUDIO_SHIFT"
VSA_SPARSITY_ENV = "MINIMAX_H3_VSA_SPARSITY"
CUBE_TOPK_RATIOS_ENV = "MINIMAX_H3_CUBE_TOPK_RATIOS"


@dataclass(frozen=True)
class AdapterSettings:
    """Adapter settings resolved from arguments and environment.

    `lora_strength` multiplies the file's `alpha / rank` (applied by the loader), so 1.0 is "as trained";
    passing the published 0.0625 here would apply it twice.
    """

    lora_path: Path | None
    lora_strength: float
    video_shift: float
    audio_shift: float


def resolve_adapter_settings(
    *,
    lora_path: str | os.PathLike | None = None,
    lora_strength: float | None = None,
    video_shift: float | None = None,
    audio_shift: float | None = None,
    default_video_shift: float,
    default_audio_shift: float,
) -> AdapterSettings:
    """Explicit arguments win, then the environment, then the checkpoint's defaults.

    Shifts travel with the adapter: a wrong one is a valid schedule over the wrong grid, so nothing catches it.
    """
    env = os.environ
    path = lora_path or env.get(LORA_PATH_ENV) or None
    strength = float(env.get(LORA_STRENGTH_ENV, 1.0)) if lora_strength is None else float(lora_strength)
    if strength <= 0:
        raise ValueError(f"lora_strength must be positive, got {strength}")
    video = float(env.get(VIDEO_SHIFT_ENV, default_video_shift)) if video_shift is None else float(video_shift)
    audio = float(env.get(AUDIO_SHIFT_ENV, default_audio_shift)) if audio_shift is None else float(audio_shift)
    for name, value in (("video_shift", video), ("audio_shift", audio)):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    return AdapterSettings(
        lora_path=None if path is None else Path(path),
        lora_strength=strength,
        video_shift=video,
        audio_shift=audio,
    )


def resolve_vsa_config(trained_sparsity: float) -> MiniMaxH3VSAConfig | None:
    """Video sparse attention at the sparsity a student was trained at, unless `MINIMAX_H3_VSA_SPARSITY` sets
    another; 0 runs dense attention (None)."""
    raw = os.environ.get(VSA_SPARSITY_ENV)
    sparsity = trained_sparsity if raw is None else float(raw)
    if not sparsity:
        return None
    from ...models.transformers.minimax_h3.vsa_prepass import MiniMaxH3VSAConfig

    return MiniMaxH3VSAConfig(sparsity=sparsity)


def resolve_cube_config() -> MiniMaxH3VSAConfig | None:
    """Cube sparse attention from `MINIMAX_H3_CUBE_TOPK_RATIOS`, comma-separated keep ratios per denoise step as
    SGLang's `topk_ratio_list` (e.g. "1.0,1.0,0.8,0.7,0.6,0.5,0.5"); None when unset or empty."""
    raw = os.environ.get(CUBE_TOPK_RATIOS_ENV, "").strip()
    if not raw:
        return None
    from ...models.transformers.minimax_h3.vsa_prepass import MiniMaxH3VSAConfig

    return MiniMaxH3VSAConfig(topk_ratios=tuple(float(r) for r in raw.split(",")))
