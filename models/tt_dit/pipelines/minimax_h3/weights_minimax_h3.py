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
from collections.abc import Mapping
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


@dataclass(frozen=True)
class _Repo:
    """What a snapshot of one HuggingFace repo must hold, and how it is fetched."""

    repo_id: str
    path_env: str
    always_files: tuple[str, ...]
    always_dirs: tuple[str, ...]
    # A file each required partition must hold: a bare directory (an interrupted fetch, a stray mkdir) is no partition.
    marker: str | None
    partition_gb: Mapping[str, float]

    @property
    def name(self) -> str:
        return self.repo_id.rsplit("/", 1)[-1]

    @property
    def always_patterns(self) -> tuple[str, ...]:
        return (*self.always_files, *(f"{name}/*" for name in self.always_dirs))


def _missing_partitions(repo: _Repo, directory: Path, required: tuple[str, ...]) -> list[str]:
    return [
        name
        for name in required
        if not (directory / name).is_dir() or (repo.marker and not (directory / name / repo.marker).is_file())
    ]


def _missing_always_assets(repo: _Repo, directory: Path) -> list[str]:
    missing = [name for name in repo.always_files if not (directory / name).is_file()]
    missing += [name for name in repo.always_dirs if not (directory / name).is_dir()]
    return missing


def _is_complete(repo: _Repo, directory: Path, required: tuple[str, ...]) -> bool:
    """Whether `directory` holds every required partition and every always-fetched asset."""
    return (
        directory.is_dir()
        and not _missing_partitions(repo, directory, required)
        and not _missing_always_assets(repo, directory)
    )


def _cached_snapshot(repo: _Repo, required: tuple[str, ...]) -> Path | None:
    """A cached snapshot that already holds every required partition and the always-fetched assets.

    The revision `refs/main` points at is preferred, then the most recently modified snapshot. A
    partial snapshot (weights present, tokenizer absent) is passed over rather than returned, so the
    caller falls through to a download that completes it instead of failing later at the tokenizer.
    """
    repo_dir = hf_hub_cache_dir() / f"models--{repo.repo_id.replace('/', '--')}"
    snapshots = repo_dir / "snapshots"
    if not snapshots.is_dir():
        return None
    candidates = sorted((s for s in snapshots.iterdir() if s.is_dir()), key=lambda s: s.stat().st_mtime, reverse=True)
    main_ref = repo_dir / "refs" / "main"
    if main_ref.is_file():
        revision = main_ref.read_text().strip()
        candidates.sort(key=lambda s: s.name != revision)  # stable: refs/main first, then by mtime
    for snapshot in candidates:
        if _is_complete(repo, snapshot, required):
            return snapshot
    return None


def _download(repo: _Repo, required: tuple[str, ...]) -> Path:
    from huggingface_hub import snapshot_download

    allow_patterns = [*repo.always_patterns, *(f"{name}/*" for name in required)]
    estimate = sum(repo.partition_gb.get(name, 0.0) for name in required)
    logger.info(
        f"Downloading {repo.name} partitions {list(required)} (~{estimate:.0f} GB) from "
        f"HuggingFace: {repo.repo_id} -> {hf_hub_cache_dir()}"
    )
    return Path(snapshot_download(repo_id=repo.repo_id, allow_patterns=allow_patterns))


def resolve_snapshot(
    repo_id: str,
    *required_subdirs: str,
    path_env: str,
    always_files: tuple[str, ...] = (),
    always_dirs: tuple[str, ...] = (),
    marker: str | None = None,
    partition_gb: Mapping[str, float] | None = None,
    weights_dir: str | os.PathLike | None = None,
    allow_download: bool | None = None,
) -> Path:
    """The snapshot directory of `repo_id` holding every partition in `required_subdirs`.

    `weights_dir` (or `$<path_env>`) wins when it is set; otherwise the HuggingFace cache
    (after linking in the local mirror, if it holds the repo) is searched and then, with
    `$TT_DIT_ALLOW_HF_DOWNLOAD=1`, fetched. Raises `WeightsNotFoundError`
    when nothing resolves and downloads are off.

    An explicit directory is checked for the required partitions only: it is the caller's own layout,
    and a partition-only directory is a legitimate way to run one component's tests. A cached or
    downloaded snapshot must also hold the always-fetched assets, since a snapshot missing them can
    be completed by the download this resolver gates.
    """
    repo = _Repo(repo_id, path_env, always_files, always_dirs, marker, partition_gb or {})
    if allow_download is None:
        allow_download = os.environ.get(ALLOW_DOWNLOAD_ENV) == "1"

    required = tuple(required_subdirs)
    explicit = weights_dir or os.environ.get(path_env)

    if explicit:
        directory = Path(explicit)
        if not directory.is_dir():
            raise WeightsNotFoundError(f"{path_env} points at {directory}, which is not a directory")
        missing = _missing_partitions(repo, directory, required)
        if missing:
            raise WeightsNotFoundError(f"{repo.name} snapshot at {directory} is missing {missing}")
        return directory

    ensure_cached(repo_id)
    cached = _cached_snapshot(repo, required)
    if cached is not None:
        return cached

    if not allow_download:
        raise WeightsNotFoundError(
            f"{repo.name} weights not found (needed partitions: {list(required) or ['<any>']}).\n"
            f"Point {path_env} at a snapshot, or re-run with {ALLOW_DOWNLOAD_ENV}=1 "
            f"to fetch {repo_id} into {hf_hub_cache_dir()}."
        )

    snapshot = _download(repo, required)
    missing = _missing_partitions(repo, snapshot, required) + _missing_always_assets(repo, snapshot)
    if missing:
        raise WeightsNotFoundError(f"downloaded {repo.name} snapshot at {snapshot} is missing {missing}")
    return snapshot


def resolve_weights_dir(
    *required_subdirs: str,
    weights_dir: str | os.PathLike | None = None,
    allow_download: bool | None = None,
) -> Path:
    """The MiniMax-H3 snapshot directory holding every partition in `required_subdirs` (see `resolve_snapshot`)."""
    return resolve_snapshot(
        MINIMAX_H3_REPO_ID,
        *required_subdirs,
        path_env=MODEL_PATH_ENV,
        always_files=_ALWAYS_FILES,
        always_dirs=_ALWAYS_DIRS,
        partition_gb=_PARTITION_GB,
        weights_dir=weights_dir,
        allow_download=allow_download,
    )


# Fallbacks for the Turbo factory's adapter arguments when the caller passes nothing.
LORA_PATH_ENV = "MINIMAX_H3_LORA_PATH"
LORA_STRENGTH_ENV = "MINIMAX_H3_LORA_STRENGTH"
VIDEO_SHIFT_ENV = "MINIMAX_H3_VIDEO_SHIFT"
AUDIO_SHIFT_ENV = "MINIMAX_H3_AUDIO_SHIFT"
VSA_SPARSITY_ENV = "MINIMAX_H3_VSA_SPARSITY"
VSA_TILE_SIZE_ENV = "MINIMAX_H3_VSA_TILE_SIZE"
VSA_REF_KEEP_RATE_ENV = "MINIMAX_H3_VSA_REF_KEEP_RATE"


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


def resolve_vsa_config(
    trained_sparsity: float, trained_tile_size: int = 64, trained_ref_keep_rate: float | None = None
) -> MiniMaxH3VSAConfig | None:
    """Video sparse attention as a student was trained, unless `MINIMAX_H3_VSA_SPARSITY`,
    `MINIMAX_H3_VSA_TILE_SIZE` or `MINIMAX_H3_VSA_REF_KEEP_RATE` set another value.

    Sparsity 0 runs dense attention (None); keep rate 0 or empty keeps reference videos dense.
    """
    raw = os.environ.get(VSA_SPARSITY_ENV)
    sparsity = trained_sparsity if raw is None else float(raw)
    if not sparsity:
        return None
    from ...models.transformers.minimax_h3.vsa_prepass import MiniMaxH3VSAConfig

    raw = os.environ.get(VSA_TILE_SIZE_ENV)
    tile_size = trained_tile_size if raw is None else int(raw)
    raw = os.environ.get(VSA_REF_KEEP_RATE_ENV)
    ref_keep_rate = trained_ref_keep_rate if raw is None else (float(raw) if raw.strip() else None)
    return MiniMaxH3VSAConfig(sparsity=sparsity, tile_size=tile_size, ref_keep_rate=ref_keep_rate or None)
