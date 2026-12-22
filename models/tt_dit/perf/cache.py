# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Saved outputs: run directories and the reference output cache.

A run directory holds one spec's output, so it can be compared later without a device (`save_output`,
`load_output`): `meta.json` (the spec's identity, timings, fps, prompt, seeds, commit, machine), then for
video and image the exact frames, `output_<i>.mkv` (lossless), and an `output_<i>.mp4` to watch and for
the quality metrics; for a tensor, `output.pt`. A cached reference is a run directory at a fixed place.

A reference runs only when `--rerun_reference` asks for it; otherwise its output comes from here.
Entries live in the golden cache directory, `$TT_DIT_TEST_GOLDEN_CACHE_DIR` (for the harness it
defaults to `~/.cache/tt_dit/golden`; see `models.tt_dit.utils.golden`), under
`perf_references/<model_name>/<key>/`. The key hashes the reference spec without its bounds and notes, plus
the torch version for a torch reference, so anything that changes the output gives a new key. The
commit is not in the key: `meta.json` records it, and `result.json` repeats it so a stale reference is
visible.

Comparisons (PSNR, SSIM, LPIPS, ...) read the exact frames, so they measure the model and not a codec.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import video
from .output import Output
from .spec import ReferenceFreeModelPerfSpec, canonical_json, is_tt_machine

VIDEO_CRF = 17
VIDEO_PRESET = "veryfast"


class ReferenceNotCached(LookupError):
    pass


def cache_root() -> Path:
    """The golden cache directory: the tests and the harness share one variable."""
    from models.tt_dit.utils.golden import DEFAULT_HARNESS_GOLDEN_DIR, golden_dir

    return golden_dir(DEFAULT_HARNESS_GOLDEN_DIR)


def cache_key(spec: ReferenceFreeModelPerfSpec) -> str:
    identity: dict[str, Any] = {"spec": spec.identity()}
    if not is_tt_machine(spec.machine_spec):
        import torch

        identity["torch"] = torch.__version__
    return hashlib.sha256(canonical_json(identity).encode()).hexdigest()[:20]


def entry_dir(spec: ReferenceFreeModelPerfSpec) -> Path:
    return cache_root() / "perf_references" / spec.model_name / cache_key(spec)


def write_video(clip: np.ndarray, path: Path, fps: int) -> None:
    video.write_video(clip, path, fps, crf=VIDEO_CRF, preset=VIDEO_PRESET)


def read_video(path: Path) -> np.ndarray:
    return video.read_video(path)


class OutputNotSaved(LookupError):
    pass


def save_output(directory: Path, spec: ReferenceFreeModelPerfSpec, output: Output, meta: dict[str, Any]) -> Path:
    """Write `output` and its `meta.json` into `directory`, which may already hold other files."""
    directory.mkdir(parents=True, exist_ok=True)
    if output.kind == "tensor":
        import torch

        tensor = (
            output.tensor if isinstance(output.tensor, torch.Tensor) else torch.as_tensor(np.asarray(output.tensor))
        )
        torch.save(tensor.detach().cpu(), directory / "output.pt")
    else:
        for index, clip in enumerate(output.clips):
            frames = np.asarray(clip)
            frames = frames[None] if frames.ndim == 3 else frames  # an image is a one-frame clip
            video.write_exact(frames, directory / f"output_{index}.mkv", output.fps)
            write_video(frames, directory / f"output_{index}.mp4", output.fps)
    record = {
        **meta,
        "id": spec.id,
        "spec": spec.identity(),
        "kind": output.kind,
        "num_clips": len(output.clips),
        "timings": output.timings,
        "fps": output.fps,
        "prompt": output.prompt,
        "seeds": output.seeds,
    }
    (directory / "meta.json").write_text(json.dumps(record, indent=2, default=str) + "\n")
    return directory


def load_output(directory: Path) -> tuple[Output, dict[str, Any]]:
    """The output `save_output` wrote, and its meta. Raises `OutputNotSaved` if it is not there."""
    directory = Path(directory)
    meta_path = directory / "meta.json"
    if not meta_path.is_file():
        raise OutputNotSaved(f"no saved output in {directory} (no meta.json)")
    meta = json.loads(meta_path.read_text())
    output = Output(
        kind=meta["kind"],
        timings=meta.get("timings", {}),
        fps=meta.get("fps", 16),
        prompt=meta.get("prompt"),
        seeds=meta.get("seeds", []),
    )
    if output.kind == "tensor":
        path = directory / "output.pt"
        if not path.is_file():
            raise OutputNotSaved(f"{directory} has no output.pt")
        import torch

        output.tensor = torch.load(path, weights_only=True)
    else:
        for index in range(meta["num_clips"]):
            path = directory / f"output_{index}.mkv"
            if not path.is_file():
                lossy = (directory / f"output_{index}.mp4").is_file() or (directory / f"clip_{index}.mp4").is_file()
                why = "only a lossy MP4, made before outputs were kept exactly; run it again" if lossy else "none"
                raise OutputNotSaved(f"{directory} has no exact frames for clip {index} ({why})")
            frames = read_video(path)
            output.clips.append(frames[0] if output.kind == "image" else frames)
    return output, meta
