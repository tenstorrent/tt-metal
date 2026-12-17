# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The reference output cache.

A reference runs only when `--rerun_reference` asks for it; otherwise its output comes from here.
Entries live in the golden cache directory, `$TT_DIT_TEST_GOLDEN_CACHE_DIR` (for the harness it
defaults to `~/.cache/tt_dit/golden`; see `models.tt_dit.utils.golden`), under
`perf_references/<model_name>/<key>/`. The key hashes the reference spec without its bounds and notes, plus
the torch version for a torch reference, so anything that changes the output gives a new key. The
commit is not in the key: `meta.json` records it, and `result.json` repeats it so a stale reference is
visible.

Tensors are stored as `output.pt`. Video is stored as MP4, one file per seed. The test side is put
through the same encode and decode before comparison (`roundtrip`), so both sides carry the same codec
loss.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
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


def clip_paths(spec: ReferenceFreeModelPerfSpec) -> list[Path]:
    """A cached video reference's clip files, in clip order."""
    directory = entry_dir(spec)
    meta = json.loads((directory / "meta.json").read_text())
    return [directory / f"clip_{index}.mp4" for index in range(meta["num_clips"])]


def write_video(clip: np.ndarray, path: Path, fps: int) -> None:
    video.write_video(clip, path, fps, crf=VIDEO_CRF, preset=VIDEO_PRESET)


def read_video(path: Path) -> np.ndarray:
    return video.read_video(path)


def roundtrip(clips: list[Any], fps: int) -> list[np.ndarray]:
    """The clips after the same MP4 encode and decode the cache applies to a reference."""
    out = []
    with tempfile.TemporaryDirectory(prefix="tt_dit_perf_") as directory:
        for index, clip in enumerate(clips):
            path = Path(directory) / f"clip_{index}.mp4"
            write_video(clip, path, fps)
            out.append(read_video(path))
    return out


def store(spec: ReferenceFreeModelPerfSpec, output: Output, meta: dict[str, Any]) -> Path:
    final = entry_dir(spec)
    final.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{final.name}.", dir=final.parent))
    try:
        if output.kind == "tensor":
            import torch

            tensor = (
                output.tensor if isinstance(output.tensor, torch.Tensor) else torch.as_tensor(np.asarray(output.tensor))
            )
            torch.save(tensor.detach().cpu(), staging / "output.pt")
        else:
            for index, clip in enumerate(output.clips):
                write_video(clip, staging / f"clip_{index}.mp4", output.fps)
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
            "prompts": output.prompts,
            "vbench_info": output.vbench_info,
        }
        (staging / "meta.json").write_text(json.dumps(record, indent=2, default=str))
        if final.exists():
            shutil.rmtree(final)
        staging.rename(final)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return final


def load(spec: ReferenceFreeModelPerfSpec) -> tuple[Output, dict[str, Any]]:
    directory = entry_dir(spec)
    meta_path = directory / "meta.json"
    if not meta_path.is_file():
        msg = (
            f"no cached reference for {spec.id} (looked in {directory}); "
            "run once with --rerun_reference to create it"
        )
        raise ReferenceNotCached(msg)
    meta = json.loads(meta_path.read_text())
    output = Output(
        kind=meta["kind"],
        timings=meta.get("timings", {}),
        fps=meta.get("fps", 16),
        prompt=meta.get("prompt"),
        seeds=meta.get("seeds", []),
        prompts=meta.get("prompts", []),
        vbench_info=meta.get("vbench_info", []),
    )
    if output.kind == "tensor":
        import torch

        output.tensor = torch.load(directory / "output.pt", weights_only=True)
    else:
        output.clips = [read_video(directory / f"clip_{index}.mp4") for index in range(meta["num_clips"])]
    return output, meta
