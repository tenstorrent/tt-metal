# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Time each VBench dimension (and the CLIP score) separately over a rendered VBench bundle.

``vbench_bundle evaluate`` scores every dimension of a clip in one VBench call, so it reports scores but
not where the time goes. This tool scores the same bundle one dimension at a time, in one process with a
fixed torch thread count, and splits each dimension's time into model load (``init_submodules``, once
per dimension) and compute (``compute_<dimension>``, once per clip). It is the reference for moving
scorers off the CPU: run it with ``--device cpu`` now and with the new device later, on the same bundle.

    python -m models.tt_dit.utils.vbench_timing --bundle DIR [--bundle DIR2 ...] [--backend cpu|tt] --out results.json

``--backend vbench`` (the default) times VBench's own ``compute_<dimension>`` calls, as CI scores today.
``--backend cpu`` / ``--backend tt`` time ``models.tt_dit.vbench_tt.scorer``, which loads each model once
(reported as load time) and runs its forward passes on the CPU or a Tenstorrent mesh.

Each VBench dimension loads its model inside ``compute_<dimension>`` on every call (``init_submodules``
only resolves paths), so a VBench dimension's per-clip time includes its model load, as it does in CI.
The CLIP score loads its model once, reported separately as load time. An untimed warm-up pass first
scores one clip per metric, so model downloads and a cold cache do not inflate the timings.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path

from models.tt_dit.utils.vbench import vbench_prompt_list
from models.tt_dit.utils.vbench_bundle import clip_path, read_manifest

CLIP_SCORE = "clip_score"

# VBench's dimensions, each a module ``vbench.<dimension>`` with a ``compute_<dimension>`` function.
# Only these names are imported, so a dimension from the command line or a manifest can't name another module.
VBENCH_DIMENSIONS = frozenset(
    {
        "aesthetic_quality",
        "appearance_style",
        "background_consistency",
        "color",
        "dynamic_degree",
        "human_action",
        "imaging_quality",
        "motion_smoothness",
        "multiple_objects",
        "object_class",
        "overall_consistency",
        "scene",
        "spatial_relationship",
        "subject_consistency",
        "temporal_flickering",
        "temporal_style",
    }
)


def _vbench_compute(dim):
    """VBench's ``compute_<dim>``, for a dimension in ``VBENCH_DIMENSIONS``."""
    import importlib

    if dim not in VBENCH_DIMENSIONS:
        raise ValueError(f"unknown VBench dimension {dim!r}; expected one of {sorted(VBENCH_DIMENSIONS)}")
    return getattr(importlib.import_module(f"vbench.{dim}"), f"compute_{dim}")


def _timed(fn, *args, **kwargs):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - start


def _clip_score(encoder, video, prompt, num_frames=8):
    """test_pipeline_wan.py's CLIP check: mean CLIP score x100 over ~8 evenly spaced frames."""
    import decord
    import numpy as np
    from PIL import Image

    reader = decord.VideoReader(str(video))
    indices = np.linspace(0, len(reader) - 1, min(num_frames, len(reader)), dtype=int)
    frames = reader.get_batch(list(indices)).asnumpy()
    scores = [encoder.get_clip_score(prompt, Image.fromarray(frame)).item() * 100.0 for frame in frames]
    return sum(scores) / len(scores)


def time_bundle(bundle, *, device, dimensions=None, clip_score=True, vbench_obj, warmup=False):
    from vbench.utils import init_submodules

    manifest = read_manifest(bundle)
    results = []
    for index, prompt in enumerate(manifest.prompts):
        dims = dimensions or list(prompt.thresholds)
        seeds = manifest.seeds[:1] if warmup else manifest.seeds
        clips = [clip_path(bundle, index, seed).resolve() for seed in seeds]
        tag = "warm-up " if warmup else ""
        for dim in dims:
            submodules = init_submodules([dim])
            load_s = None  # loaded inside compute: see the module docstring
            compute = _vbench_compute(dim)
            per_clip = []
            for seed, video in zip(seeds, clips):
                info = vbench_obj.build_full_info_json(
                    str(video),
                    f"{dim}_p{index}_s{seed}",
                    [dim],
                    vbench_prompt_list(str(video), prompt.text),
                    mode="custom_input",
                )
                out, compute_s = _timed(compute, info, device, submodules[dim])
                per_clip.append({"seed": seed, "score": float(out[0]), "compute_s": compute_s})
                print(f"  {tag}p{index} s{seed} {dim:24} {out[0]:.4f}  {compute_s:7.2f}s", flush=True)
            results.append(_summary(bundle, index, prompt, dim, load_s, per_clip))
        if clip_score:
            from models.tt_dit.tests.dataset_eval.clip_encoder import CLIPEncoder

            encoder, load_s = _timed(CLIPEncoder)  # CPU only: CLIPEncoder takes no device yet
            per_clip = []
            for seed, video in zip(seeds, clips):
                score, compute_s = _timed(_clip_score, encoder, video, prompt.text)
                per_clip.append({"seed": seed, "score": score, "compute_s": compute_s})
                print(f"  {tag}p{index} s{seed} {CLIP_SCORE:24} {score:.4f}  {compute_s:7.2f}s", flush=True)
            results.append(_summary(bundle, index, prompt, CLIP_SCORE, load_s, per_clip))
    return results


def time_bundle_scorer(bundle, *, scorer, dimensions=None, clip_score=True, warmup=False):
    """As ``time_bundle``, for a persistent ``vbench_tt`` scorer: load once, then time each clip."""
    manifest = read_manifest(bundle)
    results = []
    for index, prompt in enumerate(manifest.prompts):
        dims = list(dimensions or prompt.thresholds) + ([CLIP_SCORE] if clip_score else [])
        seeds = manifest.seeds[:1] if warmup else manifest.seeds
        tag = "warm-up " if warmup else ""
        per_dim = {dim: [] for dim in dims}
        for seed in seeds:
            video = clip_path(bundle, index, seed).resolve()
            for dim in dims:
                scorer.timings.clear()
                score = scorer.score(video, prompt=prompt.text, dimensions=[dim])[dim]
                compute_s = scorer.timings[dim]
                per_dim[dim].append({"seed": seed, "score": score, "compute_s": compute_s})
                print(f"  {tag}p{index} s{seed} {dim:24} {score:.4f}  {compute_s:7.2f}s", flush=True)
        from models.tt_dit.vbench_tt.scorer import METRIC_MODELS

        for dim in dims:
            load_s = sum(scorer.models.load_s.get(name, 0.0) for name in METRIC_MODELS[dim])
            results.append(_summary(bundle, index, prompt, dim, load_s, per_dim[dim]))
    return results


def _summary(bundle, index, prompt, dim, load_s, per_clip):
    computes = [c["compute_s"] for c in per_clip]
    scores = [c["score"] for c in per_clip]
    return {
        "bundle": str(bundle),
        "prompt_index": index,
        "prompt": prompt.text,
        "metric": dim,
        "threshold": prompt.thresholds.get(dim),
        "score_mean": statistics.mean(scores),
        "load_s": load_s,
        "compute_s_mean": statistics.mean(computes),
        "compute_s_min": min(computes),
        "compute_s_max": max(computes),
        "total_s": (load_s or 0.0) + sum(computes),
        "clips": per_clip,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", action="append", required=True, help="VBench bundle dir (repeatable)")
    parser.add_argument("--device", default="cpu", help="torch device for --backend vbench")
    parser.add_argument("--backend", choices=["vbench", "cpu", "tt"], default="vbench")
    parser.add_argument("--dimensions", nargs="*", help="override the manifest's metrics")
    parser.add_argument("--threads", type=int, help="torch threads (default: half the CPUs, as score_vbench)")
    parser.add_argument("--no-clip-score", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    import typing

    import torch
    from vbench import VBench

    from models.tt_dit.utils.torch_threads import half_of_affinity_mask

    torch.serialization.add_safe_globals([typing.OrderedDict])  # as score_vbench: VBench 0.1.5 checkpoints
    threads = args.threads or half_of_affinity_mask()
    torch.set_num_threads(threads)
    bundles = [Path(b).resolve() for b in args.bundle]
    clip_score = not args.no_clip_score

    results = []
    if args.backend != "vbench":
        from models.tt_dit.vbench_tt.scorer import METRICS, get_scorer

        scorer = get_scorer(args.backend)
        metrics = set(args.dimensions or [m for b in bundles for p in read_manifest(b).prompts for m in p.thresholds])
        scorer.load([m for m in METRICS if m in metrics or (m == CLIP_SCORE and clip_score)])
        kwargs = dict(scorer=scorer, dimensions=args.dimensions, clip_score=clip_score)
        print("warm-up (untimed): one clip per metric", flush=True)
        for bundle in bundles:
            time_bundle_scorer(bundle, warmup=True, **kwargs)
        for bundle in bundles:
            print(f"bundle {bundle}", flush=True)
            results += time_bundle_scorer(bundle, **kwargs)
    else:
        with tempfile.TemporaryDirectory() as workdir:
            bench = VBench(device=args.device, full_info_dir="", output_path=workdir)
            kwargs = dict(device=args.device, dimensions=args.dimensions, clip_score=clip_score, vbench_obj=bench)
            print("warm-up (untimed): one clip per metric", flush=True)
            for bundle in bundles:
                time_bundle(bundle, warmup=True, **kwargs)
            for bundle in bundles:
                print(f"bundle {bundle}", flush=True)
                results += time_bundle(bundle, **kwargs)

    print(
        f"\nbackend={args.backend} device={args.device} torch_threads={threads} host={platform.node()} cpus={os.cpu_count()}"
    )
    header = f"{'bundle':12} {'metric':24} {'score':>7} {'floor':>6} {'load s':>7} {'s/clip':>8} {'min':>7} {'max':>7} {'total s':>8}"
    print(header + "\n" + "-" * len(header))
    for r in results:
        floor = f"{r['threshold']:.2f}" if r["threshold"] is not None else "-"
        load = f"{r['load_s']:.2f}" if r["load_s"] is not None else "in s/clip"
        print(
            f"{Path(r['bundle']).name[:12]:12} {r['metric']:24} {r['score_mean']:7.4f} {floor:>6} "
            f"{load:>7} {r['compute_s_mean']:8.2f} {r['compute_s_min']:7.2f} {r['compute_s_max']:7.2f} {r['total_s']:8.2f}"
        )
    if args.out:
        env = {
            "backend": args.backend,
            "device": args.device,
            "torch_threads": threads,
            "torch": torch.__version__,
            "host": platform.node(),
        }
        args.out.write_text(json.dumps({"env": env, "results": results}, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
