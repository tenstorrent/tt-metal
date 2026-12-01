# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Prepares one driving sample for the TT demo with the official package: camera frames, a navigation instruction
and the ego history -> the `ModelInputs` file `demo/demo.py --inputs` takes.

Runs in the reference environment (`requirements-reference.txt`, Python 3.12), never in tt-metal's:

    python -m models.experimental.alpamayo2_edge.validation.prepare_inputs \\
        --frames DIR --nav "Turn left at the intersection." --out inputs.pt

Frames are `DIR/cam{id}_{t_ms}.png` files, RGB, all of one size. The driving profile takes 3 frames from cameras 0,
2, 3 and 5 and 5 frames from cameras 1 and 6 (22 in all); the official `chat_template.CAMERA_DISPLAY_NAMES` names
each camera's position on the car. Only the capture times relative to the latest frame enter the prompt, so `t_ms`
may use any epoch. The ego history defaults to driving straight at `--speed`; `--ego-history` takes an `.npz` with
`xyz` [20, 3] and `rot` [20, 3, 3], 0.1 s apart (the action space's `dt`), in the ego frame at the latest time.
"""

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers.initialization import no_init_weights

from alpamayo2_edge.models.alpamayo2_edge import Alpamayo2Edge
from models.experimental.alpamayo2_edge.common.config import load_config, resolve_model_dir
from models.experimental.alpamayo2_edge.common.inputs import (
    CAMERA_FRAME_COUNTS,
    HISTORY_STEPS,
    inputs_from,
    save_inputs,
    straight_history,
)
from models.experimental.alpamayo2_edge.validation.capture_official import official_config, official_inputs

_FRAME_NAME = re.compile(r"cam(\d+)_(-?\d+)\.png")


def read_frames(directory: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[N, 1, 3, H, W] uint8 frames, camera ids [N] and capture times in microseconds [N] of every
    `cam{id}_{t_ms}.png` in `directory`.

    Other files are skipped with a warning. The per-camera frame counts are checked before any image is decoded.
    """
    paths, cameras, timestamps_us = [], [], []
    for path in sorted(directory.iterdir()):
        match = _FRAME_NAME.fullmatch(path.name)
        if match is None:
            print(f"warning: skipping {path.name}, not a cam{{id}}_{{t_ms}}.png frame", file=sys.stderr)
            continue
        paths.append(path)
        cameras.append(int(match[1]))
        timestamps_us.append(int(match[2]) * 1000)
    counts = dict(sorted(Counter(cameras).items()))
    if counts != CAMERA_FRAME_COUNTS:
        raise SystemExit(f"{directory} must hold frames per camera {CAMERA_FRAME_COUNTS}, found {counts}")
    frames = []
    for path in paths:
        with Image.open(path) as image:
            frames.append(torch.tensor(np.asarray(image.convert("RGB"))).permute(2, 0, 1))
    if len({frame.shape for frame in frames}) != 1:
        raise SystemExit(f"the frames in {directory} must all have one size")
    return (
        torch.stack(frames)[:, None].contiguous(),
        torch.tensor(cameras, dtype=torch.int64),
        torch.tensor(timestamps_us, dtype=torch.int64),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--frames", type=Path, required=True, help="directory of cam{id}_{t_ms}.png frames")
    parser.add_argument("--nav", required=True, help='navigation instruction, e.g. "Continue straight."')
    parser.add_argument("--speed", type=float, default=10.0, help="m/s of the default straight ego history")
    parser.add_argument("--ego-history", type=Path, help=".npz with xyz [20, 3] and rot [20, 3, 3]")
    parser.add_argument("--out", type=Path, required=True, help="the ModelInputs file to write")
    args = parser.parse_args(argv)
    if args.ego_history is not None and args.speed != parser.get_default("speed"):
        parser.error("--ego-history brings its own speed; drop --speed")

    model_dir = resolve_model_dir()
    cfg = load_config(model_dir)
    if args.ego_history is None:
        xyz, rot = straight_history(args.speed, cfg.action.dt)
    else:
        history = np.load(args.ego_history)
        for key, shape in (("xyz", (HISTORY_STEPS, 3)), ("rot", (HISTORY_STEPS, 3, 3))):
            if history[key].shape != shape:
                parser.error(f"--ego-history {key} must be {list(shape)}, got {list(history[key].shape)}")
        xyz = torch.as_tensor(history["xyz"], dtype=torch.float32)
        rot = torch.as_tensor(history["rot"], dtype=torch.float32)
    images, cameras, timestamps_us = read_frames(args.frames)
    sample = {
        "image_frames": images,
        "camera_indices": cameras,
        "absolute_timestamps": timestamps_us,
        "ego_history_xyz": xyz[None],
        "ego_history_rot": rot[None],
        "nav_text": [args.nav],
    }

    # The preparation reads only the tokenizers and the config, so the weights are left uninitialized.
    with no_init_weights():
        model = Alpamayo2Edge(official_config(model_dir, None))
    _, fields = official_inputs(model, sample)
    inputs = inputs_from(fields)
    save_inputs(inputs, args.out)
    print(f"{images.shape[0]} frames, prompt of {inputs.input_ids.shape[1]} tokens -> {args.out}")


if __name__ == "__main__":
    main()
