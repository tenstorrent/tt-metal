# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge on one Blackhole P100: prepared driving inputs -> reasoning and 64 waypoints.

The official package prepares the inputs (prompt, image patches, history tokens, M-RoPE positions) from camera
frames, a navigation instruction and the ego history, in the reference environment: `validation/prepare_inputs.py`
writes the file `--inputs` takes. `--synthetic` runs the tests' input instead, the official capture's preparation of
22 seeded uniform-noise frames, a straight 10 m/s history and "Continue straight.", as a smoke run that needs no
images.

    python models/experimental/alpamayo2_edge/demo/demo.py --inputs inputs.pt
    python models/experimental/alpamayo2_edge/demo/demo.py --synthetic
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

import ttnn
from models.experimental.alpamayo2_edge.common.config import load_config, resolve_model_dir
from models.experimental.alpamayo2_edge.common.inputs import inputs_from, load_inputs
from models.experimental.alpamayo2_edge.tt.model import Alpamayo2EdgeTT
from models.experimental.alpamayo2_edge.validation import cases


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--inputs", type=Path, help="ModelInputs file from validation/prepare_inputs.py")
    source.add_argument("--synthetic", action="store_true", help="the official capture's uniform-noise sample")
    parser.add_argument("--seed", type=int, default=0, help="seeds the CoT sampling and the flow noise")
    parser.add_argument("--runs", type=int, default=3, help="timed runs after the untimed warmup run")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    cfg = load_config(resolve_model_dir())
    if args.synthetic:
        path = cases.capture_root() / cases.INPUTS
        if not path.is_file():
            parser.error(f"--synthetic reads {path}; set ALPAMAYO_CAPTURE to the official capture")
        inputs = inputs_from(torch.load(path, weights_only=True)["16x9"])
    else:
        inputs = load_inputs(args.inputs)
    print(f"{inputs.image_grid_thw.shape[0]} frames, prompt of {inputs.input_ids.shape[1]} tokens", flush=True)

    mesh_device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    try:
        model = Alpamayo2EdgeTT.from_pretrained(mesh_device, cfg)
        # The warmup run compiles the programs and fills the program cache, outside the measurement. Every run
        # takes the same input and seed; the last one's prediction is shown.
        model.infer(inputs, seed=args.seed)
        ttnn.synchronize_device(mesh_device)
        latencies = []
        for _ in range(args.runs):
            start = time.perf_counter()
            prediction = model.infer(inputs, seed=args.seed)
            ttnn.synchronize_device(mesh_device)
            latencies.append(time.perf_counter() - start)
        mean = statistics.mean(latencies)
        print(
            f"Latency over {args.runs} warm runs: mean {mean * 1e3:.1f} ms, "
            f"p50 {statistics.median(latencies) * 1e3:.1f} ms ({1 / mean:.2f} FPS)",
            flush=True,
        )
    finally:
        ttnn.close_mesh_device(mesh_device)

    tokenizer = Tokenizer.from_file(str(cfg.model_dir / "tokenizer.json"))
    print("Chain of causation:")
    print(tokenizer.decode(prediction.cot_tokens[0].tolist(), skip_special_tokens=False))
    print(f"Future waypoints (x, y, z in meters, ego frame at the latest time, {cfg.action.dt} s apart):")
    for i, (x, y, z) in enumerate(prediction.xyz[0].tolist()):
        print(f"{i:2d}: {x:9.3f} {y:9.3f} {z:9.3f}")


if __name__ == "__main__":
    main()
