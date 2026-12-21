# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge on one Blackhole P100: prepared driving inputs -> reasoning and 64 waypoints.

The official package prepares the inputs (prompt, image patches, history tokens, M-RoPE positions) from camera
frames, a navigation instruction and the ego history, in the capture environment: `validation/prepare_inputs.py`
writes the file `--inputs` takes. `--synthetic` runs the tests' input instead, the official capture's preparation of
22 seeded uniform-noise frames, a straight 10 m/s history and "Continue straight.", as a smoke run that needs no
images.

The latency is a stream's: the inputs' prompt at successive 10 Hz ticks (`stream_tick`), each with a key per frame, so
the frame store keeps the frames seen before and, past the first tick, a tick encodes one new frame per camera, 6 of
the 22.
The ticks' frames are random pixels at the inputs' scale; the prediction shown is the inputs' own, every frame
encoded.

    python models/experimental/alpamayo2_edge/demo/demo.py --inputs inputs.pt
    python models/experimental/alpamayo2_edge/demo/demo.py --synthetic
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from tokenizers import Tokenizer

import ttnn
from models.experimental.alpamayo2_edge.common.config import load_config, resolve_model_dir
from models.experimental.alpamayo2_edge.common.inputs import inputs_from, load_inputs
from models.experimental.alpamayo2_edge.tt.model import Alpamayo2EdgeTT
from models.experimental.alpamayo2_edge.tt.model_config import TRACE_REGION_SIZE
from models.experimental.alpamayo2_edge.validation import cases
from models.experimental.alpamayo2_edge.validation.samples import CAMERA_FRAME_COUNTS, CAPTURE_PERIOD_US, stream_tick

# The first tick encodes every frame, compiles every program and captures the decode step's trace. The second
# compiles the prefill for one new frame per camera and the third captures its trace and the flow's. Later ticks
# replay all three.
WARMUP_TICKS = 3


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--inputs", type=Path, help="ModelInputs file from validation/prepare_inputs.py")
    source.add_argument("--synthetic", action="store_true", help="the official capture's uniform-noise sample")
    parser.add_argument("--seed", type=int, default=0, help="seeds the CoT sampling and the flow noise")
    parser.add_argument("--runs", type=int, default=3, help="timed stream ticks after the untimed warmup ticks")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    cfg = load_config(resolve_model_dir())
    if args.synthetic:
        root = cases.capture_root()
        if root is None or not (root / cases.INPUTS).is_file():
            parser.error(f"--synthetic reads the official capture's inputs; set {cases.CAPTURE_ENV} to the capture")
        inputs = inputs_from(cases.load_pinned(root, cases.INPUTS)[cases.SAMPLE_ASPECT])
    else:
        inputs = load_inputs(args.inputs)
    print(f"{inputs.image_grid_thw.shape[0]} frames, prompt of {inputs.input_ids.shape[1]} tokens", flush=True)

    device = ttnn.open_device(device_id=0, trace_region_size=TRACE_REGION_SIZE)
    try:
        with Alpamayo2EdgeTT.from_pretrained(device, cfg) as model:
            latencies = []
            for tick in range(WARMUP_TICKS + args.runs):
                tick_inputs, keys = stream_tick(inputs, tick * CAPTURE_PERIOD_US, model.stored_frame_keys())
                start = time.perf_counter()
                model.infer(tick_inputs, seed=args.seed, frame_keys=keys)
                ttnn.synchronize_device(device)
                if tick >= WARMUP_TICKS:
                    latencies.append(time.perf_counter() - start)
            prediction = model.infer(inputs, seed=args.seed)
        mean = statistics.mean(latencies)
        print(
            f"Stream latency over {args.runs} warm ticks, {len(CAMERA_FRAME_COUNTS)} new frames each: "
            f"mean {mean * 1e3:.1f} ms, p50 {statistics.median(latencies) * 1e3:.1f} ms ({1 / mean:.2f} FPS)",
            flush=True,
        )
    finally:
        ttnn.close_device(device)

    tokenizer = Tokenizer.from_file(str(cfg.model_dir / "tokenizer.json"))
    print("Chain of causation:")
    print(tokenizer.decode(prediction.cot_tokens[0].tolist(), skip_special_tokens=False))
    print(f"Future waypoints (x, y, z in meters, ego frame at the latest time, {cfg.action.dt} s apart):")
    for i, (x, y, z) in enumerate(prediction.xyz[0].tolist()):
        print(f"{i:2d}: {x:9.3f} {y:9.3f} {z:9.3f}")


if __name__ == "__main__":
    main()
