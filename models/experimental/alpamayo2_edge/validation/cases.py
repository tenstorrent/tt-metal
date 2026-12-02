# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""What the official capture holds and where: shared by `capture_official.py` and the tests that replay it."""

import os
from pathlib import Path

import torch

from models.experimental.alpamayo2_edge.validation.manifest import check_file, read_manifest

# Maintainer-provisioned assets, as for the other models under /mnt/MLPerf; `ALPAMAYO_CAPTURE` points elsewhere.
DEFAULT_CAPTURE = Path("/mnt/MLPerf/tt_dnn-models/nvidia/Alpamayo2-Edge/official-capture-20261201")
# SHA256 of the capture's manifest.json, which holds every file's SHA256; a new capture changes it here on purpose.
MANIFEST_SHA256 = "678dd908fd544fc2bd1c95b0c15e9c0db4c364e589d13b3457ccf51af16623fa"
# Set to 1, a missing capture fails the tests that need it instead of skipping them.
REQUIRE_ENV = "ALPAMAYO_REQUIRE_DEVICE_TESTS"

# Weight sets and depths captured: the checkpoint and seeded random weights of its shapes, at full depth and at the
# one layer `ALPAMAYO_NUM_LAYERS=1` builds.
WEIGHTS = ("checkpoint", "random")
DEPTHS = (None, 1)
# Seeds `make_random_checkpoint`'s weights.
RANDOM_SEED = 0

# Camera aspect ratios of the vision goldens. SAMPLE_ASPECT's sample is the input of every other golden and of the
# demo's `--synthetic` run.
ASPECTS = {"16x9": (1080, 1920), "4x3": (1080, 1440)}
SAMPLE_ASPECT = "16x9"
# Seeds `synthetic_sample`'s noise frames, at every aspect.
SAMPLE_SEED = 0
# Seeds the official `predict` (CoT sampling and the flow's start noise) and the block-test inputs.
SEED = 0
# Samples of the teacher-forced run: the two-sample e2e test checks both, every other test sample 0.
FORCED_SAMPLES = 2
# Bring-up floor of every PCC gate in the tests; the capture checks its flow-sensitivity claim against it too.
PCC = 0.99
# Relative per-step velocity noise of the flow-sensitivity run, which the capture checks and does not store.
FLOW_NOISE = 0.004
# Two images whose vision windows are not tile-aligned: a 20x36 grid and a 14x26 grid.
BLOCK_CU_SEQLENS = (0, 720, 1084)
# The Euler step whose flow time the in-proj golden takes.
IN_PROJ_STEP = 3

# Files shared by every variant, and each variant's files.
INPUTS = "inputs.pt"
PROCESSORS = "processors.pt"
VISION = "vision.pt"
BLOCKS = "blocks.pt"
FORCED = "forced.pt"
# Free-running sampling reaches the anchor only on the trained checkpoint at full depth.
SAMPLED = "sampled.pt"


def capture_root() -> Path:
    return Path(os.environ.get("ALPAMAYO_CAPTURE") or DEFAULT_CAPTURE)


def variant(weights: str, layers: int | None) -> str:
    """The subdirectory of one weight set and depth, e.g. `checkpoint-full` or `random-1-layer`."""
    return f"{weights}-{'full' if layers is None else f'{layers}-layer'}"


def load_pinned(root: Path, name: str):
    """`root/name` of the capture, after checking that `root` holds the pinned capture and the file is unchanged.

    Raises:
        ValueError: `root` holds another capture, or the file differs from its manifest entry.
    """
    return torch.load(check_file(root, read_manifest(root, MANIFEST_SHA256), name), weights_only=True)
