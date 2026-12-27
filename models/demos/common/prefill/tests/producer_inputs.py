# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Drive the Blaze producer in memory from an actual manifest or a test configuration."""

import math
import os
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

from models.demos.common.prefill.runners import prefill_producer as producer

# One 16-slot wave across tile, owner, chunk and continuation boundaries.
STAGE_LENGTHS = (1, 31, 32, 33, 127, 128, 129, 639, 640, 641, 2559, 2560, 2561, 5119, 5120, 7680)


@contextmanager
def manifest_producer(manifest, **overrides):
    """Use the production manifest in isolation, restoring both the environment and producer globals."""
    try:
        with patch.dict(os.environ):
            for key in tuple(os.environ):
                if key.startswith("PREFILL_"):
                    del os.environ[key]
            os.environ.update(overrides)
            profile = producer._apply_manifest_env(str(manifest))
            producer._load_env_config()
            yield profile["env"]
    finally:
        producer._load_env_config(check_budget=False)


def run(cfg):
    forwards = []

    def push_fn(pushes):
        forwards.append(list(pushes))
        return 0.0

    stats = producer.run_schedule(cfg, push_fn=push_fn, now_fn=lambda: 0.0, sleep_fn=lambda s: None)
    return forwards, stats


def fixed_forwards(lengths):
    """Schedule one real request per slot for both host checks and worker probes."""
    cfg = replace(
        producer._config_from_env(),
        num_users=len(lengths),
        max_requests=len(lengths),
        duration_s=float("inf"),
        p_gap=0,
        p_burst=0,
        multi_turn_prob=0,
        interleave="round_robin",
        slot_lengths=dict(enumerate(lengths)),
    )
    batches, stats = run(cfg)
    chunks = sum(math.ceil(n / producer.CHUNK_SIZE) for n in lengths)
    assert stats.completed == len(lengths) and stats.total_chunks == chunks
    assert stats.total_pushes == len(batches)
    assert [stats.resident[i].real_len for i in range(len(lengths))] == list(lengths)
    return batches
