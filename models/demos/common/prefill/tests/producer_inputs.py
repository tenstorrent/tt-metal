# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Drive the Blaze producer in memory from an actual manifest or a test configuration."""

import math
import os
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from models.demos.common.prefill.prefill_chunk import PrefillChunk, decode_forward_metadata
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


def mixed_continuation(size):
    """Two chunks for one slot, a new user and room for an inactive fourth lane."""
    return [PrefillChunk(1, 0, size), PrefillChunk(1, size, size + 32), PrefillChunk(2, 0, 7)]


def checked_payload(pushes, tokens, width):
    """Check the token payload and decode the exact H2D bytes for both single and packed forwards."""
    rows, mtp, raw = producer._forward_payload(pushes, tokens.__getitem__)
    sp, size = producer.SP_FACTOR, producer.CHUNK_SIZE
    assert mtp is None and rows.shape == (sp, 1, width * size // sp)
    assert rows.dtype == np.uint32 and rows.nbytes == width * size * 4
    assert len(raw) == (12 if width == 1 else (2 + 3 * width) * 4)
    chunks = decode_forward_metadata(np.frombuffer(raw, dtype="<i4").tolist(), width)
    assert sorted((c.slot_id, c.actual_start, c.actual_end) for c in chunks if not c.is_empty) == sorted(
        (p.slot_id, p.actual_start, p.actual_end) for p in pushes
    )
    return chunks, rows, raw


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
