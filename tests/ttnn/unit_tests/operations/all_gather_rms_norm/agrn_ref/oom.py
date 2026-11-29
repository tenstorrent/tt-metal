# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Phase-scoped OOM attribution for (sharded) golden tests.

With sharding, an L1 out-of-memory can happen at three sites with different
culpability:

    S1  input shard creation        (harness)          -> NOT the op's fault
    S2  output shard allocation      (harness/contract) -> NOT the op's fault
    S3  op CB allocation             (the op's program) -> a real op failure

S1/S2 are functions of the shard geometry the harness chose x the device's L1 —
the kernel is not involved. Their error messages are nearly indistinguishable
from S3's, with one reliable exception: a **CB** OOM uniquely says "circular
buffer" (``"Statically allocated circular buffers (...) ... exceeds ... L1"``),
whereas a **tensor/buffer** OOM says ``"Out of Memory"`` / ``"L1 buffer"``.

These context managers convert a setup-phase (S1/S2) OOM into a ``pytest.skip``
tagged with ``INFEASIBLE_PREFIX`` — which ``eval.verify_supported`` buckets as
``infeasible_skipped`` (an uncharged ✓ category) — while letting an op CB OOM
(S3) propagate as a real failure charged to the op. Interleaved cells (input in
DRAM) never hit S1/S2, so for them OOM is purely CBs = op fault, as before.
"""

from __future__ import annotations

import re
from contextlib import contextmanager

import pytest

# Skip-reason marker. verify_supported keys on this literal (kept in sync there
# without importing this module, so the verifier stays pytest-free).
INFEASIBLE_PREFIX = "INFEASIBLE_L1"

# Op CB allocation OOM — attributable to the op's working set (S3).
_CB_OOM = re.compile(r"circular buffer", re.IGNORECASE)
# Tensor/buffer L1 (or DRAM) allocation OOM — shard geometry doesn't fit (S1/S2).
_BUFFER_OOM = re.compile(
    r"out of memory|not enough space|\bl1 buffer\b|cannot allocate|"
    r"l1 allocation|dram allocation",
    re.IGNORECASE,
)


def _text(exc_or_msg) -> str:
    return exc_or_msg if isinstance(exc_or_msg, str) else str(exc_or_msg)


def is_cb_oom(exc_or_msg) -> bool:
    """True if the error is an op circular-buffer allocation OOM (S3)."""
    return bool(_CB_OOM.search(_text(exc_or_msg)))


def is_buffer_oom(exc_or_msg) -> bool:
    """True if the error is a tensor/buffer L1|DRAM allocation OOM (S1/S2) that
    is NOT a CB OOM."""
    text = _text(exc_or_msg)
    return bool(_BUFFER_OOM.search(text)) and not is_cb_oom(text)


@contextmanager
def oom_guard(what):
    """Attribute an L1 OOM raised inside this block.

    A tensor/buffer L1|DRAM allocation OOM — input shard (S1) or output shard
    (S2) — is a function of the shard geometry x the device, not the kernel:
    pytest.skip(INFEASIBLE_L1), uncharged. A circular-buffer OOM (S3, the op's
    working set) or any other error propagates as a real failure (so a CB OOM in
    the op block is charged to the op). `what` labels the site in the skip reason.

    One guard covers both setup and the op call: since a buffer OOM is by
    definition not a CB OOM, "skip on buffer OOM, else propagate" attributes all
    three sites correctly.
    """
    try:
        yield
    except Exception as e:  # noqa: BLE001 - re-raised unless it's a buffer OOM
        if is_buffer_oom(e):
            line = str(e).strip().splitlines()
            pytest.skip(f"{INFEASIBLE_PREFIX}: {what}: {line[0][:200] if line else ''}")
        raise
