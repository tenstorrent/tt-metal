# SPDX-License-Identifier: Apache-2.0
"""Buffers with disjoint lifetimes across fused decode programs."""


def reserve_mixed(boundary, shortcut_pages):
    # Each row worker has one shard. The mixer addresses all 16 pages
    # of the leader's shard. MoE addresses the first 10 pages on each
    # row. No mixer uses expert activations and no expert uses a mixer
    # output buffer. Ahead reads carry only weights in b.projection.
    if boundary.capacity != 16 or shortcut_pages not in (3, 6, 9):
        raise ValueError("Expected 16 row workers and a supported shortcut layout")
    if boundary._extra or hasattr(boundary, "mixed"):
        raise ValueError("Reserve scratch before binding any layer")
    boundary.mixed = boundary.alloc(16)
    boundary._extra["acts", 10] = boundary.mixed
    # The index workers address three pages per row. Batch-one attention
    # retains its own normalized input, in a separate flat allocation.
    boundary._extra["index_norm", 3] = boundary.scratch("shortcut", shortcut_pages)
