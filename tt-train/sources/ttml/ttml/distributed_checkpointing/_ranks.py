# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The ranks of the current context that take part in a collective checkpoint operation: this process's rank and world
rank, and the group a ``ranks=`` list names. ``_coordinator`` forms the group's communicator from them, and
``_train_state`` numbers per-rank state by the position in that group."""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set as AbstractSet

import ttnn

from ttml.common.utils import validate_int_arg


def context_rank_and_size() -> tuple[int, int]:
    """This process's rank in its current context and the context's size; ``(0, 1)`` without a distributed context."""
    if not ttnn.distributed_context_is_initialized():
        return 0, 1
    return int(ttnn.distributed_context_get_rank()), int(ttnn.distributed_context_get_size())


def this_world_rank() -> int:
    """This process's rank in the MPI world; 0 when no distributed context is initialized."""
    if ttnn.distributed_context_is_initialized():
        return int(ttnn.distributed_context_world_rank())
    return 0


def this_group(ranks: Sequence[int] | None) -> tuple[tuple[int, ...], int, int]:
    """``(members, rank, size)``: this process's group in its current context, as ``group_members`` checks ``ranks``
    into it, this process's rank in the context and the context's size."""
    rank, size = context_rank_and_size()
    return group_members(ranks, rank, size), rank, size


def group_members(ranks: Sequence[int] | None, rank: int, size: int) -> tuple[int, ...]:
    """The ranks of the current context (``rank`` of ``size``) that form this process's group: every rank when
    ``ranks`` is ``None``, else ``ranks``, checked: this rank among them, sorted and without duplicates, and all ranks
    of the context. Raises a ``TypeError`` or ``ValueError`` without sending any message."""
    if ranks is None:
        return tuple(range(size))
    if isinstance(ranks, (str, bytes, bytearray, memoryview, Mapping, AbstractSet)):
        raise TypeError(f"ranks must be a list of ranks, not {type(ranks).__name__}")
    if not isinstance(ranks, Sequence):
        raise TypeError(f"ranks must be a list of int ranks, got {ranks!r}")
    try:
        members = tuple(validate_int_arg(r, "rank") for r in ranks)
    except TypeError:
        raise TypeError(f"ranks must be a list of int ranks, got {ranks!r}") from None
    if not members:
        raise ValueError("ranks is empty; it lists the ranks that take part, this one among them")
    if any(b <= a for a, b in zip(members, members[1:])):
        raise ValueError(f"ranks must be sorted and without duplicates, got {list(members)}")
    if members[0] < 0 or members[-1] >= size:
        raise ValueError(f"ranks {list(members)} are not all ranks of the current context, 0 to {size - 1}")
    if rank not in members:
        raise ValueError(f"rank {rank} is not in ranks {list(members)}: only the listed ranks call it")
    return members
