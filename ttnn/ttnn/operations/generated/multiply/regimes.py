# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The regimes multiply can run and the one it picks for a call.

A regime is one way of dealing the output's tiles to the clusters and of moving them (the program builder,
multiply_program_artifacts.py, describes each and builds its program):

    FlatStream       b of a's shape, interleaved: every page is streamed through the clusters' rings.
    RowBcastStrips   b of size 1 along H, interleaved: column strips, b's tiles read once per block.
    ShardedLocal     both operands width-sharded in L1: each cluster computes its resident shard in place.
    BankLocal        every operand interleaved in L1 and its page p the output's page p: each cluster computes
                     the pages of its own L1 bank in place.

`pick` is the one selection function: the program builder calls it for every call (make_plan, through
select_regime).
"""

from __future__ import annotations

# The order in which the selection tries the regimes whose predicates hold: by the work each incurs on a call
# both can take. BankLocal and ShardedLocal move no byte (the rings are the tensors' own L1); FlatStream and
# RowBcastStrips copy every page between the tensors' banks and the clusters' rings, on the same clusters and
# NEOs. Only BankLocal's predicate overlaps another's (FlatStream's or RowBcastStrips' in L1).
RANK = ("BankLocal", "ShardedLocal", "FlatStream", "RowBcastStrips")


def takes(split: str, broadcast: str, sharding: str, local_pages: bool = False) -> bool:
    """Whether the regime `split` can take a call: its predicate on the call's `broadcast` and `sharding`
    properties; BankLocal's on the tensors too (`local_pages`: every operand interleaved in L1, its page p the
    output's page p, the banks on compute clusters; multiply_program_artifacts.bank_local_reason says which
    fails). FlatStream, RowBcastStrips and ShardedLocal are disjoint; BankLocal overlaps the first two in L1."""
    if split == "BankLocal":
        return bool(local_pages) and sharding == "interleaved" and broadcast in ("none", "over_h")
    if split == "FlatStream":
        return sharding == "interleaved" and broadcast == "none"
    if split == "RowBcastStrips":
        return sharding == "interleaved" and broadcast == "over_h"
    if split == "ShardedLocal":
        return sharding == "width" and broadcast in ("none", "over_h")
    raise ValueError(f"multiply: unknown split {split!r}; the op has {sorted(RANK)}")


def select(broadcast: str, sharding: str, local_pages: bool = False) -> str:
    """The first regime in RANK whose predicate holds, i.e. the one that incurs the least work on the call (a
    regime that moves no byte before one that copies every page)."""
    for name in RANK:
        if takes(name, broadcast, sharding, local_pages):
            return name
    raise NotImplementedError(f"multiply: no regime for sharding={sharding!r}, broadcast={broadcast!r}")


def pick(broadcast: str, sharding: str, split: str | None = None, local_pages: bool = False) -> str:
    """The regime of a call: `split` where the caller names one, else the selection. A named regime whose
    predicate does not hold raises ValueError: nothing falls back silently."""
    if not split:
        return select(broadcast, sharding, local_pages)
    if not takes(split, broadcast, sharding, local_pages):
        raise ValueError(
            f"multiply: split {split!r} cannot take this call (sharding={sharding!r}, broadcast={broadcast!r}): "
            f"its predicate does not hold"
        )
    return split
