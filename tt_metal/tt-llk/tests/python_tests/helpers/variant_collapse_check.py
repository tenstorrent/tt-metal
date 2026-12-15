# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``--check-variant-collapse``: every id of one compile group must hash to one variant id.

The producer pass compiles one representative per group of ids that differ only in
``runtime()`` axes, and the consumer looks each id's ELF up by its own variant id. A hashed
input that follows a runtime axis gives the group several ids, so all but the
representative's find no ELF. This mode hashes every id instead of building, groups the ids
by compile key, and reports the groups that split.
"""

from __future__ import annotations

from collections import defaultdict

ENABLED = False

# xdist workers hand their records to the controller under this ``workeroutput`` key.
WORKEROUTPUT_KEY = "llk_variant_collapse"

# [group, node id, variant ids the test hashed], in the order the tests ran.
RECORDS: list[list] = []


def record(group: str, nodeid: str, variant_ids: list[str]) -> None:
    RECORDS.append([group, nodeid, list(variant_ids)])


def export() -> list[list]:
    return list(RECORDS)


def merge(records: list[list] | None) -> None:
    RECORDS.extend(records or [])


def split_groups(records: list[list]) -> dict[str, dict[tuple[str, ...], list[str]]]:
    """The groups whose ids hashed differently: group -> variant ids -> node ids.

    An id that hashed nothing (skipped before it built a config) is left out, so it cannot
    split a group on its own.
    """
    groups: dict[str, dict[tuple[str, ...], list[str]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for group, nodeid, variant_ids in records:
        if variant_ids:
            groups[group][tuple(variant_ids)].append(nodeid)
    return {group: dict(by_ids) for group, by_ids in groups.items() if len(by_ids) > 1}


def format_report(split: dict[str, dict[tuple[str, ...], list[str]]]) -> str:
    lines = [
        f"--check-variant-collapse: {len(split)} compile group(s) hash to more than one "
        "variant id. The producer builds one of them, so the other ids have no ELF. A hashed "
        "input (often a template) follows a runtime() axis: drop it from the hash or make "
        "the axis compile-time."
    ]
    for group, by_ids in sorted(split.items()):
        lines.append(f"  group {group}")
        for variant_ids, nodeids in sorted(by_ids.items()):
            ids = ", ".join(variant_id[:12] for variant_id in variant_ids)
            lines.append(f"    {ids}: {len(nodeids)} id(s), e.g. {nodeids[0]}")
    return "\n".join(lines)
