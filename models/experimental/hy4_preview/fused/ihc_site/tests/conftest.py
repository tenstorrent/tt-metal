# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run the site's cases smallest first (RULES.md "Running"): the SFPU probe, the 256-wide cases on 1 and 2 cores,
the Hy4 width on 2, 8 and 16 cores, the layer chain, and the latency cases last. With -x a kernel that is wrong on
a small case never reaches a large one."""


def _size(item) -> int:
    name = item.name
    if name.startswith("test_probe"):
        return 0
    if name.startswith("test_latency"):
        return 9
    if name.startswith("test_layers"):
        return 8
    if "C256-K1" in name:
        return 1
    if "C256" in name:
        return 2
    for rank, tag in ((3, "-K2"), (4, "-K8"), (5, "-K16")):
        if tag + "-" in name or name.endswith(tag + "]"):
            return rank
    return 6


def pytest_collection_modifyitems(config, items):
    mine = [i for i, item in enumerate(items) if "ihc_site/tests" in str(item.fspath)]
    ordered = sorted((items[i] for i in mine), key=_size)
    for slot, item in zip(mine, ordered):
        items[slot] = item
