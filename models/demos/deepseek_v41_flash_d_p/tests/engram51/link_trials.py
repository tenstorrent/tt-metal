# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Change the port binding or worker placement without editing the device kernels."""

NORTH = "Y-"


def layout(groups, ch, name):
    """Each plane is a parallel link in the same physical direction."""
    ports, _, lists = groups
    ports = list(ports)
    lists = [list(ds) for ds in lists]
    row, col = ch
    assert len(ports) == 8
    a, b = [ports.index((NORTH, i)) for i in (0, 1)]
    mode, _, placement = name.partition(":")
    if mode in ("hot", "stripe", "pair"):
        # Keep all four destinations at the same distance together. In hot
        # and stripe the worker's entire list stays identical across cases.
        ds = lists[a] + lists[b]
        ds.sort(key=lambda d: ((d // 4 - row) % 8, (d % 4 - col) % 4))
        first = (4, 1) if mode == "pair" else (4, 3)
        lists[a] = [d for d in ds if (row - d // 4) % 8 in first]
        lists[b] = [d for d in ds if (row - d // 4) % 8 not in first]
        assert len(lists[a]) == len(lists[b]) == 8
        if mode == "stripe" and row % 2:
            ports[a], ports[b] = ports[b], ports[a]
    elif mode == "reverse":
        for ds in lists:
            ds.reverse()
    elif mode == "stagger":
        for ds in lists:
            shift = row % len(ds)
            ds[:] = ds[shift:] + ds[:shift]
    else:
        assert mode == "base"
    if placement == "flip":
        ports[a], ports[b] = ports[b], ports[a]
    elif placement in ("mirror", "rotate"):
        p = list(reversed(range(8))) if placement == "mirror" else [(i + 4) % 8 for i in range(8)]
        ports = [ports[i] for i in p]
        lists = [lists[i] for i in p]
    else:
        assert not placement
    assert sorted(d for ds in lists for d in ds) == list(range(32))
    owner = [0] * 32
    for k, ds in enumerate(lists):
        for d in ds:
            owner[d] = k
    return ports, owner, lists


def install(patch, name, emit):
    from .probe import ed

    original = ed.EngramLookup._sender_groups

    def select(self, ch):
        assert self.fast and self.links == 2 and all(self.wraps)
        groups = layout(original(self, ch), ch, name)
        for direction in ("X+", "X-", "Y+", "Y-"):
            assert len(set(self.ports[ch][direction]["links"])) == 2
        emit(
            "layout",
            chip=ch,
            ports=groups[0],
            destinations=groups[2],
            links={d: list(map(int, p["links"])) for d, p in self.ports[ch].items()},
        )
        return groups

    patch.setattr(ed.EngramLookup, "_sender_groups", select)
