# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device memory for log lines: the DRAM a mesh has allocated per chip (the prefix-cache pool, the warm-up, the
decode trace capture log it)."""

import ttnn


def dram_per_chip(mesh):
    """(allocated, total, largest free block) bytes of DRAM per chip (the mesh allocates in lockstep, so every chip
    holds the same), or None where the device does not report it."""
    if mesh is None:
        return None
    try:
        v = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
        return (
            v.num_banks * v.total_bytes_allocated_per_bank,
            v.num_banks * v.total_bytes_per_bank,
            v.num_banks * v.largest_contiguous_bytes_free_per_bank,
        )
    except Exception:  # noqa: BLE001 - a log line only
        return None


def dram_line(mesh):
    """'DRAM a of t MiB allocated per chip, largest free block f MiB', or '' where the device does not report it."""
    d = dram_per_chip(mesh)
    if d is None:
        return ""
    allocated, total, free = (x / 2**20 for x in d)
    return f"DRAM {allocated:.0f} of {total:.0f} MiB allocated per chip, largest free block {free:.0f} MiB"


def _tensor_bytes(t):
    """Device bytes of a ttnn tensor's buffer (all banks of one chip), or 0 when it is not an allocated device tensor."""
    try:
        if t.storage_type() != ttnn.StorageType.DEVICE or not t.is_allocated():
            return 0
        return int(t.buffer_num_pages()) * int(t.buffer_aligned_page_size())
    except Exception:  # noqa: BLE001 - a diagnostic: a tensor it cannot size counts 0
        return 0


def device_tensor_census(root, package="models.demos.qwen38_flash_next", max_depth=8):
    """{attribute path: device bytes per chip} of every allocated device tensor reachable from root through this
    package's objects' attributes, and dicts / lists / tuples (QWEN38_DRAM_CENSUS, tt/run_config.py: to name what
    a prefill leaves allocated). A tensor reachable twice counts once, under the first path found."""
    out, seen = {}, set()
    stack = [("model", root, 0)]
    while stack:
        path, obj, depth = stack.pop()
        if id(obj) in seen or depth > max_depth:
            continue
        seen.add(id(obj))
        if isinstance(obj, ttnn.Tensor):
            size = _tensor_bytes(obj)
            if size:
                out[path] = size
            continue
        if isinstance(obj, dict):
            items = [(f"{path}[{k!r}]"[:200], v) for k, v in list(obj.items())]
        elif isinstance(obj, (list, tuple)):
            items = [(f"{path}[{i}]", v) for i, v in enumerate(obj)]
        elif type(obj).__module__.startswith(package) and hasattr(obj, "__dict__"):
            items = [(f"{path}.{k}", v) for k, v in list(vars(obj).items())]
        else:
            continue
        stack.extend((p, v, depth + 1) for p, v in items)
    return out


def census_groups(census):
    """{path with list indices and dict keys folded: bytes}: layers[3].attention.x and layers[7].attention.x add up
    under layers[*].attention.x."""
    import re

    groups = {}
    for path, size in census.items():
        key = re.sub(r"\[[^\]]*\]", "[*]", path)
        groups[key] = groups.get(key, 0) + size
    return groups


def census_diff_line(before, after, top=12):
    """The largest changes between two census_groups, as one log line."""
    keys = set(before) | set(after)
    deltas = sorted(((after.get(k, 0) - before.get(k, 0), k) for k in keys), key=lambda d: -abs(d[0]))
    parts = [f"{k} {d / 2**20:+.1f} MiB" for d, k in deltas[:top] if d]
    total = (sum(after.values()) - sum(before.values())) / 2**20
    return f"tracked {sum(after.values()) / 2**20:.0f} MiB ({total:+.1f}); " + ("; ".join(parts) or "no change")
