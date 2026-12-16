# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""A tt-telemetry collector's Prometheus text, read as the series the collector holds.

``GET /metrics`` renders every metric from the collector's state at the time of
the request: ``name{label="value",...} value`` per series, with a HELP line per
family that says its type. A string metric is a ``1`` whose text sits in a
``value`` label appended after the series' own labels.

The text has no paths, so ``collector_path`` rebuilds each series' path from its
labels the way the collector lays paths out. ``Differ`` turns successive bodies
into what changed between them.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

_TYPES = {
    b"Boolean metric from Tenstorrent": "bool",
    b"Unsigned integer metric from Tenstorrent": "uint",
    b"Floating-point metric from Tenstorrent": "double",
    b"String metric from Tenstorrent (value stored in label)": "string",
}
_LABEL_RE = re.compile(rb'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"', re.S)
_UNESCAPE_RE = re.compile(rb"\\(.)", re.S)

# Host-wide metrics the collector keeps about itself, under <host>/telemetry/.
_TELEMETRY = frozenset(
    {
        "tt_all_devices_accessible",
        "tt_all_devices_metrics_readable_percent",
        "tt_child_collector_restart_count",
        "tt_child_collector_start_timestamp",
        "tt_driver_initialized",
        "tt_last_update_timestamp",
        "tt_reset_count",
    }
)
# Per-chip metrics without a label of their own that live under <chip>/dram/.
_CHIP_DRAM = frozenset({"tt_gddr_firmware_info", "tt_gddr_max_temperature_celsius"})
# Labels that describe a series rather than name it, along with every remote_* label of a link's
# far end; any other label the rules below do not know becomes a path part.
_NOT_IN_PATH = frozenset(
    {
        "hostname",
        "unit",
        "aisle",
        "hall",
        "rack",
        "shelf_u",
        "command_line",
        "endpoint",
        "board_name",
        "port_type",
        "port_id",
        "qsfp_designator",
        "instance_path",
    }
)
_IN_PATH = frozenset(
    {
        "tray",
        "chip",
        "channel",
        "queue",
        "erisc_core",
        "module",
        "cq",
        "noc",
        "l2cpu",
        "limiter",
        "pid",
        "endpoint_name",
    }
)


def collector_path(name: str, labels: dict) -> str:
    """The path the collector files a series under: ``<host>/tray1/chip3/channel0/fabric/<name>``."""
    parts = [labels.get("hostname", "")]
    tray, chip = labels.get("tray"), labels.get("chip")
    if tray is not None and chip is not None:
        parts += [f"tray{tray}", f"chip{chip}"]
        if "channel" in labels:
            parts.append(f"channel{labels['channel']}")
            if "queue" in labels:
                parts.append(f"queue{labels['queue']}")
            elif name.startswith("tt_fabric_"):
                parts.append("fabric")
                if "erisc_core" in labels:
                    parts.append(f"erisc{labels['erisc_core']}")
        elif "module" in labels:
            parts += ["dram", f"module{labels['module']}"]
        elif "cq" in labels:
            parts.append(f"cq{labels['cq']}")
        elif "noc" in labels:
            parts.append(f"noc{labels['noc']}")
        elif "l2cpu" in labels:
            parts.append(f"l2cpu{labels['l2cpu']}")
        elif "limiter" in labels:
            parts += ["throttle", labels["limiter"]]
        elif name.startswith(("tt_dram_", "tt_device_dram_")) or name in _CHIP_DRAM:
            parts.append("dram")
        elif name.startswith("tt_dvfs_"):
            parts.append("dvfs")
        elif name.startswith("tt_pcie_"):
            parts.append("pcie")
    elif "pid" in labels:
        parts += ["processes", labels["pid"]]
    elif "endpoint_name" in labels:
        parts += ["telemetry", "connections", labels["endpoint_name"]]
    elif name.startswith("tt_dram_"):
        parts.append("dram")
    elif name.startswith("tt_process"):
        parts.append("processes")
    elif name in _TELEMETRY or name.startswith("tt_telemetry_"):
        parts.append("telemetry")
    parts += [
        f"{k}{labels[k]}"
        for k in sorted(labels)
        if k not in _IN_PATH and k not in _NOT_IN_PATH and not k.startswith("remote_")
    ]
    parts.append(name)
    return "/".join(p for p in parts if p)


def _unescape(raw: bytes) -> str:
    # A label value escapes a backslash, a double quote and a line feed: \\, \" and \n.
    return _UNESCAPE_RE.sub(lambda m: b"\n" if m.group(1) == b"n" else m.group(1), raw).decode("utf-8", "replace")


@dataclass(frozen=True)
class Series:
    name: str
    kind: str
    path: str
    unit: str
    labels: dict = field(hash=False)
    # A string metric's value, which is part of its line rather than after it.
    text: str | None = None

    def value(self, raw: bytes):
        if self.kind == "string":
            return self.text
        if self.kind == "bool":
            return raw == b"1"
        try:
            if self.kind == "uint" or (not self.kind and raw.isdigit()):
                return int(raw)
            x = float(raw)
        except ValueError:
            return None
        return x if math.isfinite(x) else None


@dataclass
class Diff:
    first: bool
    new: list
    changed: list
    removed: list
    samples: int
    unparsed: int


_UNSEEN = object()


class Differ:
    """What changed from one /metrics body to the next.

    Bodies are compared line by line, so only the lines that differ from the
    previous body are parsed; a series is parsed once and remembered by its line
    up to the value. A series whose labels change, as a link's remote_* labels
    do when its far end does, is a change even when its value is not.
    """

    def __init__(self) -> None:
        self.families: dict[str, str] = {}
        self.values: dict[str, object] = {}
        self._labels: dict[str, dict] = {}
        self._series: dict[bytes, Series | None] = {}
        self._lines: set | None = None

    def reset(self) -> None:
        """Forget the last body, so that the next one comes back whole as ``new``."""
        self.values = {}
        self._labels = {}
        self._lines = None

    def diff(self, body: bytes) -> Diff:
        lines = body.split(b"\n")
        samples = [line for line in lines if line and line[0] != 35]  # 35: "#"
        current = set(samples)
        previous = self._lines
        added = current if previous is None else current - previous
        gone = () if previous is None else previous - current
        self._lines = current

        seen: dict[str, tuple[Series, bytes]] = {}
        unknown = []
        for line in added:
            key, _, raw = line.rpartition(b" ")
            series = self._series.get(key, _UNSEEN)
            if series is _UNSEEN:
                unknown.append((key, raw))
            elif series is not None:
                seen[series.path] = (series, raw)
        if unknown:
            self._learn_families(lines)
            for key, raw in unknown:
                series = self._series[key] = self._parse(key)
                if series is not None:
                    seen[series.path] = (series, raw)
        unparsed = sum(1 for line in added if self._series.get(line.rpartition(b" ")[0]) is None)

        new, changed = [], []
        for path in sorted(seen):
            series, raw = seen[path]
            value = series.value(raw)
            before = self.values.get(path, _UNSEEN)
            if before is _UNSEEN:
                new.append((series, value))
            elif before != value or type(before) is not type(value) or series.labels != self._labels[path]:
                changed.append((series, value))
            self.values[path] = value
            self._labels[path] = series.labels
        removed = set()
        for line in gone:
            series = self._series.get(line.rpartition(b" ")[0])
            if series is not None and series.path not in seen and series.path in self.values:
                removed.add(series.path)
        for path in removed:
            del self.values[path]
            del self._labels[path]
        return Diff(previous is None, new, changed, sorted(removed), len(samples), unparsed)

    def _learn_families(self, lines: list) -> None:
        for line in lines:
            if line.startswith(b"# HELP "):
                name, _, text = line[7:].partition(b" ")
                self.families[name.decode()] = _TYPES.get(text, "")

    def _parse(self, key: bytes) -> Series | None:
        brace = key.find(b"{")
        if brace <= 0 or not key.endswith(b"}"):
            return None
        name = key[:brace].decode()
        pairs = [(k.decode(), _unescape(v)) for k, v in _LABEL_RE.findall(key, brace)]
        kind = self.families.get(name, "")
        text = None
        if kind == "string":
            at = [i for i, (k, _) in enumerate(pairs) if k == "value"]
            if not at:
                return None
            text = pairs[at[-1]][1]
            pairs = pairs[: at[-1]]
        labels = dict(pairs)
        return Series(name, kind, collector_path(name, labels), labels.get("unit", ""), labels, text)
