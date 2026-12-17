# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Speed / quality trade-offs across perf specs: collect, tabulate, find the frontier, plot.

An *entry* is one ReferenceFreeModelPerfSpec (one optimization, i.e. one accuracy mode of a model
component on a machine and input case) with its metric values. Values come from the `baseline` fields
of committed specs, or from harness `result.json` files, which take precedence for the same spec id.

Reference-free metrics belong to the entry. Reference-based metrics (`quality.psnr`, `time.speedup`, ...)
belong to an (entry, reference) pair and are grouped by reference. When the reference is itself an
entry, it gets the comparison's identity values (pcc 1, speedup 1, deltas 0), so it shows on the same
plots as the configurations measured against it.

Rendering lives in `models/tt_dit/tools/perf_tradeoff.py`.
"""

from __future__ import annotations

import html
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .spec import ReferenceFreeModelPerfSpec, component_label, mode_label

REPO_ROOT = Path(__file__).resolve().parents[3]

# ----------------------------------------------------------------------------- metric semantics


# Lower is better: distances from the reference, and artifact ratios (1 is "as the reference").
LOWER_IS_BETTER = {
    "acc.rmse_rel",
    "quality.lpips",
    "quality.lpips_worst",
    "quality.dists",
    "quality.dists_worst",
    "quality.temporal_drift",
    "artifact.flicker_ratio",
    "artifact.spatial_seam_ratio",
    "artifact.temporal_seam_ratio",
}


# No better direction: VBench's temporal_flickering is meant for static scenes, and on moving video a
# higher score mostly means less motion.
NEUTRAL = {"quality.vbench.temporal_flickering"}


def direction(metric: str) -> int:
    """+1 when higher is better, -1 when lower is better, 0 for closer-to-a-value (deltas, sharpness,
    reference-free artifact levels, which depend on the content) or unknown."""
    if metric.startswith("time.speedup"):
        return 1
    if metric.startswith("time.") and metric.endswith("_s"):
        return -1
    if metric in LOWER_IS_BETTER:
        return -1
    if metric.endswith("_delta") or metric.startswith("artifact.") or metric in NEUTRAL:
        return 0
    if metric.startswith(("quality.", "acc.")):
        return 1
    return 0


def is_quality(metric: str) -> bool:
    return metric.startswith(("quality.", "acc.", "artifact.")) and direction(metric) != 0


def is_speed(metric: str) -> bool:
    return metric.startswith("time.")


# A comparison of a configuration with itself.
IDENTITY = {
    "quality.pcc": 1.0,
    "acc.pcc": 1.0,
    "acc.ccc": 1.0,
    "acc.rmse_rel": 0.0,
    "quality.lab_b_delta": 0.0,
    "quality.colorfulness_delta": 0.0,
    "quality.ssim": 1.0,
    "quality.ssim_worst": 1.0,
    "quality.lpips": 0.0,
    "quality.lpips_worst": 0.0,
    "quality.dists": 0.0,
    "quality.dists_worst": 0.0,
    "quality.temporal_drift": 0.0,
    "artifact.flicker_ratio": 1.0,
    "artifact.sharpness_ratio": 1.0,
    "artifact.spatial_seam_ratio": 1.0,
    "artifact.temporal_seam_ratio": 1.0,
    "quality.viclip_cos": 1.0,
    "quality.viclip_cos_worst": 1.0,
    "quality.clip_cos": 1.0,
    "quality.clip_cos_worst": 1.0,
}


def identity_value(metric: str) -> float | None:
    if metric.startswith("time.speedup"):
        return 1.0
    if metric in ("quality.psnr", "quality.psnr_worst"):
        return math.inf  # identical outputs: ∞ in tables, left off plots
    return IDENTITY.get(metric)


def metric_order(metric: str) -> tuple:
    """time.total_s first, then the other times, quality, accuracy, artifacts, sanity; alphabetical within."""
    rank = {"time": 0, "quality": 1, "acc": 2, "artifact": 3, "sanity": 4}.get(metric.split(".")[0], 5)
    return (rank, metric not in ("time.total_s", "time.speedup"), metric)


# ----------------------------------------------------------------------------- data


@dataclass
class Value:
    value: float
    unit: str | None = None
    status: str | None = None  # from a run: pass, fail, report_fail, unbounded
    source: str = "baseline"  # "baseline" or "run"


@dataclass
class Reference:
    key: str  # the reference spec's id
    label: str  # e.g. "vs_bf16"
    spec: ReferenceFreeModelPerfSpec
    note: str | None = None


@dataclass
class Entry:
    spec: ReferenceFreeModelPerfSpec
    path: str  # the config file it came from
    is_reference_only: bool = False  # loaded only as some test's reference_config
    metrics: dict[str, Value] = field(default_factory=dict)  # reference-free
    comparisons: dict[str, dict[str, Value]] = field(default_factory=dict)  # reference key -> metrics
    runs: list[str] = field(default_factory=list)  # result.json files merged in

    @property
    def id(self) -> str:
        return self.spec.id

    @property
    def mode(self) -> str:
        return mode_label(self.spec.accuracy_mode)

    @property
    def group_key(self) -> tuple[str, str, str, str]:
        """Entries with the same key differ only in accuracy mode: the ones a frontier compares."""
        s = self.spec
        return (s.model_name, component_label(s.model_component), s.machine_spec["name"], s.input_spec["case"])

    def value(self, metric: str, reference: str | None = None) -> float | None:
        if reference is None:
            v = self.metrics.get(metric)
        else:
            v = self.comparisons.get(reference, {}).get(metric)
            if v is None and self.id == reference:
                return identity_value(metric)
        return None if v is None or not math.isfinite(v.value) else v.value


@dataclass
class Collection:
    entries: dict[str, Entry] = field(default_factory=dict)  # by spec id, in load order
    references: dict[str, Reference] = field(default_factory=dict)  # by reference spec id
    names: dict[str, str] = field(default_factory=dict)  # accuracy mode name -> what tables and plots show
    baselines: set[str] = field(default_factory=set)  # accuracy mode names plotted in the baseline style

    def display(self, accuracy_mode: dict[str, Any]) -> str:
        mode = mode_label(accuracy_mode)
        return self.names.get(mode, mode)

    def filtered(self, **wanted: Iterable[str] | None) -> Collection:
        """Keep entries whose model, component, machine, case or mode is in the given sets."""
        keys = {"model": 0, "component": 1, "machine": 2, "case": 3}
        out = Collection(references=dict(self.references), names=dict(self.names), baselines=set(self.baselines))
        for eid, entry in self.entries.items():
            ok = True
            for name, values in wanted.items():
                if not values:
                    continue
                if name == "mode":
                    ok &= bool({entry.mode, self.display(entry.spec.accuracy_mode)} & set(values))
                else:
                    ok &= entry.group_key[keys[name]] in set(values)
            if ok:
                out.entries[eid] = entry
        used = {r for e in out.entries.values() for r in e.comparisons}
        out.references = {k: v for k, v in out.references.items() if k in used}
        return out

    def groups(self) -> dict[tuple[str, str, str, str], list[Entry]]:
        out: dict[tuple[str, str, str, str], list[Entry]] = {}
        for entry in self.entries.values():
            out.setdefault(entry.group_key, []).append(entry)
        return out

    # -- loading

    def _entry(self, spec: ReferenceFreeModelPerfSpec, path: str, *, reference_only: bool) -> Entry:
        entry = self.entries.get(spec.id)
        if entry is None:
            entry = self.entries[spec.id] = Entry(spec=spec, path=path, is_reference_only=reference_only)
        elif entry.is_reference_only and not reference_only:
            entry.spec, entry.path, entry.is_reference_only = spec, path, False
        return entry

    def add_spec_dir(self, test_config: Path) -> None:
        """A test_config.json, its baselines, and each vs_*/ reference beside it."""
        spec = ReferenceFreeModelPerfSpec.from_json(test_config)
        entry = self._entry(spec, str(test_config), reference_only=False)
        _merge_baselines(entry.metrics, spec.perf_spec)
        for vs in sorted(test_config.parent.glob("vs_*")):
            ref_config, ref_perf = vs / "reference_config.json", vs / "reference_perf_spec.json"
            if not (ref_config.is_file() and ref_perf.is_file()):
                continue
            ref_spec = ReferenceFreeModelPerfSpec.from_json(ref_config)
            ref_entry = self._entry(ref_spec, str(ref_config), reference_only=True)
            _merge_baselines(ref_entry.metrics, ref_spec.perf_spec)
            perf = json.loads(ref_perf.read_text())
            self.references.setdefault(ref_spec.id, Reference(ref_spec.id, vs.name, ref_spec, perf.get("note")))
            _merge_baselines(entry.comparisons.setdefault(ref_spec.id, {}), perf)

    def add_result(self, result_json: Path) -> None:
        """A harness result.json; its values replace the baselines of the same spec id."""
        result = json.loads(result_json.read_text())
        spec = _load_config(result.get("test_config"), result_json)
        entry = self._entry(spec, str(result.get("test_config")), reference_only=False)
        entry.runs.append(str(result_json))
        ref_id = result.get("reference_id")
        if ref_id and ref_id not in self.references:
            ref_spec = _load_config(result.get("reference_config"), result_json)
            label = Path(result["reference_config"]).parent.name
            self.references[ref_id] = Reference(ref_id, label, ref_spec, (result.get("notes") or {}).get("reference"))
            self._entry(ref_spec, str(result.get("reference_config")), reference_only=True)
        for m in result.get("metrics", []):
            if m.get("value") is None or isinstance(m["value"], str):
                continue
            value = Value(float(m["value"]), m.get("unit"), m.get("status"), source="run")
            if m["side"] == "test":
                entry.metrics[m["name"]] = value
            elif m["side"] == "comparison" and ref_id:
                entry.comparisons.setdefault(ref_id, {})[m["name"]] = value

    def add_path(self, path: Path) -> None:
        """A spec tree (every test_config.json under it), a test_config.json, a result.json or a run dir."""
        path = Path(path)
        if path.is_file():
            if path.name == "result.json":
                self.add_result(path)
            else:
                self.add_spec_dir(path)
            return
        if (path / "result.json").is_file() and not (path / "test_config.json").is_file():
            self.add_result(path / "result.json")
            return
        configs = sorted(path.rglob("test_config.json"))
        results = sorted(path.rglob("result.json"))
        if not configs and not results:
            raise FileNotFoundError(f"{path}: no test_config.json or result.json under it")
        for config in configs:
            self.add_spec_dir(config)
        for result in results:
            self.add_result(result)


def collect(paths: Iterable[str | Path]) -> Collection:
    """Spec trees first, then runs, so a run's values win over the baselines."""
    out = Collection()
    paths = [Path(p) for p in paths]
    for p in sorted(paths, key=lambda p: p.name == "result.json" or (p / "result.json").is_file()):
        out.add_path(p)
    return out


def _merge_baselines(into: dict[str, Value], perf_spec: dict[str, Any]) -> None:
    for name, bounds in perf_spec.items():
        if isinstance(bounds, dict) and isinstance(bounds.get("baseline"), (int, float)):
            into.setdefault(name, Value(float(bounds["baseline"]), bounds.get("unit")))


def _load_config(path: str | None, result_json: Path) -> ReferenceFreeModelPerfSpec:
    if not path:
        raise ValueError(f"{result_json}: no test_config recorded")
    for candidate in (Path(path), REPO_ROOT / path, result_json.parent / path):
        if candidate.is_file():
            return ReferenceFreeModelPerfSpec.from_json(candidate)
    raise FileNotFoundError(f"{result_json}: config {path} not found (run from the repo root)")


# ----------------------------------------------------------------------------- frontier


@dataclass
class Point:
    label: str
    speed: float
    quality: float
    on_frontier: bool = False
    is_baseline: bool = False  # drawn the same on every plot, frontier or not


def frontier(points: list[Point], speed_dir: int, quality_dir: int) -> list[Point]:
    """Mark and return the Pareto-optimal points, fastest first.

    A point is on the frontier when no other point is at least as fast and at least as good, and
    strictly better in one. Walking from fastest to slowest, the frontier's quality only improves:
    a monotonic staircase of the best quality reachable at each speed.
    """
    s = 1 if speed_dir >= 0 else -1
    q = 1 if quality_dir >= 0 else -1
    ordered = sorted(points, key=lambda p: (-s * p.speed, -q * p.quality))
    best: float | None = None
    out = []
    for p in ordered:
        p.on_frontier = best is None or q * p.quality > best
        if p.on_frontier:
            best = q * p.quality
            out.append(p)
    return out


@dataclass
class Plot:
    group: tuple[str, str, str, str]
    speed: str
    quality: str
    reference: str | None  # the reference key, for a comparison metric
    points: list[Point]
    frontier: list[Point]


def plots(
    collection: Collection, speed_metrics: list[str], quality_metrics: list[str] | None = None, min_points: int = 2
) -> list[Plot]:
    """One plot per (group, quality metric): the first speed metric with enough points on the x axis.

    `quality_metrics` None plots every quality metric the group has. A comparison metric is plotted per
    reference; reference-free metrics need no reference.
    """
    out = []
    for group, entries in collection.groups().items():
        refs = sorted({r for e in entries for r in e.comparisons})
        candidates: list[tuple[str, str | None]] = []
        rf = sorted({m for e in entries for m in e.metrics if is_quality(m)}, key=metric_order)
        for m in rf:
            candidates.append((m, None))
        for r in refs:
            cmp = sorted({m for e in entries for m in e.comparisons.get(r, {}) if is_quality(m)}, key=metric_order)
            candidates.extend((m, r) for m in cmp)
        if quality_metrics is not None:
            candidates = [c for c in candidates if c[0] in quality_metrics]
        for quality, ref in candidates:
            for speed in speed_metrics:
                speed_ref = ref if speed.startswith("time.speedup") else None
                if speed.startswith("time.speedup") and speed_ref is None:
                    continue  # a speedup needs a reference; try the next speed metric
                pts = []
                for e in entries:
                    x, y = e.value(speed, speed_ref), e.value(quality, ref)
                    # A reference's own PSNR is infinite: no place on the plot.
                    if x is not None and y is not None and math.isfinite(x) and math.isfinite(y):
                        label = collection.display(e.spec.accuracy_mode)
                        pts.append(Point(label, x, y, is_baseline=e.mode in collection.baselines))
                if len(pts) >= min_points:
                    front = frontier(pts, direction(speed), direction(quality))
                    out.append(Plot(group, speed, quality, ref, pts, front))
                    break
    return out


# ----------------------------------------------------------------------------- tables


def _fmt(value: float) -> str:
    a = abs(value)
    if a == 0 or 1e-3 <= a < 1e5:
        digits = 4 if a < 10 else (2 if a < 1000 else 1)
        return f"{value:.{digits}f}"
    return f"{value:.3g}"


def describe_mode(accuracy_mode: dict[str, Any]) -> str:
    """The accuracy mode's settings, flattened and folded where layers share a value.

    `{"quant": {"ffn_ff1": {"weight_dtype": "bfloat8_b"}, "ffn_ff2": {"weight_dtype": "bfloat8_b"}}}`
    reads `quant.{ffn_ff1,ffn_ff2}.weight_dtype=bfloat8_b`. Unset (null) values are left out.
    """
    leaves: list[tuple[tuple[str, ...], Any]] = []

    def walk(path: tuple[str, ...], value: Any) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(path + (str(k),), v)
        elif value is not None:
            leaves.append((path, value))

    walk((), {k: v for k, v in accuracy_mode.items() if k != "name"})
    # Fold paths of three or more parts on their middle part: (head, tail, value) -> middles.
    folded: dict[tuple, list[str]] = {}
    for path, value in leaves:
        if len(path) >= 3:
            key = (path[0], ".".join(path[2:]), str(value))
            folded.setdefault(key, []).append(path[1])
        else:
            folded.setdefault((".".join(path), None, str(value)), [])
    out = []
    for (head, tail, value), middles in folded.items():
        if tail is None:
            out.append(f"{head}={value}")
        else:
            mid = middles[0] if len(middles) == 1 else "{" + ",".join(middles) + "}"
            out.append(f"{head}.{mid}.{tail}={value}")
    return "; ".join(out) if out else "defaults"


def describe_input(input_spec: dict[str, Any]) -> str:
    parts = [input_spec["case"]]
    if "task" in input_spec:
        parts.append(str(input_spec["task"]))
    if "width" in input_spec and "height" in input_spec:
        dims = f"{input_spec['width']}x{input_spec['height']}"
        if "num_frames" in input_spec:
            dims += f"x{input_spec['num_frames']}f"
        parts.append(dims)
    if "num_inference_steps" in input_spec:
        parts.append(f"{input_spec['num_inference_steps']} steps")
    seeds = input_spec.get("seeds") or ([input_spec["seed"]] if "seed" in input_spec else None)
    if seeds:
        parts.append(f"seeds {','.join(map(str, seeds))}")
    return ", ".join(parts)


def describe_output(output_spec: dict[str, Any]) -> str:
    metrics = output_spec.get("metrics") or []
    return output_spec["kind"] + (f" ({', '.join(metrics)})" if metrics else "")


CONFIG_COLUMNS = ["model", "component", "accuracy mode", "settings", "machine", "input", "output"]


def config_cells(entry: Entry, names: dict[str, str] | None = None) -> list[str]:
    s = entry.spec
    name = (names or {}).get(entry.mode, entry.mode)
    return [
        s.model_name,
        component_label(s.model_component),
        name + (" (reference)" if entry.is_reference_only else ""),
        describe_mode(s.accuracy_mode),
        s.machine_spec["name"],
        describe_input(s.input_spec),
        describe_output(s.output_spec),
    ]


@dataclass
class Column:
    metric: str
    reference: str | None
    unit: str | None

    @property
    def header(self) -> str:
        return self._header(self.metric)

    @property
    def category(self) -> str:
        return category(self.metric)

    @property
    def short_header(self) -> str:
        """The header under its category: `total_s (s) ↓` under Timing, `vbench.imaging_quality ↑` under Quality."""
        return self._header(short_name(self.metric))

    def _header(self, name: str) -> str:
        arrow = {1: " ↑", -1: " ↓", 0: ""}[direction(self.metric)]
        unit = f" ({self.unit})" if self.unit else ""
        return f"{name}{unit}{arrow}"


CATEGORIES = {"time": "Timing", "quality": "Quality", "acc": "Quality", "artifact": "Artifacts", "sanity": "Sanity"}


def category(metric: str) -> str:
    """Timing, Quality, Artifacts or Sanity, from the metric's prefix; Other for anything else."""
    return CATEGORIES.get(metric.split(".")[0], "Other")


def short_name(metric: str) -> str:
    """The metric without the prefix its category already says: `time.total_s` -> `total_s`."""
    head, _, rest = metric.partition(".")
    return rest if head in ("time", "quality", "artifact", "sanity") and rest else metric


def by_category(cols: list[Column]) -> list[tuple[str, list[Column]]]:
    """Consecutive runs of one category; columns are sorted so that each category is one run."""
    out: list[tuple[str, list[Column]]] = []
    for c in cols:
        if out and out[-1][0] == c.category:
            out[-1][1].append(c)
        else:
            out.append((c.category, [c]))
    return out


@dataclass
class Table:
    entries: list[Entry]
    free: list[Column]
    based: dict[str, list[Column]]  # reference key -> columns
    references: dict[str, Reference]
    names: dict[str, str] = field(default_factory=dict)

    def display(self, accuracy_mode: dict[str, Any]) -> str:
        mode = mode_label(accuracy_mode)
        return self.names.get(mode, mode)

    def cell(self, entry: Entry, col: Column) -> tuple[str, str]:
        """(text, css class) of one metric cell."""
        if col.reference is not None and entry.id == col.reference and col.reference not in entry.comparisons:
            v = identity_value(col.metric)
            text = "ref" if v is None else ("∞" if math.isinf(v) else _fmt(v))
            return (text if v is None else f"{text} (ref)", "ref")
        values = entry.comparisons.get(col.reference, {}) if col.reference else entry.metrics
        v = values.get(col.metric)
        if v is None:
            return ("", "")
        cls = {"fail": "fail", "report_fail": "warn"}.get(v.status or "", "")
        if self.best(col) is not None and v.value == self.best(col):
            cls = (cls + " best").strip()
        if v.source == "run":
            cls = (cls + " run").strip()
        return (_fmt(v.value), cls)

    def best(self, col: Column) -> float | None:
        d = direction(col.metric)
        vals = [e.value(col.metric, col.reference) for e in self.entries]
        vals = [v for v in vals if v is not None and math.isfinite(v)]
        if len(vals) < 2 or d == 0 or len(set(vals)) < 2:
            return None
        return max(vals) if d > 0 else min(vals)


def table(collection: Collection, metrics: list[str] | None = None, *, include_empty: bool = False) -> Table:
    """Reference-free metrics, then the comparison metrics of each reference.

    `metrics` restricts the columns to those names or prefixes (`quality.vbench.`). Configurations with
    no values are left out unless `include_empty`, except a reference of one that has values.
    """
    used_refs = {r for e in collection.entries.values() for r, vals in e.comparisons.items() if vals}
    entries = [
        e
        for e in collection.entries.values()
        if include_empty or e.metrics or any(e.comparisons.values()) or e.id in used_refs
    ]
    entries.sort(key=lambda e: (e.group_key, e.is_reference_only is False, e.mode))

    def wanted(name: str) -> bool:
        return metrics is None or any(name == m or name.startswith(m) for m in metrics)

    def unit_of(name: str, values: Iterable[dict[str, Value]]) -> str | None:
        unit = next((v[name].unit for v in values if name in v and v[name].unit), None)
        return unit or ("s" if name.startswith("time.") and name.endswith("_s") else None)

    free_names = sorted({m for e in entries for m in e.metrics if wanted(m)}, key=metric_order)
    free = [Column(m, None, unit_of(m, (e.metrics for e in entries))) for m in free_names]
    based = {}
    for ref in collection.references:
        names = sorted({m for e in entries for m in e.comparisons.get(ref, {}) if wanted(m)}, key=metric_order)
        if names:
            per = [e.comparisons.get(ref, {}) for e in entries]
            based[ref] = [Column(m, ref, unit_of(m, per)) for m in names]
    return Table(entries, free, based, collection.references, dict(collection.names))


def reference_heading(ref: Reference, names: dict[str, str] | None = None) -> str:
    mode = mode_label(ref.spec.accuracy_mode)
    return f"vs {(names or {}).get(mode, mode)} [{ref.label}]: {ref.key}"


def render_markdown(t: Table) -> str:
    """Markdown has one header row: each metric is prefixed with its group and category."""
    headers = list(CONFIG_COLUMNS) + [f"[free · {c.category.lower()}] {c.short_header}" for c in t.free]
    for ref, cols in t.based.items():
        vs = t.display(t.references[ref].spec.accuracy_mode)
        headers += [f"[vs {vs} · {c.category.lower()}] {c.short_header}" for c in cols]
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for e in t.entries:
        cells = config_cells(e, t.names)
        for col in t.free + [c for cols in t.based.values() for c in cols]:
            text, cls = t.cell(e, col)
            cells.append(f"**{text}**" if "best" in cls else text)
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    if t.based:
        lines.append("")
        lines += [f"- {reference_heading(t.references[r], t.names)}" for r in t.based]
    return "\n".join(lines) + "\n"


def render_csv(t: Table) -> str:
    import csv
    import io

    buf = io.StringIO()
    w = csv.writer(buf)
    head = list(CONFIG_COLUMNS) + [c.metric for c in t.free]
    for ref, cols in t.based.items():
        head += [f"{c.metric}@{ref}" for c in cols]
    w.writerow(head)
    for e in t.entries:
        row = config_cells(e, t.names)
        for col in t.free + [c for cols in t.based.values() for c in cols]:
            v = e.value(col.metric, col.reference)
            row.append("" if v is None else repr(v))
        w.writerow(row)
    return buf.getvalue()


def render_html_table(t: Table) -> str:
    """Three header rows: the group (configuration, reference-free, each reference), then Timing, Quality
    and Sanity within each group, then the metrics."""
    esc = html.escape
    groups: list[tuple[str, list[Column]]] = []  # (css class, columns)
    top = [f'<th colspan="{len(CONFIG_COLUMNS)}" rowspan="2" class="grp cfg">Configuration</th>']
    if t.free:
        groups.append(("free", t.free))
        top.append(f'<th colspan="{len(t.free)}" class="grp free">Reference-free</th>')
    for ref, cols in t.based.items():
        r = t.references[ref]
        groups.append(("based", cols))
        top.append(
            f'<th colspan="{len(cols)}" class="grp based" title="{esc(r.note or "")}">Reference-based: vs '
            f"<b>{esc(t.display(r.spec.accuracy_mode))}</b><br><span class=refid>{esc(r.key)}</span></th>"
        )

    # A column opens a group (thick rule) or a category (thin rule).
    edge: dict[int, str] = {}
    mid, sub = [], [f'<th class="cfg">{esc(c)}</th>' for c in CONFIG_COLUMNS]
    for cls, cols in groups:
        for j, (cat, run) in enumerate(by_category(cols)):
            rule = "sep" if j == 0 else "catsep"
            edge[id(run[0])] = rule
            mid.append(f'<th colspan="{len(run)}" class="cat {cls} {rule}">{esc(cat)}</th>')
            for c in run:
                sub.append(
                    f'<th class="{cls} {edge.get(id(c), "")}" title="{esc(c.metric)}">{esc(c.short_header)}</th>'
                )

    rows = []
    prev_group = None
    for e in t.entries:
        tr_cls = "groupstart" if prev_group is not None and e.group_key != prev_group else ""
        prev_group = e.group_key
        cells = [f'<td class="cfg">{esc(x)}</td>' for x in config_cells(e, t.names)]
        for _, cols in groups:
            for col in cols:
                text, cls = t.cell(e, col)
                cells.append(f'<td class="num {cls} {edge.get(id(col), "")}">{esc(text)}</td>')
        rows.append(f'<tr class="{tr_cls}" title="{esc(e.path)}">' + "".join(cells) + "</tr>")
    head = "".join(f"<tr>{''.join(r)}</tr>" for r in (top, mid, sub))
    return f'<table class="tradeoff"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table>'


# ----------------------------------------------------------------------------- plots


def _short(metric: str) -> str:
    return metric.replace("quality.vbench.", "vbench.").replace("quality.", "")


BASELINE_COLOR = "#e8590c"  # the baseline's diamond and label, on every plot


def render_plot_svg(plot: Plot, collection: Collection, **kwargs: Any) -> str:
    svg = render_plot(plot, collection, fmt="svg", **kwargs).decode()
    return svg[svg.index("<svg") :]


def render_plot(
    plot: Plot, collection: Collection, *, fmt: str = "svg", width: float = 4.2, height: float = 3.4
) -> bytes:
    """One speed/quality scatter as SVG or PNG: every configuration labeled, the frontier filled.

    Both axes increase left to right and bottom to top (time grows to the right). Dominated points are
    hollow.
    """
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(width, height), dpi=100)
    points = plot.points
    front = plot.frontier  # fastest first, quality improving
    others = [p for p in points if not p.on_frontier]

    front_pts = [p for p in front if not p.is_baseline]
    others = [p for p in others if not p.is_baseline]
    base = [p for p in points if p.is_baseline]
    ax.scatter([p.speed for p in front_pts], [p.quality for p in front_pts], s=36, color="#2a6fdb", zorder=3)
    if base:
        ax.scatter(
            [p.speed for p in base],
            [p.quality for p in base],
            s=58,
            marker="D",
            color=BASELINE_COLOR,
            edgecolors="white",
            linewidths=0.8,
            zorder=4,
        )
    if others:
        ax.scatter(
            [p.speed for p in others],
            [p.quality for p in others],
            s=36,
            facecolors="white",
            edgecolors="#8a8f98",
            zorder=3,
            label="dominated",
        )
    # Labels go above-right; one that would land on an earlier label near it goes below-right instead.
    xs_all, ys_all = [p.speed for p in points], [p.quality for p in points]
    xr = (max(xs_all) - min(xs_all)) or 1.0
    yr = (max(ys_all) - min(ys_all)) or 1.0
    placed: list[tuple[float, float, int]] = []  # (x, y, vertical side) of labels so far
    for p in sorted(points, key=lambda p: (not p.is_baseline, not p.on_frontier, p.speed)):
        side = 1
        for x, y, s in placed:
            if abs(p.speed - x) / xr < 0.3 and abs(p.quality - y) / yr < 0.08 and s == side:
                side = -side
        placed.append((p.speed, p.quality, side))
        ax.annotate(
            p.label,
            (p.speed, p.quality),
            textcoords="offset points",
            xytext=(5, 5 if side > 0 else -12),
            fontsize=8,
            fontweight="bold" if p.is_baseline else "normal",
            color=BASELINE_COLOR if p.is_baseline else ("#1d2430" if p.on_frontier else "#6b7280"),
        )

    # Room for the labels; never flipped.
    for vals, setter in (
        ([p.speed for p in points], ax.set_xlim),
        ([p.quality for p in points], ax.set_ylim),
    ):
        lo, hi = min(vals), max(vals)
        pad = (hi - lo) * 0.15 or abs(hi) * 0.01 or 0.01
        setter((lo - pad, hi + pad * 2))

    def axis_label(metric: str, ref: str | None) -> str:
        unit = next(
            (
                v.unit
                for e in collection.entries.values()
                for v in ([e.metrics.get(metric)] + [c.get(metric) for c in e.comparisons.values()])
                if v is not None and v.unit
            ),
            None,
        )
        text = _short(metric) + (f" [{unit}]" if unit else "")
        if ref:
            text += f" vs {collection.display(collection.references[ref].spec.accuracy_mode)}"
        return text

    speed_ref = plot.reference if plot.speed.startswith("time.speedup") else None
    ax.set_xlabel(axis_label(plot.speed, speed_ref), fontsize=8)
    ax.set_ylabel(axis_label(plot.quality, plot.reference), fontsize=8)
    # The metric, not the configuration group: the report heads each group's plots with the group.
    title = _short(plot.quality)
    if plot.reference:
        title += f" vs {collection.display(collection.references[plot.reference].spec.accuracy_mode)}"
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)
    ax.grid(True, color="#e5e7eb", lw=0.6)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=150 if fmt == "png" else None)
    plt.close(fig)
    return buf.getvalue()


CSS = """
body { font: 13px/1.4 system-ui, sans-serif; color: #1d2430; margin: 24px; }
h1 { font-size: 20px; } h2 { font-size: 16px; margin-top: 28px; }
.meta { color: #6b7280; }
.scroll { overflow-x: auto; }
table.tradeoff { border-collapse: collapse; white-space: nowrap; }
table.tradeoff th, table.tradeoff td { border: 1px solid #e5e7eb; padding: 3px 7px; }
table.tradeoff th { background: #f6f7f9; font-weight: 600; text-align: left; }
table.tradeoff th.grp { text-align: center; }
th.grp.free { background: #e7f0fd; } th.grp.based { background: #fdf2e3; }
th.free { background: #f2f7fe; } th.based { background: #fef9f1; }
.refid { font-weight: 400; color: #6b7280; font-size: 11px; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
td.best { font-weight: 700; color: #11643a; }
td.fail { background: #fde8e8; } td.warn { background: #fff6db; }
td.ref { color: #6b7280; font-style: italic; }
td.run::after { content: "•"; color: #2a6fdb; margin-left: 2px; }
th.cat { text-align: center; font-weight: 600; }
th.cat.free { background: #edf3fd; } th.cat.based { background: #fdf6ea; }
.sep { border-left: 2px solid #9ca3af !important; }
.catsep { border-left: 1px solid #c4c9d1 !important; }
tr.groupstart td { border-top: 2px solid #9ca3af; }
td.cfg { max-width: 360px; overflow: hidden; text-overflow: ellipsis; }
.plots { display: flex; flex-wrap: wrap; gap: 8px; }
.plots svg { width: 420px; height: auto; border: 1px solid #e5e7eb; }
.legend { color: #6b7280; font-size: 12px; }
"""


def render_html(
    collection: Collection,
    t: Table | None,
    plot_list: list[Plot] | None,
    *,
    title: str = "Optimization trade-offs",
    sources: list[str] | None = None,
) -> str:
    esc = html.escape
    parts = [
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>{esc(title)}</title><style>{CSS}</style>"
    ]
    parts.append(f"</head><body><h1>{esc(title)}</h1>")
    if sources:
        parts.append(f"<p class=meta>From {esc(', '.join(sources))}.</p>")
    if t is not None:
        parts.append("<h2>Metrics by configuration</h2>")
        parts.append(
            "<p class=legend>↑ higher is better, ↓ lower is better. <b>Bold</b>: the best in its column. "
            "Red: failed a hard bound; amber: outside a report-only bound. • measured by a run (otherwise "
            "the spec's baseline). <i>ref</i>: the configuration compared against.</p>"
        )
        parts.append(f"<div class=scroll>{render_html_table(t)}</div>")
    if plot_list:
        parts.append("<h2>Speed vs quality</h2>")
        parts.append(
            "<p class=legend>Time increases to the right. The orange diamond is the baseline, on every plot. "
            "Filled blue points are on the frontier: no other "
            "configuration is both at least as fast and at least as good.</p>"
        )
        by_group: dict[tuple, list[Plot]] = {}
        for p in plot_list:
            by_group.setdefault(p.group, []).append(p)
        for group, ps in by_group.items():
            parts.append(f"<h3>{esc(' · '.join(group))}</h3><div class=plots>")
            parts += [render_plot_svg(p, collection) for p in ps]
            parts.append("</div>")
    parts.append("</body></html>")
    return "".join(parts)
