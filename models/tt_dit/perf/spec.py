# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The two perf specs and their JSON form.

A `ReferenceFreeModelPerfSpec` runs one thing (a pipeline, a block, an op) and bounds metrics that
need nothing else. A `ReferenceBasedModelPerfSpec` holds a test spec, a reference spec and bounds on
metrics that compare their outputs. Both bound metrics with the same `perf_spec` format.

JSON conventions:
- `"machine_spec": "<name>"` is looked up in `perf_specs/machines.json`; a config must name one. Only a
  spec recorded in a saved run's meta.json holds the machine itself (`from_dict(..., recorded=True)`), so
  the run keeps what it ran on if machines.json changes later.
- `{"file": "<path>"}` as a value refers to a file under `perf_specs/`; runners resolve it with
  `resolve_text` or `resolve_path`. The spec keeps the reference, so two specs naming the same file
  compare equal.
- `"note"` is allowed at the top level of a config and in any bounds entry. It is never checked.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SPECS_ROOT = Path(__file__).resolve().parents[1] / "perf_specs"
REPO_ROOT = Path(__file__).resolve().parents[3]
MACHINES_FILE = SPECS_ROOT / "machines.json"

Bounds = dict[str, Any]

BOUND_KEYS = frozenset({"low", "high", "baseline", "gate", "unit", "note"})
GATES = frozenset({"hard", "report"})
MACHINE_KEYS = frozenset({"name", "arch", "system", "mesh_shape", "topology", "ci_run_type"})
TT_ARCHS = frozenset({"wormhole_b0", "blackhole"})
COMPONENT_KEYS = frozenset({"name", "overrides"})
REFERENCE_CONFIG = "reference_config.json"
REFERENCE_PERF_SPEC = "reference_perf_spec.json"
SPEC_FIELDS = (
    "model_name",
    "model_component",
    "accuracy_mode",
    "machine_spec",
    "input_spec",
    "output_spec",
    "perf_spec",
)


class SpecError(ValueError):
    """A config that cannot describe a valid run."""


# ----------------------------------------------------------------------------- helpers


def canonical_json(value: Any) -> str:
    """Deterministic JSON, so equal dicts hash equally."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=_json_default)


def _json_default(value: Any) -> Any:
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, Path):
        return str(value)
    msg = f"not JSON-serializable: {value!r}"
    raise TypeError(msg)


def short_hash(value: Any, length: int = 8) -> str:
    return hashlib.sha1(canonical_json(value).encode()).hexdigest()[:length]


def mode_label(accuracy_mode: dict[str, Any]) -> str:
    """The accuracy mode's name in spec ids: its `name`, `default` for `{}`, else a short hash."""
    if not accuracy_mode:
        return "default"
    return str(accuracy_mode.get("name") or short_hash(accuracy_mode))


def component_label(model_component: dict[str, Any]) -> str:
    overrides = model_component.get("overrides") or {}
    if not overrides:
        return model_component["name"]
    joined = ",".join(f"{k}={overrides[k]}" for k in sorted(overrides))
    return f"{model_component['name']}[{joined}]"


def is_tt_machine(machine_spec: dict[str, Any]) -> bool:
    """A Tenstorrent arch runs the tt model; any other arch (CPU, GPU) runs the torch model."""
    return machine_spec["arch"] in TT_ARCHS


def resolve_text(value: Any) -> Any:
    """A `{"file": path}` reference as the file's text; any other value unchanged."""
    if isinstance(value, dict) and set(value) == {"file"}:
        return (SPECS_ROOT / value["file"]).read_text().strip()
    return value


def resolve_path(value: dict[str, str]) -> Path:
    """A `{"file": path}` reference as a path. A relative path is looked up under `perf_specs/`, then
    under the repo root (for shared assets such as `sample_data/demo.jpeg`)."""
    path = Path(value["file"])
    if path.is_absolute():
        return path
    in_specs = SPECS_ROOT / path
    return in_specs if in_specs.exists() else REPO_ROOT / path


def load_machines(path: Path = MACHINES_FILE) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text())
    machines = {}
    for name, machine in data.items():
        if name.startswith("_"):
            continue
        machines[name] = _validate_machine({"name": name, **machine}, where=f"{path}:{name}")
    return machines


def _validate_machine(machine: dict[str, Any], *, where: str) -> dict[str, Any]:
    unknown = set(machine) - MACHINE_KEYS
    if unknown:
        raise SpecError(f"{where}: unknown machine_spec keys {sorted(unknown)}")
    for key in ("name", "arch", "mesh_shape"):
        if key not in machine:
            raise SpecError(f"{where}: machine_spec needs {key!r}")
    machine = dict(machine)
    if machine["mesh_shape"] is not None:
        machine["mesh_shape"] = tuple(machine["mesh_shape"])
    machine.setdefault("system", None)
    machine.setdefault("topology", None)
    return machine


def _validate_bounds(perf_spec: Any, *, where: str) -> dict[str, Bounds]:
    if not isinstance(perf_spec, dict):
        raise SpecError(f"{where}: perf_spec must be an object of metric name -> bounds")
    for metric, bounds in perf_spec.items():
        if not isinstance(bounds, dict):
            raise SpecError(f"{where}: bounds for {metric!r} must be an object")
        unknown = set(bounds) - BOUND_KEYS
        if unknown:
            raise SpecError(f"{where}: unknown bound keys {sorted(unknown)} on {metric!r}")
        if bounds.get("gate", "hard") not in GATES:
            raise SpecError(f"{where}: gate on {metric!r} must be one of {sorted(GATES)}")
        low, high = bounds.get("low"), bounds.get("high")
        if low is not None and high is not None and low > high:
            raise SpecError(f"{where}: low > high on {metric!r}")
    return perf_spec


# ----------------------------------------------------------------------------- specs


@dataclass(frozen=True)
class ReferenceFreeModelPerfSpec:
    model_name: str
    model_component: dict[str, Any]
    accuracy_mode: dict[str, Any]
    machine_spec: dict[str, Any]
    input_spec: dict[str, Any]
    output_spec: dict[str, Any]
    perf_spec: dict[str, Bounds]
    note: str | None = None
    source: str | None = None  # the file it was loaded from, for messages

    def __post_init__(self) -> None:
        where = self.source or "spec"
        if not isinstance(self.model_name, str) or not self.model_name:
            raise SpecError(f"{where}: model_name must be a non-empty string")
        if not isinstance(self.model_component, dict) or "name" not in self.model_component:
            raise SpecError(f"{where}: model_component must be an object with a 'name'")
        unknown = set(self.model_component) - COMPONENT_KEYS
        if unknown:
            raise SpecError(f"{where}: unknown model_component keys {sorted(unknown)}")
        if not isinstance(self.accuracy_mode, dict):
            raise SpecError(f"{where}: accuracy_mode must be an object ({{}} for the model's defaults)")
        if "case" not in self.input_spec:
            raise SpecError(f"{where}: input_spec needs a 'case'")
        if "kind" not in self.output_spec:
            raise SpecError(f"{where}: output_spec needs a 'kind'")
        _validate_bounds(self.perf_spec, where=where)

    @property
    def id(self) -> str:
        """`<model>.<component>/<mode>/<machine>/<case>`, e.g. `wan2.2.pipeline/default/wh-galaxy-4x8/t2v-720p`."""
        return (
            f"{self.model_name}.{component_label(self.model_component)}/{mode_label(self.accuracy_mode)}/"
            f"{self.machine_spec['name']}/{self.input_spec['case']}"
        )

    @property
    def overrides(self) -> dict[str, Any]:
        return self.model_component.get("overrides") or {}

    def to_dict(self) -> dict[str, Any]:
        out = {field: copy.deepcopy(getattr(self, field)) for field in SPEC_FIELDS}
        if self.note:
            out["note"] = self.note
        return out

    def identity(self) -> dict[str, Any]:
        """Everything that decides the output: the spec without its bounds and notes."""
        out = self.to_dict()
        out.pop("perf_spec")
        out.pop("note", None)
        return out

    def to_config(self) -> dict[str, Any]:
        """`to_dict` as a config file holds it: `machine_spec` by name, `note` first."""
        out = self.to_dict()
        out["machine_spec"] = self.machine_spec["name"]
        return {"note": out.pop("note"), **out} if "note" in out else out

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        source: str | None = None,
        machines: dict[str, dict[str, Any]] | None = None,
        recorded: bool = False,
    ) -> ReferenceFreeModelPerfSpec:
        """A spec from a config's JSON, whose `machine_spec` names a machine in machines.json; with
        `recorded`, from a saved run's meta.json, whose `machine_spec` is the machine itself."""
        where = source or "config"
        unknown = set(data) - set(SPEC_FIELDS) - {"note"}
        if unknown:
            raise SpecError(f"{where}: unknown keys {sorted(unknown)}")
        missing = [field for field in SPEC_FIELDS if field not in data]
        if missing:
            raise SpecError(f"{where}: missing {missing}")
        machine = data["machine_spec"]
        if recorded:
            if not isinstance(machine, dict):
                raise SpecError(f"{where}: a recorded machine_spec is an object")
            machine = _validate_machine(machine, where=where)
        elif isinstance(machine, str):
            machines = load_machines() if machines is None else machines
            if machine not in machines:
                raise SpecError(f"{where}: machine {machine!r} is not in {MACHINES_FILE.name}")
            machine = machines[machine]
        else:
            raise SpecError(f"{where}: machine_spec must name a machine in {MACHINES_FILE.name}")
        return cls(
            model_name=data["model_name"],
            model_component=data["model_component"],
            accuracy_mode=data["accuracy_mode"],
            machine_spec=dict(machine),
            input_spec=data["input_spec"],
            output_spec=data["output_spec"],
            perf_spec=data["perf_spec"],
            note=data.get("note"),
            source=source,
        )

    @classmethod
    def from_json(cls, path: str | Path, **kwargs: Any) -> ReferenceFreeModelPerfSpec:
        path = Path(path)
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as e:
            raise SpecError(f"{path}: invalid JSON: {e}") from e
        return cls.from_dict(data, source=str(path), **kwargs)


@dataclass(frozen=True)
class ReferenceBasedModelPerfSpec:
    """Bounds on metrics that compare `test_model_spec`'s output with `reference_model_spec`'s. Building one
    checks that the two can be compared: same model, component, inputs and output kind."""

    reference_model_spec: ReferenceFreeModelPerfSpec
    test_model_spec: ReferenceFreeModelPerfSpec
    perf_spec: dict[str, Bounds]
    source: str | None = None  # the perf_spec file it was loaded from, for messages

    def __post_init__(self) -> None:
        ref, test = self.reference_model_spec, self.test_model_spec
        if ref.model_name != test.model_name:
            raise SpecError(f"reference model {ref.model_name!r} != test model {test.model_name!r}")
        if ref.model_component["name"] != test.model_component["name"]:
            raise SpecError(
                f"reference component {ref.model_component['name']!r} != test component "
                f"{test.model_component['name']!r} (only overrides may differ)"
            )
        if canonical_json(ref.input_spec) != canonical_json(test.input_spec):
            raise SpecError("reference and test input_spec differ; both sides must see the same inputs")
        if ref.output_spec["kind"] != test.output_spec["kind"]:
            raise SpecError(f"reference output kind {ref.output_spec['kind']!r} != test {test.output_spec['kind']!r}")
        _validate_bounds(self.perf_spec, where=self.source or "reference_perf_spec")

    @property
    def id(self) -> str:
        return f"{self.test_model_spec.id} vs {self.reference_model_spec.id}"

    @classmethod
    def from_json(
        cls,
        reference_config: str | Path,
        test: ReferenceFreeModelPerfSpec,
        perf_spec: str | Path | None = None,
        **kwargs: Any,
    ) -> ReferenceBasedModelPerfSpec:
        """A `vs_<name>/` folder's `reference_config.json` and `reference_perf_spec.json`, against `test`.
        Without `perf_spec` the bounds are empty: a --generate_baseline run fills them in."""
        reference = ReferenceFreeModelPerfSpec.from_json(reference_config, **kwargs)
        if perf_spec is None:
            return cls(reference, test, {})
        return cls(reference, test, load_perf_spec(perf_spec), source=str(perf_spec))

    def files(self) -> dict[str, Any]:
        """The JSON of a `vs_<name>/` folder: `reference_config.json` and `reference_perf_spec.json`. The
        test is the config the folder sits beside."""
        return {REFERENCE_CONFIG: self.reference_model_spec.to_config(), REFERENCE_PERF_SPEC: self.perf_spec}


def load_perf_spec(path: str | Path) -> dict[str, Bounds]:
    """A perf_spec file as a dict; its bounds are checked by the spec that holds them."""
    path = Path(path)
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise SpecError(f"{path}: invalid JSON: {e}") from e
    if not isinstance(data, dict):
        raise SpecError(f"{path}: a perf_spec file is an object of metric name -> bounds")
    if isinstance(data.get("note"), str):  # a file-level note, not a metric
        del data["note"]
    return data
