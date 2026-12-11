# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""`run()`: one test spec, optionally against one reference, to a pass, fail or error and a result.json.

The shell (`model_perf.py`), the models e2e pytest and an agent all go through this function.

Steps, in order:
1. Validate the configs and look up the runners, before touching a device.
2. Check the machine against the test config's `machine_spec`.
3. Get the reference output: from the cache, or by running it with `rerun_reference`.
4. Run the test: open the mesh (unless one was passed in), build, run, close.
5. With the device closed, compute the metrics (rank 0 only on a multi-host run).
6. Check every bound, write result.json, and with `generate_baseline` the proposed perf_specs.

Scored metrics (`quality.clip`, `quality.vbench.*`) with the device scorer need this host's chips
for a mesh of their own, so step 5 scores them only when the harness opened and closed the model's
mesh itself on a single host. Otherwise (a caller holds the mesh, or a multi-host run, where rank 0
cannot open its chips alone) the run writes the clips and `pending_scores.json`, reports verdict
`pending`, and `finish_scoring(output_dir)` (`model_perf --score_run DIR`, on the first host once
every rank has exited) scores them, checks their bounds and rewrites result.json.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from . import bounds, cache, machine, metrics
from .output import Output
from .runners import Runner, runner_for
from .spec import Bounds, ReferenceBasedModelPerfSpec, ReferenceFreeModelPerfSpec, SpecError, is_tt_machine

# "pending": every bound checked so far passed, and the scored metrics wait for `finish_scoring`.
EXIT_CODES = {"pass": 0, "fail": 1, "error": 2, "pending": 0}
PENDING_SCORES = "pending_scores.json"


@dataclass
class RunResult:
    verdict: str  # "pass", "fail", "error" or "pending"
    test_id: str
    reference_id: str | None = None
    metrics: list[bounds.MetricResult] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)
    output_dir: Path | None = None

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.verdict]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "test_id": self.test_id,
            "reference_id": self.reference_id,
            **self.info,
            "metrics": [m.to_dict() for m in self.metrics],
            "errors": self.errors,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], output_dir: Path | None = None) -> RunResult:
        data = dict(data)
        result = cls(
            verdict=data.pop("verdict"),
            test_id=data.pop("test_id"),
            reference_id=data.pop("reference_id", None),
            metrics=[_metric_from_dict(m) for m in data.pop("metrics", [])],
            errors=data.pop("errors", []),
        )
        result.info = data
        result.output_dir = output_dir
        return result

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str) + "\n")

    def summary(self) -> str:
        lines = [f"{self.verdict.upper()}: {self.test_id}" + (f" vs {self.reference_id}" if self.reference_id else "")]
        for m in self.metrics:
            if m.status == bounds.UNBOUNDED:
                continue
            value = "missing" if m.value is None else f"{m.value:.6g}"
            lo = "" if m.low is None else f"{m.low:g} <= "
            hi = "" if m.high is None else f" <= {m.high:g}"
            lines.append(f"  [{m.status:>11}] {m.side:>10} {m.name}: {lo}{value}{hi}")
        lines += [f"  error: {e.splitlines()[0]}" for e in self.errors]
        if self.verdict == "pending":
            pending = self.info.get("pending_scoring", {})
            lines.append(
                f"  pending: {', '.join(pending.get('metrics', []))} -- score with "
                f"`python -m models.tt_dit.model_perf --score_run {self.output_dir}`"
            )
        return "\n".join(lines)


def default_output_dir(test: ReferenceFreeModelPerfSpec) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("runs") / test.id.replace("/", "__") / stamp


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=Path(__file__).parent
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def run(
    test: ReferenceFreeModelPerfSpec,
    reference: ReferenceFreeModelPerfSpec | None = None,
    reference_perf_spec: dict[str, Bounds] | None = None,
    *,
    mesh_device: Any = None,
    rerun_reference: bool = False,
    generate_baseline: bool = False,
    output_dir: Path | None = None,
) -> RunResult:
    """Run `test`, optionally against `reference`, and write `<output_dir>/result.json`.

    `mesh_device=None` opens the test config's `machine_spec.mesh_shape` (shell, agent); a given mesh
    is used as is (pytest). Never raises for a bad config, wrong machine, missing reference or a crash:
    those come back as verdict "error" with `errors` saying which.
    """
    output_dir = Path(output_dir) if output_dir is not None else default_output_dir(test)
    result = RunResult(verdict="error", test_id=test.id, reference_id=reference.id if reference else None)
    result.output_dir = output_dir
    result.info = {
        "commit": git_commit(),
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_config": test.source,
        "reference_config": reference.source if reference else None,
        "notes": {
            k: v for k, v in {"test": test.note, "reference": reference.note if reference else None}.items() if v
        },
    }
    started = time.monotonic()
    try:
        _run(test, reference, reference_perf_spec, mesh_device, rerun_reference, generate_baseline, output_dir, result)
    except Exception as e:  # noqa: BLE001 -- every failure becomes an "error" result, never a traceback exit
        result.verdict = "error"
        result.errors.append(f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
        logger.error(f"{test.id}: {type(e).__name__}: {e}")
    result.info["duration_s"] = round(time.monotonic() - started, 3)
    if machine.is_rank_zero():
        result.write(output_dir / "result.json")
        logger.info(f"wrote {output_dir / 'result.json'}\n{result.summary()}")
    return result


def _run(
    test: ReferenceFreeModelPerfSpec,
    reference: ReferenceFreeModelPerfSpec | None,
    reference_perf_spec: dict[str, Bounds] | None,
    mesh_device: Any,
    rerun_reference: bool,
    generate_baseline: bool,
    output_dir: Path,
    result: RunResult,
) -> None:
    # 1. Validate, before touching the device.
    if (reference is None) != (reference_perf_spec is None):
        raise SpecError("a reference config and a reference perf_spec go together")
    if reference is not None:
        ReferenceBasedModelPerfSpec(reference, test, reference_perf_spec)
    test_runner = runner_for(test)
    reference_runner = runner_for(reference) if reference is not None else None
    metrics.check_requested(test)
    scored = metrics.scored_dimensions(test)
    backend = metrics.scorer_backend(test.machine_spec) if scored else None

    # 2. Check the machine.
    if not is_tt_machine(test.machine_spec):
        result.info["machine"] = {"arch": test.machine_spec["arch"]}
    elif mesh_device is None:
        result.info["machine"] = machine.check(test.machine_spec)
    else:
        result.info["machine"] = machine.check_mesh(test.machine_spec, mesh_device)
    result.info["machine_spec"] = test.machine_spec

    # 3. The reference output.
    reference_output = None
    if reference is not None:
        if rerun_reference:
            if is_tt_machine(reference.machine_spec) and reference.machine_spec["name"] != test.machine_spec["name"]:
                raise machine.MachineMismatch(
                    f"cannot rerun reference on {reference.machine_spec['name']} from a "
                    f"{test.machine_spec['name']} run; run it on its own machine"
                )
            logger.info(f"running reference {reference.id}")
            reference_output = _execute(reference_runner, mesh_device)
            if machine.is_rank_zero():
                meta = {
                    "commit": result.info["commit"],
                    "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "machine_spec": reference.machine_spec,
                    "accuracy_mode_resolved": reference_runner.resolved_accuracy_mode(),
                }
                stored = cache.store(reference, reference_output, meta)
                result.info["reference_source"] = {"from": "run", "path": str(stored), **_brief(meta)}
                reference_output, _ = cache.load(reference)  # compare against what later runs will read
        else:
            reference_output, meta = cache.load(reference)
            result.info["reference_source"] = {"from": "cache", "path": str(cache.entry_dir(reference)), **_brief(meta)}

    # 4. Run the test.
    logger.info(f"running test {test.id}")
    test_output = _execute(test_runner, mesh_device)
    result.info["accuracy_mode_resolved"] = {"test": test_runner.resolved_accuracy_mode()}

    # 5. Metrics, with the device closed, on rank 0 only.
    machine.barrier()
    if not machine.is_rank_zero():
        result.verdict = "pass"  # rank 0 reports; the job's exit code comes from it
        return
    artifacts = _save_artifacts(test_output, output_dir) if test.output_spec.get("save", True) else {}
    if artifacts:
        result.info["artifacts"] = artifacts
    test_values = metrics.reference_free(test, test_output)
    perf_spec = test.perf_spec
    pending = None
    if scored:
        result.info["scorer"] = backend
        clips = metrics.export_clips(test_output, output_dir / "metrics")
        if backend == "tt" and (mesh_device is not None or machine.is_multihost()):
            names = [metrics.scored_metric_name(dim) for dim in scored]
            pending = {
                "backend": backend,
                "prompt": test_output.prompt,
                "dimensions": scored,
                "clips": [str(path.relative_to(output_dir)) for path in clips],
                "perf_spec": {k: v for k, v in perf_spec.items() if k in names},
                "base_perf_spec": {k: v for k, v in perf_spec.items() if k not in names},
            }
            perf_spec = pending["base_perf_spec"]
            (output_dir / PENDING_SCORES).write_text(json.dumps(pending, indent=2) + "\n")
            result.info["pending_scoring"] = {"metrics": names, "file": str(output_dir / PENDING_SCORES)}
            why = "the caller holds the mesh" if mesh_device is not None else "multi-host run"
            logger.info(f"scored metrics pending ({why}): {names}")
        else:
            logger.info(f"scoring {scored} with the {backend} scorer")
            test_values.update(metrics.score(clips, test_output.prompt, scored, backend))
    checked = bounds.check(test_values, perf_spec, side="test")
    comparison_values: dict[str, float] = {}
    if reference is not None:
        compared_test = test_output
        if test_output.kind != "tensor":
            compared_test = dataclasses.replace(test_output, clips=cache.roundtrip(test_output.clips, test_output.fps))
        comparison_values = metrics.comparison(reference_output, compared_test)
        if reference.machine_spec["name"] != test.machine_spec["name"]:
            # Times from different machines say nothing about the change under test.
            comparison_values = {k: v for k, v in comparison_values.items() if not k.startswith("time.speedup")}
        checked += bounds.check(comparison_values, reference_perf_spec, side="comparison")

    # 6. Check and report.
    result.metrics = checked
    result.verdict = bounds.verdict(checked)
    if pending is not None and result.verdict == "pass":
        result.verdict = "pending"
    if generate_baseline:
        proposals = {"proposed_perf_spec.json": bounds.propose(test.perf_spec, test_values)}
        if reference is not None:
            proposals["proposed_reference_perf_spec.json"] = bounds.propose(reference_perf_spec, comparison_values)
        for name, proposal in proposals.items():
            (output_dir / name).write_text(json.dumps(proposal, indent=2) + "\n")
        result.info["proposals"] = [str(output_dir / name) for name in proposals]
        result.info["generate_baseline"] = True
        result.verdict = "pending" if pending is not None else "pass"  # a baseline run records; it does not gate


def finish_scoring(output_dir: Path) -> RunResult:
    """Score a run's pending metrics (see the module docstring) and rewrite its result.json.

    Run where the device scorer can open this host's chips: on a single host after the run's process
    has exited, or for a multi-host run on the first host once every rank has. Like `run`, it never
    raises; a failure comes back as verdict "error".
    """
    output_dir = Path(output_dir)
    result_path = output_dir / "result.json"
    try:
        result = RunResult.from_dict(json.loads(result_path.read_text()), output_dir)
    except (OSError, ValueError, KeyError) as e:
        result = RunResult(verdict="error", test_id=str(output_dir), errors=[f"cannot read {result_path}: {e}"])
        result.output_dir = output_dir
        return result
    started = time.monotonic()
    try:
        pending = json.loads((output_dir / PENDING_SCORES).read_text())
        clips = [output_dir / clip for clip in pending["clips"]]
        values = metrics.score(clips, pending["prompt"], pending["dimensions"], pending["backend"])
        checked = bounds.check(values, pending["perf_spec"], side="test")
        result.metrics = [m for m in result.metrics if m.name not in values] + checked
        if result.verdict != "error":
            result.verdict = bounds.verdict(result.metrics)
        if result.info.get("generate_baseline"):
            proposal_path = output_dir / "proposed_perf_spec.json"
            proposal = json.loads(proposal_path.read_text())
            proposal_path.write_text(json.dumps(bounds.propose(proposal, values), indent=2) + "\n")
            if result.verdict != "error":
                result.verdict = "pass"
        (output_dir / PENDING_SCORES).unlink()
        result.info.pop("pending_scoring", None)
        result.info["scored_after_run"] = {
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "commit": git_commit(),
        }
    except Exception as e:  # noqa: BLE001 -- as in run(): an "error" result, never a traceback exit
        result.verdict = "error"
        result.errors.append(f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
        logger.error(f"{result.test_id}: scoring failed: {type(e).__name__}: {e}")
    result.info["scoring_duration_s"] = round(time.monotonic() - started, 3)
    result.write(result_path)
    logger.info(f"wrote {result_path}\n{result.summary()}")
    return result


def _metric_from_dict(data: dict[str, Any]) -> bounds.MetricResult:
    value = data.get("value")
    if isinstance(value, str):  # NaN or inf, which to_dict wrote as a string
        value = float(value)
    return bounds.MetricResult(**{**data, "value": value})


def _execute(runner: Runner, mesh_device: Any) -> Output:
    """Build and run on the given mesh, on a mesh it opens and closes, or on the host for torch."""
    if not runner.is_tt:
        runner.build(None)
        try:
            return runner.run()
        finally:
            runner.close()
    if mesh_device is not None:
        runner.build(mesh_device)
        try:
            return runner.run()
        finally:
            runner.close()
    with machine.open_mesh(runner.spec.machine_spec["mesh_shape"], runner.device_params()) as opened:
        runner.build(opened)
        try:
            return runner.run()
        finally:
            runner.close()


def _save_artifacts(output: Output, output_dir: Path) -> dict[str, Any]:
    if output.kind == "tensor":
        return {}
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, clip in enumerate(output.clips):
        path = output_dir / f"output_{index}.mp4"
        try:
            cache.write_video(clip, path, output.fps)
        except Exception as e:  # noqa: BLE001 -- a missing encoder must not lose the measurements
            logger.warning(f"could not write {path}: {e}")
            continue
        paths.append(str(path))
    return {"outputs": paths} if paths else {}


def _brief(meta: dict[str, Any]) -> dict[str, Any]:
    return {k: meta[k] for k in ("commit", "created") if k in meta}
