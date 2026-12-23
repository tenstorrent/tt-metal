# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Running perf specs, and comparing two saved runs.

The public entry points are compositions of step functions, each of which can also be called on its own:

- `run(test, reference)`: one `ReferenceFreeModelPerfSpec`, optionally with a `ReferenceBasedModelPerfSpec`
  comparing it with a reference, to a pass, fail or error and a result.json. The shell
  (`tools/model_perf.py`), the models e2e pytest and an agent go through it. In order: `validate`,
  `check_machine`, `get_reference` (from the cache, or rerun with `rerun_reference`), `run_model` for the
  test, then with the device closed `save_run`, `score_reference_free`, `score_comparison` and
  `finish_result`.
- `compare_results(reference_dir, test_dir, reference_perf_spec)` needs no device: `load_run` on two saved
  run directories (a cached reference is one too), `score_comparison` and `finish_result`. Its verdict
  covers the comparison bounds only.

Every run directory keeps `meta.json` and the outputs (`save_run`). Comparison metrics read exact outputs:
lossless frames, a tensor in its own dtype.

The harness runs on one host: it opens the model's mesh, closes it, then scores. The device VBench/CLIP
scorer opens a mesh of its own on the same chips, which is why it comes after. Multi-host machines
(`UNSUPPORTED_SYSTEMS`) are refused by `validate`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import shutil
import tempfile
import time
import traceback
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from . import bounds, cache, machine, metrics
from .output import Output
from .runner import Runner, runner_for
from .spec import Bounds, ReferenceBasedModelPerfSpec, ReferenceFreeModelPerfSpec, SpecError, is_tt_machine

EXIT_CODES = {"pass": 0, "fail": 1, "error": 2}
# TODO: multi-host machines (a quad Galaxy). Every rank runs the model, so only rank 0 may save, score and
# write result.json, after a barrier; and the device scorer cannot open rank 0's chips while the other
# ranks hold theirs, so scoring has to wait until every rank has exited.
UNSUPPORTED_SYSTEMS = {"quad_galaxy": "a quad Galaxy runs on several hosts"}
PROPOSED_REFERENCE = "proposed_reference"


@dataclass
class RunResult:
    verdict: str  # "pass", "fail" or "error"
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
        return "\n".join(lines)


def default_output_dir(test: ReferenceFreeModelPerfSpec) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("runs") / test.id.replace("/", "__") / stamp


def source_commit() -> str | None:
    """The commit under test, as CI states it in `GITHUB_SHA`; None for a local run. The harness does not
    ask git, so it runs the same from an installed tree, a container or a checkout."""
    return os.environ.get("GITHUB_SHA") or None


@dataclass
class ModelOutput:
    """What `run_model` (or `load_run`) gives: a spec's output and the accuracy mode it resolved to."""

    spec: ReferenceFreeModelPerfSpec
    output: Output
    accuracy_mode_resolved: dict[str, Any] | None = None


@dataclass
class Scores:
    """Metric values and their bounds checked, and the scorer that computed any VBench/CLIP metrics."""

    values: dict[str, float]
    checked: list[bounds.MetricResult]
    scorer: str | None = None


# ----------------------------------------------------------------------------- entry points


def run(
    test: ReferenceFreeModelPerfSpec,
    reference: ReferenceBasedModelPerfSpec | None = None,
    *,
    rerun_reference: bool = False,
    generate_baseline: bool = False,
    output_dir: Path | None = None,
) -> RunResult:
    """Run `test`, optionally compared with a reference as `reference` says (its `test_model_spec` is
    `test`), and write `<output_dir>/result.json`.

    It opens the test config's `machine_spec.mesh_shape` itself, and closes it before scoring. Never raises for a bad config, wrong machine, missing reference or a crash:
    those come back as verdict "error" with `errors` saying which.
    """
    reference_model = reference.reference_model_spec if reference else None
    result = RunResult(verdict="error", test_id=test.id, reference_id=reference_model.id if reference_model else None)
    result.output_dir = Path(output_dir) if output_dir is not None else default_output_dir(test)
    result.info = {
        "commit": source_commit(),
        "started": _now(),
        "test_config": test.source,
        "reference_config": reference_model.source if reference_model else None,
        "reference_perf_spec": reference.source if reference else None,
        "notes": {
            k: v
            for k, v in {"test": test.note, "reference": reference_model.note if reference_model else None}.items()
            if v
        },
    }
    with _recorded(result):
        validate(test, reference)
        result.info["machine"] = check_machine(test)
        result.info["machine_spec"] = test.machine_spec
        reference_output = None
        if reference is not None:
            reference_output, result.info["reference_source"] = get_reference(
                reference, rerun=rerun_reference, commit=result.info["commit"]
            )
        logger.info(f"running test {test.id}")
        test_output = run_model(test)
        result.info["accuracy_mode_resolved"] = {"test": test_output.accuracy_mode_resolved}

        # Metrics with the device closed.
        try:
            save_run(test_output, result.output_dir, _run_meta(result))
            if test_output.output.kind != "tensor":
                result.info["artifacts"] = {
                    "outputs": [
                        str(result.output_dir / f"output_{i}.mp4") for i in range(len(test_output.output.clips))
                    ]
                }
        except Exception as e:  # noqa: BLE001 -- a missing encoder must not lose the measurements
            logger.warning(f"could not save the outputs to {result.output_dir}: {e}")
        reference_free_test_scores = score_reference_free(test, test_output.output, result.output_dir)
        if reference_free_test_scores.scorer is not None:
            result.info["scorer"] = reference_free_test_scores.scorer
        scores = [reference_free_test_scores]
        proposals = {"proposed_perf_spec.json": bounds.propose(test.perf_spec, reference_free_test_scores.values)}
        if reference is not None:
            reference_based_test_scores = score_comparison(reference, reference_output.output, test_output.output)
            scores.append(reference_based_test_scores)
            proposals.update(_proposed_reference(reference, reference_based_test_scores))
        finish_result(result, scores, proposals=proposals if generate_baseline else None)
    return result


def compare_results(
    reference_dir: Path,
    test_dir: Path,
    reference_perf_spec: dict[str, Bounds],
    *,
    generate_baseline: bool = False,
    output_dir: Path | None = None,
) -> RunResult:
    """Compare two saved runs, without a device, and write `<output_dir>/result.json`.

    Either directory is one `run` wrote, or a cache entry. The verdict is the comparison bounds' only:
    each run's own reference-free verdict is in its own result.json. The default `output_dir` is
    `<test_dir>/vs_<reference_dir name>/`. Never raises; see `run`.
    """
    reference_dir, test_dir = Path(reference_dir), Path(test_dir)
    result = RunResult(verdict="error", test_id=str(test_dir), reference_id=str(reference_dir))
    result.output_dir = Path(output_dir) if output_dir is not None else test_dir / f"vs_{reference_dir.name}"
    result.info = {
        "commit": source_commit(),
        "started": _now(),
        "test_run": str(test_dir),
        "reference_run": str(reference_dir),
    }
    with _recorded(result):
        reference_output, reference_meta = load_run(reference_dir)
        test_output, test_meta = load_run(test_dir)
        result.test_id, result.reference_id = test_output.spec.id, reference_output.spec.id
        reference = ReferenceBasedModelPerfSpec(reference_output.spec, test_output.spec, reference_perf_spec)
        result.info["reference_source"] = {"from": "run", "path": str(reference_dir), **_brief(reference_meta)}
        result.info["test_source"] = {"from": "run", "path": str(test_dir), **_brief(test_meta)}
        result.info["accuracy_mode_resolved"] = {
            "reference": reference_output.accuracy_mode_resolved,
            "test": test_output.accuracy_mode_resolved,
        }
        reference_based_test_scores = score_comparison(reference, reference_output.output, test_output.output)
        proposals = _proposed_reference(reference, reference_based_test_scores)
        finish_result(result, [reference_based_test_scores], proposals=proposals if generate_baseline else None)
    return result


@contextlib.contextmanager
def _recorded(result: RunResult) -> Iterator[RunResult]:
    """Record the steps run inside it into `result`: an exception becomes verdict "error" with its
    traceback in `errors` (it is not re-raised), `duration_s` is the time spent inside, and
    `<result.output_dir>/result.json` is written however the block ends."""
    started = time.monotonic()
    try:
        yield result
    except Exception as e:  # noqa: BLE001 -- every failure becomes an "error" result, never a traceback exit
        result.verdict = "error"
        result.errors.append(f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
        logger.error(f"{result.test_id}: {type(e).__name__}: {e}")
    finally:
        result.info["duration_s"] = round(time.monotonic() - started, 3)
        result.write(result.output_dir / "result.json")
        logger.info(f"wrote {result.output_dir / 'result.json'}\n{result.summary()}")


# ----------------------------------------------------------------------------- steps


def validate(test: ReferenceFreeModelPerfSpec, reference: ReferenceBasedModelPerfSpec | None = None) -> None:
    """Raise `SpecError` (or `MetricError`) for anything that cannot run, before touching a device: a
    machine this harness does not support yet, a reference made for another test, a missing runner,
    unknown metrics, an unknown scorer. That the two sides can be compared was checked when `reference`
    was built."""
    for spec in (test, reference.reference_model_spec if reference else None):
        why = spec and UNSUPPORTED_SYSTEMS.get(spec.machine_spec.get("system"))
        if why:
            raise SpecError(
                f"{spec.machine_spec['name']}: this harness does not support quad Galaxy machines yet ({why})"
            )
    if reference is not None:
        if reference.test_model_spec.identity() != test.identity():
            raise SpecError(f"the reference spec is for {reference.test_model_spec.id}, not {test.id}")
        runner_for(reference.reference_model_spec)
    runner_for(test)
    if metrics.check_requested(test):
        metrics.scorer_backend(test.machine_spec)


def check_machine(spec: ReferenceFreeModelPerfSpec) -> dict[str, Any]:
    """This machine checked against `spec.machine_spec`; raises if it does not match."""
    if not is_tt_machine(spec.machine_spec):
        return {"arch": spec.machine_spec["arch"]}
    return machine.check(spec.machine_spec)


def run_model(spec: ReferenceFreeModelPerfSpec) -> ModelOutput:
    """Build and run `spec`'s model, on a mesh it opens and closes, or on the host for torch. The output is
    on the host."""
    runner = runner_for(spec)
    output = _execute(runner)
    return ModelOutput(spec, output, runner.resolved_accuracy_mode())


def save_run(model_output: ModelOutput, directory: Path, meta: dict[str, Any] | None = None) -> Path:
    """Write `meta.json` and the outputs into `directory`, so `load_run` can read them back: exact frames
    (`output_<i>.mkv`) and an `output_<i>.mp4` to watch for video and image, `output.pt` for a tensor."""
    spec = model_output.spec
    meta = {
        **(meta or {}),
        "machine_spec": spec.machine_spec,
        "accuracy_mode_resolved": model_output.accuracy_mode_resolved,
    }
    return cache.save_output(directory, spec, model_output.output, meta)


def load_run(directory: Path) -> tuple[ModelOutput, dict[str, Any]]:
    """A saved run (or cache entry) as `save_run` wrote it, and its meta. The spec comes back without its
    bounds: meta.json keeps only its identity."""
    directory = Path(directory)
    output, meta = cache.load_output(directory)
    spec = ReferenceFreeModelPerfSpec.from_dict(
        {**meta["spec"], "perf_spec": {}}, source=str(directory / "meta.json"), recorded=True
    )
    return ModelOutput(spec, output, meta.get("accuracy_mode_resolved")), meta


def get_reference(
    reference: ReferenceBasedModelPerfSpec,
    *,
    rerun: bool = False,
    commit: str | None = None,
) -> tuple[ModelOutput, dict[str, Any]]:
    """The reference model's output and where it came from: the cache, or with `rerun` a fresh run, stored
    in the cache and read back from it (as later runs will read it)."""
    test, reference = reference.test_model_spec, reference.reference_model_spec
    directory = cache.entry_dir(reference)
    if not rerun:
        try:
            cached, meta = load_run(directory)
        except cache.OutputNotSaved as e:
            raise cache.ReferenceNotCached(
                f"no usable cached reference for {reference.id}: {e}; run once with --rerun_reference"
            ) from e
        return cached, {"from": "cache", "path": str(directory), **_brief(meta)}
    if is_tt_machine(reference.machine_spec) and reference.machine_spec["name"] != test.machine_spec["name"]:
        raise machine.MachineMismatch(
            f"cannot rerun reference on {reference.machine_spec['name']} from a "
            f"{test.machine_spec['name']} run; run it on its own machine"
        )
    logger.info(f"running reference {reference.id}")
    reference_output = run_model(reference)
    meta = {"commit": commit, "created": _now()}
    _save_replacing(reference_output, directory, meta)
    stored, _ = load_run(directory)
    return stored, {"from": "run", "path": str(directory), **_brief(meta)}


def _save_replacing(model_output: ModelOutput, directory: Path, meta: dict[str, Any]) -> None:
    """`save_run` into a staging directory beside `directory`, then swap it in by two renames: the old entry
    moves aside, the new one takes its place, and only then is the old one deleted.

    A write that fails keeps the old entry. A reader sees the whole old entry or the whole new one, never
    half of either; between the two renames, for an instant, it finds none (`ReferenceNotCached`). A
    process killed between them leaves the old entry intact as `.<name>.old.*` beside it.
    """
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{directory.name}.", dir=directory.parent))
    try:
        save_run(model_output, staging, meta)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    old = None
    if directory.exists():
        old = directory.with_name(f".{directory.name}.old.{os.getpid()}.{time.time_ns()}")
        directory.rename(old)
    try:
        staging.rename(directory)
    except BaseException:
        if old is not None:
            old.rename(directory)
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)


def score_reference_free(spec: ReferenceFreeModelPerfSpec, output: Output, output_dir: Path) -> Scores:
    """The reference-free metrics `spec` asks for, checked against `spec.perf_spec`. Scored metrics
    (VBench, CLIP) export the clips under `<output_dir>/metrics/` and score them; with the device scorer,
    the model's mesh must be closed."""
    values = metrics.reference_free(spec, output)
    scored = metrics.scored_dimensions(spec)
    if not scored:
        return Scores(values, bounds.check(values, spec.perf_spec, side="test"))
    backend = metrics.scorer_backend(spec.machine_spec)
    clips = metrics.export_clips(output, output_dir / "metrics")
    logger.info(f"scoring {scored} with the {backend} scorer")
    values.update(metrics.score(clips, output.prompt, scored, backend))
    return Scores(values, bounds.check(values, spec.perf_spec, side="test"), backend)


def score_comparison(reference: ReferenceBasedModelPerfSpec, reference_output: Output, test_output: Output) -> Scores:
    """`reference`'s comparison metrics, on exact outputs, checked against its perf_spec. Speedups are
    dropped when the two ran on different machines."""
    values = metrics.comparison(reference_output, test_output)
    if reference.reference_model_spec.machine_spec["name"] != reference.test_model_spec.machine_spec["name"]:
        # Times from different machines say nothing about the change under test.
        values = {k: v for k, v in values.items() if not k.startswith("time.speedup")}
    return Scores(values, bounds.check(values, reference.perf_spec, side="comparison"))


def _proposed_reference(reference: ReferenceBasedModelPerfSpec, reference_based_test_scores: Scores) -> dict[str, Any]:
    """`reference` with its perf_spec proposed from `reference_based_test_scores`, as the files of a
    `proposed_reference/` folder: copied to `vs_<name>/` beside the test config, it is the reference-based
    spec."""
    proposed = dataclasses.replace(
        reference, perf_spec=bounds.propose(reference.perf_spec, reference_based_test_scores.values)
    )
    return {f"{PROPOSED_REFERENCE}/{name}": data for name, data in proposed.files().items()}


def finish_result(result: RunResult, scores: list[Scores], *, proposals: dict[str, Any] | None = None) -> None:
    """Set `result`'s metrics and verdict from `scores`. With `proposals` (generate_baseline: relative
    path -> JSON), write them under result.json's directory and pass: a baseline run records, it does not
    gate."""
    result.metrics = [m for s in scores for m in s.checked]
    result.verdict = bounds.verdict(result.metrics)
    if proposals is not None:
        for name, proposal in proposals.items():
            path = result.output_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(proposal, indent=2, default=list) + "\n")
        result.info["proposals"] = [str(result.output_dir / name) for name in proposals]
        result.info["generate_baseline"] = True
        result.verdict = "pass"


def _execute(runner: Runner) -> Output:
    """Build and run on a mesh it opens and closes, or on the host for torch."""
    if not runner.is_tt:
        runner.build(None)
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


def _run_meta(result: RunResult) -> dict[str, Any]:
    return {"commit": result.info.get("commit"), "created": _now(), "machine": result.info.get("machine")}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _brief(meta: dict[str, Any]) -> dict[str, Any]:
    return {k: meta[k] for k in ("commit", "created") if k in meta}
