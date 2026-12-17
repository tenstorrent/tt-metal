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
import os
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from . import bounds, cache, machine, metrics
from .output import Output
from .runner import Runner, runner_for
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
                f"`python -m models.tt_dit.tools.model_perf --score_run {self.output_dir}`"
            )
        return "\n".join(lines)


def default_output_dir(test: ReferenceFreeModelPerfSpec) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("runs") / test.id.replace("/", "__") / stamp


def source_commit() -> str | None:
    """The commit under test, as CI states it in `GITHUB_SHA`; None for a local run. The harness does not
    ask git, so it runs the same from an installed tree, a container or a checkout."""
    return os.environ.get("GITHUB_SHA") or None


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
        "commit": source_commit(),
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
    embedded = _embedding_wanted(reference_perf_spec)
    backend = metrics.scorer_backend(test.machine_spec) if scored or embedded else None

    # 2. Check the machine.
    if not is_tt_machine(test.machine_spec):
        result.info["machine"] = {"arch": test.machine_spec["arch"]}
    elif mesh_device is None:
        result.info["machine"] = machine.check(test.machine_spec)
    else:
        result.info["machine"] = machine.check_mesh(test.machine_spec, mesh_device)
    result.info["machine_spec"] = test.machine_spec

    # 3. The reference output.
    timer = metrics.EvalTimer()  # evaluation seconds, reported as eval_timings_s
    result.info["eval_timings_s"] = timer.seconds  # filled in as steps run; rounded at the end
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
            with timer("reference_load"):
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
    test_values = metrics.reference_free(test, test_output, timer, info=result.info)
    perf_spec = test.perf_spec
    pending = None
    embedding_values: dict[str, float] = {}
    if scored or embedded:
        result.info["scorer"] = backend
        with timer("scored_export"):
            clips = metrics.export_clips(test_output, output_dir / "metrics")
        reference_clips = cache.clip_paths(reference) if embedded else None
        if backend == "tt" and (mesh_device is not None or machine.is_multihost()):
            names = [metrics.scored_metric_name(dim) for dim in scored]
            pending = {
                "backend": backend,
                "prompt": test_output.prompt,
                "prompts": test_output.clip_prompts(),
                "vbench_info": test_output.clip_vbench_info(),
                "dimensions": scored,
                "clips": [str(path.relative_to(output_dir)) for path in clips],
                "reference_clips": [str(path) for path in reference_clips] if reference_clips else None,
                "perf_spec": {k: v for k, v in perf_spec.items() if k in names},
                "base_perf_spec": {k: v for k, v in perf_spec.items() if k not in names},
                "comparison_perf_spec": {
                    k: v for k, v in (reference_perf_spec or {}).items() if k in metrics.EMBEDDING_METRICS
                },
            }
            perf_spec = pending["base_perf_spec"]
            (output_dir / PENDING_SCORES).write_text(json.dumps(pending, indent=2) + "\n")
            result.info["pending_scoring"] = {"metrics": names, "file": str(output_dir / PENDING_SCORES)}
            why = "the caller holds the mesh" if mesh_device is not None else "multi-host run"
            logger.info(f"scored metrics pending ({why}): {names}")
        else:
            logger.info(f"scoring {scored} {'and embeddings ' if embedded else ''}with the {backend} scorer")
            per_clip: list[dict[str, float]] = []
            with timer(f"scored ({backend}): {', '.join(scored + (['embeddings'] if embedded else []))}"):
                values = metrics.score(
                    clips,
                    test_output.clip_prompts(),
                    scored,
                    backend,
                    test_output.clip_vbench_info(),
                    per_clip,
                    reference_clips,
                )
            embedding_values = {k: v for k, v in values.items() if k in metrics.EMBEDDING_METRICS}
            test_values.update({k: v for k, v in values.items() if k not in metrics.EMBEDDING_METRICS})
            result.info["per_clip_scores"] = _per_clip_info(test_output, per_clip)
    checked = bounds.check(test_values, perf_spec, side="test")
    comparison_values: dict[str, float] = {}
    if reference is not None:
        compared_test = test_output
        if test_output.kind != "tensor":
            with timer("roundtrip"):
                compared_test = dataclasses.replace(
                    test_output, clips=cache.roundtrip(test_output.clips, test_output.fps)
                )
        comparison_values = metrics.comparison(reference_output, compared_test, reference_perf_spec, timer)
        comparison_values.update(embedding_values)
        if reference.machine_spec["name"] != test.machine_spec["name"]:
            # Times from different machines say nothing about the change under test.
            comparison_values = {k: v for k, v in comparison_values.items() if not k.startswith("time.speedup")}
        checked += bounds.check(comparison_values, reference_perf_spec, side="comparison")

    # 6. Check and report.
    result.info["eval_timings_s"] = timer.rounded()
    logger.info(f"evaluation seconds: {result.info['eval_timings_s']}")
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
        timer = metrics.EvalTimer()
        reference_clips = [Path(p) for p in pending["reference_clips"]] if pending.get("reference_clips") else None
        per_clip: list[dict[str, float]] = []
        with timer(f"scored ({pending['backend']}): {', '.join(pending['dimensions'])}"):
            values = metrics.score(
                clips,
                pending.get("prompts") or pending["prompt"],
                pending["dimensions"],
                pending["backend"],
                pending.get("vbench_info"),
                per_clip,
                reference_clips,
            )
        embedding_values = {k: values.pop(k) for k in list(values) if k in metrics.EMBEDDING_METRICS}
        result.info["per_clip_scores"] = [
            {**clip, **scores}
            for clip, scores in zip(_clips_info(pending.get("prompts"), pending.get("vbench_info")), per_clip)
        ]
        timings = {k: v for k, v in result.info.get("eval_timings_s", {}).items() if k != "total"}
        timings.update(timer.seconds)
        merged = metrics.EvalTimer()
        merged.seconds = timings
        result.info["eval_timings_s"] = merged.rounded()
        checked = bounds.check(values, pending["perf_spec"], side="test")
        checked += bounds.check(embedding_values, pending.get("comparison_perf_spec", {}), side="comparison")
        replaced = {(m.name, m.side) for m in checked}
        result.metrics = [m for m in result.metrics if (m.name, m.side) not in replaced] + checked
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
            "commit": source_commit(),
        }
    except Exception as e:  # noqa: BLE001 -- as in run(): an "error" result, never a traceback exit
        result.verdict = "error"
        result.errors.append(f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
        logger.error(f"{result.test_id}: scoring failed: {type(e).__name__}: {e}")
    result.info["scoring_duration_s"] = round(time.monotonic() - started, 3)
    result.write(result_path)
    logger.info(f"wrote {result_path}\n{result.summary()}")
    return result


def _embedding_wanted(reference_perf_spec: dict[str, Bounds] | None) -> bool:
    """Whether the reference perf_spec bounds a paired embedding metric, which the scorer computes."""
    return any(name in metrics.EMBEDDING_METRICS for name in reference_perf_spec or {})


def _spec_clips(test: ReferenceFreeModelPerfSpec, count: int) -> tuple[list[str | None], list[dict | None]]:
    """Each clip's prompt and VBench prompt entry from the test config, as the runner orders them:
    prompt-major, each prompt with every seed."""
    from .spec import resolve_json, resolve_text

    inputs = test.input_spec
    if "prompts" not in inputs:
        return [resolve_text(inputs.get("prompt"))] * count, [None] * count
    per_prompt = max(1, count // len(resolve_json(inputs["prompts"])))
    entries = [e for e in resolve_json(inputs["prompts"]) for _ in range(per_prompt)]
    if len(entries) != count:
        raise SpecError(f"{len(entries)} prompt-seed pairs in the config for {count} saved clips")
    return [e["text"] for e in entries], [e.get("vbench") for e in entries]


def _spec_text_targets(test: ReferenceFreeModelPerfSpec, count: int) -> list[list[str] | None]:
    """Each clip's `text_targets` from the test config's prompts, in `_spec_clips` order."""
    from .spec import resolve_json

    inputs = test.input_spec
    if "prompts" not in inputs:
        return [None] * count
    entries = resolve_json(inputs["prompts"])
    per_prompt = max(1, count // len(entries))
    return [e.get("text_targets") for e in entries for _ in range(per_prompt)][:count]


def _clips_info(prompts: list[str | None] | None, vbench_info: list[dict | None] | None) -> list[dict[str, Any]]:
    """Per clip, what identifies it in per_clip_scores: its VBench prompt and dimensions, else its prompt."""
    out = []
    for index, prompt in enumerate(prompts or []):
        info = (vbench_info or [None] * len(prompts))[index]
        if info is not None:
            out.append({"clip": index, "vbench_prompt": info["prompt_en"], "dimension": info.get("dimension", [])})
        else:
            out.append({"clip": index, "prompt": prompt})
    return out


def _per_clip_info(output: Output, per_clip: list[dict[str, float]]) -> list[dict[str, Any]]:
    return [
        {**clip, **scores}
        for clip, scores in zip(_clips_info(output.clip_prompts(), output.clip_vbench_info()), per_clip)
    ]


def _host_metric(name: str) -> bool:
    """Not a time and not a scored (VBench, CLIP) metric."""
    return not name.startswith("time.") and name != metrics.CLIP and not name.startswith(metrics.VBENCH_PREFIX)


def rescore(
    output_dir: Path,
    test: ReferenceFreeModelPerfSpec,
    reference: ReferenceFreeModelPerfSpec | None = None,
    reference_perf_spec: dict[str, Bounds] | None = None,
    overwrite: bool = False,
) -> RunResult:
    """Add the metrics a finished run lacks, computed from its saved clips with the specs as they are
    now, and rewrite its result.json. For adding a metric to runs already made, without rerunning the
    model.

    Every metric but the times can be added. Host metrics need no device; scored (VBench, CLIP) metrics
    use the scorer the harness would (`metrics.scorer_backend`), on the clips the run scored
    (`metrics/scored_<i>.mp4`) when it kept them. Metrics the run already has keep their values unless
    `overwrite`: the run measured reference-free metrics on its raw frames, and the saved
    `output_<i>.mp4` are those frames after the reference cache's MP4 encode, so a recomputed value
    moves slightly (sanity.std by ~0.4% on Wan2.2 480p). Like `run`, it never raises; a failure is
    verdict "error".
    """
    output_dir = Path(output_dir)
    result_path = output_dir / "result.json"
    try:
        result = RunResult.from_dict(json.loads(result_path.read_text()), output_dir)
    except (OSError, ValueError, KeyError) as e:
        result = RunResult(verdict="error", test_id=str(output_dir), errors=[f"cannot read {result_path}: {e}"])
        result.output_dir = output_dir
        return result
    timer = metrics.EvalTimer()
    try:
        if (reference is None) != (reference_perf_spec is None):
            raise SpecError("a reference config and a reference perf_spec go together")
        paths = result.info.get("artifacts", {}).get("outputs", [])
        if not paths:
            raise SpecError(f"{output_dir} saved no clips (output_spec.save was off), so it cannot be rescored")
        with timer("test_load"):
            clips = [cache.read_video(Path(path)) for path in paths]
        test_output = Output(
            kind=test.output_spec.get("kind", "video"), clips=clips, text_targets=_spec_text_targets(test, len(clips))
        )
        have = {(m.name, m.side) for m in result.metrics if m.value is not None}

        def new(name: str, side: str) -> bool:
            return not name.startswith("time.") and (overwrite or (name, side) not in have)

        skip = set() if overwrite else {name for name, side in have if side == "test"}
        values = {
            k: v
            for k, v in metrics.reference_free(test, test_output, timer, skip=skip, info=result.info).items()
            if _host_metric(k) and new(k, "test")
        }
        scored = [dim for dim in metrics.scored_dimensions(test) if new(metrics.scored_metric_name(dim), "test")]
        embedded = reference is not None and any(
            new(k, "comparison") for k in reference_perf_spec or {} if k in metrics.EMBEDDING_METRICS
        )
        embedding_values: dict[str, float] = {}
        if scored or embedded:
            backend = metrics.scorer_backend(test.machine_spec)
            kept = sorted((output_dir / "metrics").glob("scored_*.mp4"), key=lambda p: int(p.stem.split("_")[-1]))
            if len(kept) != len(clips):
                with timer("scored_export"):
                    kept = metrics.export_clips(test_output, output_dir / "metrics")
            prompts, vbench_info = _spec_clips(test, len(clips))
            per_clip: list[dict[str, float]] = []
            with timer(f"scored ({backend}): {', '.join(scored + (['embeddings'] if embedded else []))}"):
                scores = metrics.score(
                    kept,
                    prompts,
                    scored,
                    backend,
                    vbench_info,
                    per_clip,
                    cache.clip_paths(reference) if embedded else None,
                )
            embedding_values = {k: scores.pop(k) for k in list(scores) if k in metrics.EMBEDDING_METRICS}
            values.update(scores)
            # Merged into what the run already recorded per clip: a rescore adds scores, it does not drop them.
            old = result.info.get("per_clip_scores") or []
            result.info["per_clip_scores"] = [
                {**(old[i] if i < len(old) else {}), **c, **s}
                for i, (c, s) in enumerate(zip(_clips_info(prompts, vbench_info), per_clip))
            ]
        checked = bounds.check(values, {k: b for k, b in test.perf_spec.items() if new(k, "test")}, side="test")
        comparison_values: dict[str, float] = {}
        wanted = [k for k in (reference_perf_spec or {}) if k != "note" and not k.startswith("time.")]
        if reference is not None and (overwrite or any(new(k, "comparison") for k in wanted)):
            # Only when the reference perf_spec names a metric the run lacks: the paired metrics are
            # computed together, and LPIPS alone costs seconds per clip.
            with timer("reference_load"):
                reference_output, _ = cache.load(reference)
            requested = wanted if overwrite else [k for k in wanted if new(k, "comparison")]
            comparison_values = metrics.comparison(reference_output, test_output, requested, timer)
            comparison_values = {
                k: v for k, v in comparison_values.items() if not k.startswith("time.") and new(k, "comparison")
            }
        comparison_values.update({k: v for k, v in embedding_values.items() if new(k, "comparison")})
        if comparison_values:
            comparison_spec = {k: b for k, b in reference_perf_spec.items() if new(k, "comparison")}
            checked += bounds.check(comparison_values, comparison_spec, side="comparison")
        replaced = {(m.name, m.side) for m in checked}
        result.metrics = [m for m in result.metrics if (m.name, m.side) not in replaced] + checked
        if result.verdict != "error":
            result.verdict = bounds.verdict(result.metrics)
            if result.verdict == "pass" and (output_dir / PENDING_SCORES).is_file():
                result.verdict = "pending"
        if result.info.get("generate_baseline"):
            for name, new_values in (
                ("proposed_perf_spec.json", values),
                ("proposed_reference_perf_spec.json", comparison_values),
            ):
                proposal_path = output_dir / name
                if proposal_path.is_file() and new_values:
                    proposal = json.loads(proposal_path.read_text())
                    proposal_path.write_text(json.dumps(bounds.propose(proposal, new_values), indent=2) + "\n")
            if result.verdict == "fail":
                result.verdict = "pass"  # a baseline run records; it does not gate
        result.info["rescored"] = {
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "commit": source_commit(),
            "metrics": sorted({*values, *comparison_values}),
        }
    except Exception as e:  # noqa: BLE001 -- as in run(): an "error" result, never a traceback exit
        result.verdict = "error"
        result.errors.append(f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
        logger.error(f"{result.test_id}: rescoring failed: {type(e).__name__}: {e}")
    result.info["rescore_eval_timings_s"] = timer.rounded()
    logger.info(f"rescore evaluation seconds: {result.info['rescore_eval_timings_s']}")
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
