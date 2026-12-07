# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Command line tools for perf results, used outside pytest.

update downloads a CI run's measurements.json artifacts and updates goldens from them. report compares a
measurements.json with its golden, or with another run.

  python -m tests.perf update --from-run <run-id> [--suite NAME] [--environment ENV] [--force]
  python -m tests.perf update --from-run <run-id> --confirm-with-run <run-id> --ci-bot [--summary-out FILE]
  python -m tests.perf report measurements.json [base_measurements.json] [--all]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from tests.perf import compare as cmp
from tests.perf import golden as golden_io
from tests.perf import report, session, update
from tests.perf.golden import Environment, Golden
from tests.perf.registry import load as load_registry

ARTIFACT_PATTERN = "perf_results_*"


def _download_run(run_id: int, dest: Path) -> list[Path]:
    # The run id is parsed as an int and the command has no shell, so no outside text reaches the command line.
    command = ["gh", "run", "download", str(int(run_id)), "--pattern", ARTIFACT_PATTERN, "--dir", str(dest)]
    subprocess.run(command, check=True, shell=False)
    return sorted(dest.rglob("measurements.json"))


def _load_run(run_id: int, suite: str | None, environment: str | None) -> list[session.Record]:
    with tempfile.TemporaryDirectory() as tmp:
        records = [session.Record.load(p) for p in _download_run(run_id, Path(tmp))]
    return [
        r
        for r in records
        if (suite is None or r.suite == suite) and (environment is None or r.environment == environment)
    ]


def _format(value: float | None) -> str:
    return "-" if value is None else f"{value:.4g}"


def _summary_markdown(rows: list[tuple[str, str, cmp.CaseResult, float]]) -> str:
    """A table of the written values, for the golden-update pull request."""
    lines = ["| Suite | Environment | Case | Metric | Old | New | Change |", "|---|---|---|---|---:|---:|---:|"]
    for suite, environment, result, new in rows:
        change = "-" if not result.golden else f"{(new / result.golden - 1) * 100:+.1f}%"
        lines.append(
            f"| {suite} | {environment} | `{result.case}` | {result.metric} | {_format(result.golden)} "
            f"| {_format(new)} | {change} |"
        )
    return "\n".join(lines) + "\n"


def cmd_update(args) -> int:
    if args.ci_bot and args.force:
        print("--ci-bot cannot be combined with --force; regressions, new and missing cases need a person")
        return 1
    update.refuse_in_ci(ci_bot=args.ci_bot)
    suites = load_registry()
    records = _load_run(args.from_run, args.suite, args.environment)
    if not records:
        print(f"run {args.from_run} has no perf records" + (f" for suite {args.suite}" if args.suite else ""))
        return 1
    confirming = {}
    if args.confirm_with_run is not None:
        confirming = {
            (r.suite, r.environment): r for r in _load_run(args.confirm_with_run, args.suite, args.environment)
        }
    # All records are applied to in-memory goldens first, so one refusal leaves every golden file untouched.
    goldens: dict[str, Golden] = {}
    refused_any = False
    rows = []
    for record in records:
        suite = suites[record.suite]
        if args.ci_bot and not suite.policy.enforce:
            print(f"{record.suite}/{record.environment}: skipped; the CI bot does not update report-only suites")
            continue
        golden, comparison = session.evaluate(record, suite, goldens.get(suite.name))
        goldens[suite.name] = golden
        session.publish(record, suite, golden, comparison, show_all=False)
        if args.confirm_with_run is not None:
            other = confirming.get((record.suite, record.environment))
            if other is None:
                print(f"{record.suite}/{record.environment}: refused: run {args.confirm_with_run} has no record of it")
                refused_any = True
                continue
            _, other_comparison = session.evaluate(other, suite, golden)
            comparison = update.keep_confirmed_stale(comparison, other_comparison)
        try:
            plan = session.update_golden(
                record,
                suite,
                golden,
                comparison,
                force=args.force,
                source=f"CI run {args.from_run}",
                save=False,
                ci_bot=args.ci_bot,
            )
        except update.UpdateRefused as refused:
            print(f"{record.suite}/{record.environment}: refused: {refused}")
            refused_any = True
            continue
        cases = golden.environments[record.environment].cases if plan.written else {}
        rows += [(record.suite, record.environment, r, cases[r.case][r.metric]) for r in plan.written]
    if refused_any:
        print("No golden files were written. Fix the refusals above, or pass --force to accept them.")
        return 1
    for name, golden in goldens.items():
        golden_io.save(golden, suites[name].golden)
    print(f"Saved {len(goldens)} golden files.")
    if args.summary_out:
        args.summary_out.write_text(_summary_markdown(rows))
    return 0


def cmd_report(args) -> int:
    run = session.Record.load(args.run)
    suites = load_registry()
    suite = suites.get(run.suite)
    policy = suite.policy if suite else cmp.Policy(regression_pct=5, improvement_pct=5)
    units = {name: spec.unit for name, spec in run.metrics.items()}
    if args.base is None:
        if suite is None:
            print(f"unknown suite {run.suite}; pass a base measurements.json to compare against")
            return 1
        golden, comparison = session.evaluate(run, suite)
        env = golden.environments.get(run.environment)
        print(
            report.render(
                f"{run.suite} / {run.environment}",
                comparison,
                units,
                context=run.context,
                golden_context=env.context if env else {},
                show_all=args.all,
            )
        )
        return 0
    base = session.Record.load(args.base)
    baseline = Golden(
        suite=run.suite,
        environments={
            run.environment: Environment(
                metrics=base.metrics, repetitions=base.repetitions, context=base.context, cases=base.cases
            )
        },
    )
    comparison = cmp.compare(
        run.cases,
        baseline,
        run.environment,
        run.metrics,
        policy,
        errors=run.errors,
        case_filter=run.case_filter,
        repetitions=run.repetitions,
    )
    print(
        report.render(
            f"{run.suite}: {args.run} vs {args.base}",
            comparison,
            units,
            context=run.context,
            golden_context=base.context,
            show_all=args.all,
            baseline_label="base",
        )
    )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tests.perf", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    up = sub.add_parser("update", help="update goldens from a CI run's perf artifacts")
    up.add_argument("--from-run", required=True, type=int, help="GitHub Actions run id")
    up.add_argument("--suite", help="only update this suite")
    up.add_argument("--environment", help="only update this environment")
    up.add_argument("--force", action="store_true", help="accept regressions, new and missing cases")
    up.add_argument(
        "--ci-bot",
        action="store_true",
        help="allow running in CI for the golden-update bot; cannot force and skips report-only suites",
    )
    up.add_argument(
        "--confirm-with-run", type=int, help="only write improvements that this other run also measured"
    )
    up.add_argument("--summary-out", type=Path, help="write a markdown table of the written values here")
    up.set_defaults(func=cmd_update)
    rep = sub.add_parser("report", help="compare a run against its golden, or against another run")
    rep.add_argument("run", type=Path)
    rep.add_argument("base", type=Path, nargs="?")
    rep.add_argument("--all", action="store_true", help="list every case")
    rep.set_defaults(func=cmd_report)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except update.UpdateRefused as refused:
        print(refused)
        return 1


if __name__ == "__main__":
    sys.exit(main())
