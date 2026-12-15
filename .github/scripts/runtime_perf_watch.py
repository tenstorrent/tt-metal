#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Watches the scheduled (Runtime) Performance Tests runs on main.

  classify  compares a run's perf results, and the previous run's, with the goldens on main and writes
            decision.json: which suites regressed in both runs, which recovered, which have the same cases
            faster than their golden (STALE) in both, and which no longer have STALE cases.
  act       opens, updates and closes one issue per regressed suite and environment, starts a bisect on a
            perf runner for a new one, and alerts Slack. Once the bisect has named a culprit and nobody acted
            within the grace period, it starts the autofix agent in fix mode. For STALE cases it opens, updates and closes a
            separate issue with the command a person runs to update the golden; golden updates never run in
            CI. With --dry-run it only reports what it would do, including the text of each issue.
  health    alerts Slack when no scheduled perf run passed in the last day, or when a runtime unit,
            integration or sanity run never started.
  metrics   summarizes green runs, time to detect, and autofix PR outcomes.
  autofix-gate  checks, by rules, whether a drafted autofix PR is easy enough to verify.

Used by .github/workflows/runtime-perf-watch.yaml. A regression or STALE case must repeat in two runs in a row,
so one noisy run never opens an issue.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import itertools
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import urllib.request
from collections.abc import Iterator
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tests.perf import compare as cmp  # noqa: E402
from tests.perf import registry, runner, session  # noqa: E402

PERF_WORKFLOW = "runtime-perf-tests.yaml"
BISECT_WORKFLOW = "bisect-dispatch.yaml"
ISSUE_LABEL = "runtime-perf-regression"
STALE_LABEL = "runtime-perf-golden-update"
LABEL_COLORS = {ISSUE_LABEL: "d93f0b", STALE_LABEL: "0e8a16"}
AUTOFIX_WORKFLOW = "runtime-perf-autofix-agent.yaml"
AUTOFIX_BRANCH_PREFIX = "auto/runtime-perf-autofix-"
# Paths an autofix diff may never touch: how the code is built, tested and measured in CI, and agent instructions.
PROTECTED_PATHS = re.compile(
    r"^(\.github/|\.gitmodules$|CODEOWNERS$|tests/perf/|tests/tt_metal/tt_metal/(perf_microbenchmark|jit_build)/"
    r"|tt_metal/tools/mem_bench/)|(^|/)(goldens/|\.claude/|CLAUDE(\.local)?\.md$|AGENTS\.md$)"
)
# Bisects run only where the goldens were recorded on bare metal; VM environments get the issue without one.
BISECT_RUNNERS = {"wh_n300_perf": "N300-perf", "bh_p150_perf": "P150-perf"}
BISECT_LOOKBACK_RUNS = 18
BISECT_MAX_CASES = 10
# Runs that produced no perf results, so they say nothing about performance.
NO_RESULTS = {"cancelled", "skipped", "startup_failure", "stale", None}


@dataclasses.dataclass
class Run:
    id: int
    sha: str
    conclusion: str | None
    created_at: str
    url: str

    @staticmethod
    def from_api(raw: dict) -> "Run":
        return Run(raw["id"], raw["head_sha"], raw.get("conclusion"), raw["created_at"], raw["html_url"])


@dataclasses.dataclass
class Evaluation:
    """One suite and environment of one run, compared with the golden on main."""

    suite: str
    environment: str
    gated: bool
    # A golden update without --force would be refused: a case regressed, is new, missing or errored, or the
    # setup changed.
    blocked: bool
    # (case, metric) -> {"status", "golden", "actual", "change_pct"}
    rows: dict[tuple[str, str], dict]

    def cases(self, status: str) -> set[tuple[str, str]]:
        return {key for key, row in self.rows.items() if row["status"] == status}


Key = tuple[str, str]


# ---------------------------------------------------------------- pure logic


def evaluate(records: list[session.Record], suites: dict[str, registry.Suite]) -> dict[Key, Evaluation]:
    evaluations = {}
    for record in records:
        suite = suites.get(record.suite)
        if suite is None:
            continue
        _, comparison = session.evaluate(record, suite)
        rows = {
            (r.case, r.metric): {"status": r.status, "golden": r.golden, "actual": r.actual, "change_pct": r.change_pct}
            for r in comparison.results
        }
        statuses = {r.status for r in comparison.results}
        blocked = bool(
            comparison.config_errors
            or statuses & {cmp.REGRESSION, cmp.NEW, cmp.ERROR}
            or (cmp.MISSING in statuses and not record.filtered)
        )
        evaluations[(record.suite, record.environment)] = Evaluation(
            record.suite, record.environment, suite.policy.enforce, blocked, rows
        )
    return evaluations


def case_rows(now: Evaluation, before: Evaluation, keys: set[tuple[str, str]]) -> list[dict]:
    rows = []
    for case, metric in sorted(keys):
        row = now.rows[(case, metric)]
        rows.append(
            {
                "case": case,
                "metric": metric,
                "golden": row["golden"],
                "actual": row["actual"],
                "change_pct": row["change_pct"],
                "previous_actual": before.rows[(case, metric)]["actual"],
            }
        )
    return rows


def decide(current: dict[Key, Evaluation], previous: dict[Key, Evaluation]) -> dict:
    """What the two latest runs agree on. Report-only suites never open issues."""
    regressions, recovered, stale, stale_cleared, passing = [], [], [], [], 0
    for key in sorted(current):
        now, before = current[key], previous.get(key)
        if not now.gated:
            continue
        if before is None:
            continue
        if not now.cases(cmp.STALE) and not before.cases(cmp.STALE):
            stale_cleared.append(list(key))
        both = now.cases(cmp.REGRESSION) & before.cases(cmp.REGRESSION)
        if both:
            regressions.append({"suite": key[0], "environment": key[1], "cases": case_rows(now, before, both)})
            continue
        if not now.cases(cmp.REGRESSION) and not before.cases(cmp.REGRESSION):
            recovered.append(list(key))
        faster = now.cases(cmp.STALE) & before.cases(cmp.STALE)
        if faster and not now.blocked:
            stale.append({"suite": key[0], "environment": key[1], "cases": case_rows(now, before, faster)})
        elif not now.blocked and not now.cases(cmp.STALE):
            passing += 1
    return {
        "regressions": regressions,
        "recovered": recovered,
        "stale": stale,
        "stale_cleared": stale_cleared,
        "passing": passing,
    }


def commit_range(key: Key, cases: list[str], history: list[tuple[Run, dict[Key, Evaluation]]]):
    """(last good sha, first bad sha, first bad run) for these cases, walking back from the newest run.

    Runs without results for this suite and environment are skipped. None when no passing run is found.
    """
    first_bad = None
    for run, evaluations in history:
        evaluation = evaluations.get(key)
        if evaluation is None:
            continue
        regressed = {case for case, _ in evaluation.cases(cmp.REGRESSION)}
        if regressed & set(cases):
            first_bad = run
            continue
        if first_bad is None:
            return None
        return run.sha, first_bad.sha, first_bad
    return None


def bisect_script(suite: registry.Suite, environment: str, cases: list[str], pin: str) -> str:
    """Bisect test command. The harness and golden stay at ``pin``, so only the code under test changes."""
    golden = suite.golden.relative_to(REPO_ROOT).as_posix()
    paths = f"tests/perf {shlex.quote(golden)}"
    restore = f"git reset -q HEAD -- {paths}; git checkout -q -- {paths} 2>/dev/null; git clean -fdq -- tests/perf"
    case_filter = shlex.quote(runner.exact_filter(sorted(cases)[:BISECT_MAX_CASES]))
    return "\n".join(
        [
            f"git checkout {pin} -- {paths}",
            f"trap '{restore}' EXIT",
            f"PERF_ENVIRONMENT={environment} pytest --noconftest -p tests.perf.plugin "
            f'"tests/perf/test_suites.py::test_perf[{suite.name}]" --perf-filter {case_filter}',
        ]
    )


def marker(suite: str, environment: str) -> str:
    return f"<!-- runtime-perf:{suite}:{environment} -->"


def cases_hash(rows: list[dict]) -> str:
    return hashlib.sha256("\n".join(sorted(f"{r['case']}:{r['metric']}" for r in rows)).encode()).hexdigest()[:12]


def markers_in(body: str, name: str) -> list[str]:
    return re.findall(rf"<!-- {name}:(\S+) -->", body or "")


def format_value(value: float | None) -> str:
    return "-" if value is None else f"{value:.4g}"


def grace_hours() -> int:
    return int(os.environ.get("RUNTIME_PERF_AUTOFIX_GRACE_HOURS") or 48)


def issue_title(suite: str, environment: str) -> str:
    return f"Runtime perf regression: {suite} on {environment}"


def issue_body(regression: dict, run: Run, previous: Run, first_red: str, bisects: list[str], rng) -> str:
    suite, environment = regression["suite"], regression["environment"]
    repo = os.environ.get("GITHUB_REPOSITORY", "tenstorrent/tt-metal")
    lines = [
        marker(suite, environment),
        f"<!-- runtime-perf-cases:{cases_hash(regression['cases'])} -->",
        f"<!-- runtime-perf-first-red:{first_red} -->",
        *[f"<!-- runtime-perf-bisect:{b} -->" for b in bisects],
        "",
        f"`{suite}` on `{environment}` is slower than its golden in two scheduled runs in a row.",
        f"Latest: [run {run.id}]({run.url}) at `{run.sha[:11]}`. Previous: [run {previous.id}]({previous.url}).",
        "",
        "| Case | Metric | Golden | Latest | Change | Previous run |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in regression["cases"]:
        change = "-" if row["change_pct"] is None else f"{row['change_pct']:+.1f}%"
        lines.append(
            f"| `{row['case']}` | {row['metric']} | {format_value(row['golden'])} | {format_value(row['actual'])} "
            f"| {change} | {format_value(row['previous_actual'])} |"
        )
    lines += ["", "### Commit range"]
    if rng:
        good, bad, _ = rng
        lines.append(
            f"Last good `{good[:11]}`, first red `{bad[:11]}`: https://github.com/{repo}/compare/{good}...{bad}"
        )
        if environment not in BISECT_RUNNERS:
            lines.append(f"No perf runner is set up to bisect `{environment}`, so bisect it by hand.")
    else:
        lines.append(f"No passing run in the last {BISECT_LOOKBACK_RUNS} scheduled runs, so no range to bisect.")
    lines += [
        "",
        "### What to do",
        "- Once the bisect finds the culprit commit, its author is assigned to this issue and is expected to fix or "
        "revert it.",
        f"- If nobody comments here or links a pull request within {grace_hours()} working hours "
        "(Monday to Friday) of the bisect result, an AI agent drafts a fix or revert PR for review. Label "
        "`autofix:skip` to opt out, or `autofix:now` to skip the wait.",
        "- If the slowdown is a real regression, fix or revert the culprit commit. To investigate locally, the "
        "`autodebug` and `autofix` skills of [tenstorrent/skills](https://github.com/tenstorrent/skills) take "
        "this issue's cases and the culprit as input.",
        "- If it is expected, re-baseline from a CI run after review: "
        f"`python -m tests.perf update --from-run {run.id} --suite {suite} --environment {environment} --force`.",
        "",
        "This issue is updated by `runtime-perf-watch.yaml` on every scheduled run and closed when two runs in a row "
        "pass again.",
    ]
    return "\n".join(lines) + "\n"


def stale_marker(suite: str, environment: str) -> str:
    return f"<!-- runtime-perf-stale:{suite}/{environment} -->"


def stale_issue_title(suite: str, environment: str) -> str:
    return f"[runtime perf] {suite} on {environment}: golden values need updating"


def update_command(suite: str, environment: str, run: Run, previous: Run) -> str:
    return (
        f"python -m tests.perf update --from-run {run.id} --confirm-with-run {previous.id} "
        f"--suite {suite} --environment {environment}"
    )


def stale_issue_body(stale: dict, run: Run, previous: Run) -> str:
    suite, environment = stale["suite"], stale["environment"]
    lines = [
        stale_marker(suite, environment),
        f"<!-- runtime-perf-cases:{cases_hash(stale['cases'])} -->",
        "",
        f"This is not a regression: `{suite}` on `{environment}` is faster than its golden by more than the suite's "
        "improvement tolerance in two scheduled runs in a row, and its test fails as STALE until the golden is "
        "updated.",
        "",
        "| Case | Metric | Golden | Latest | Previous run | Change |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in stale["cases"]:
        change = "-" if row["change_pct"] is None else f"{row['change_pct']:+.1f}%"
        lines.append(
            f"| `{row['case']}` | {row['metric']} | {format_value(row['golden'])} | {format_value(row['actual'])} "
            f"| {format_value(row['previous_actual'])} | {change} |"
        )
    lines += [
        "",
        f"Latest: [run {run.id}]({run.url}) at `{run.sha[:11]}`. "
        f"Previous: [run {previous.id}]({previous.url}) at `{previous.sha[:11]}`.",
        "",
        "### What to do",
        "From a tt-metal checkout, with `gh` signed in:",
        "",
        "```bash",
        update_command(suite, environment, run, previous),
        "```",
        "",
        "It runs on a laptop with no hardware: it downloads both runs' perf results and writes only the cases faster "
        "than the golden in both. Review `git diff` and open a `[Test Only]` PR with the result.",
        "",
        "This issue is updated by `runtime-perf-watch.yaml` when the set of cases changes and closed when two runs in "
        "a row have no STALE cases.",
    ]
    return "\n".join(lines) + "\n"


def parse_time(value: str) -> dt.datetime:
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))


PERF_NAME = "(Runtime) Performance Tests"
# The scheduled runtime workflows the daily health check watches: file, name, rule and window in hours. Perf runs
# every 4 h, so it alerts when no run passed in a day. The others run nightly and alert only when no run started
# in 36 h or the latest one failed to start; their own slack-report jobs already report test failures.
HEALTH_CHECKS = [
    (PERF_WORKFLOW, PERF_NAME, "no_pass", 24),
    ("runtime-unit-tests.yaml", "(Runtime) Unit Tests", "never_started", 36),
    ("runtime-integration-tests.yaml", "(Runtime) Integration Tests", "never_started", 36),
    ("runtime-sanity-tests.yaml", "(Runtime) Sanity Tests", "never_started", 36),
]


def health(runs: list[Run], now: dt.datetime, hours: int, name: str = PERF_NAME) -> str | None:
    """Alert text when no scheduled run in the last ``hours`` passed, or None when one did."""
    since = now - dt.timedelta(hours=hours)
    recent = [r for r in runs if parse_time(r.created_at) >= since]
    if any(r.conclusion == "success" for r in recent):
        return None
    if not recent:
        return f"no scheduled run of {name} started on main in the last {hours} h"
    counts: dict[str, int] = {}
    for r in recent:
        conclusion = r.conclusion or "in progress"
        counts[conclusion] = counts.get(conclusion, 0) + 1
    summary = ", ".join(f"{n} {c}" for c, n in sorted(counts.items()))
    return f"no scheduled run of {name} passed on main in the last {hours} h ({summary})"


def never_started(runs: list[Run], now: dt.datetime, hours: int, name: str) -> str | None:
    """Alert text when no scheduled run was created in the last ``hours`` or the latest failed to start."""
    latest = max(runs, key=lambda r: parse_time(r.created_at), default=None)
    if latest is None or parse_time(latest.created_at) < now - dt.timedelta(hours=hours):
        return f"no scheduled run of {name} started on main in the last {hours} h"
    if latest.conclusion == "startup_failure":
        return f"the latest scheduled run of {name} ({latest.created_at}) failed to start"
    return None


def working_hours(start: dt.datetime, end: dt.datetime) -> float:
    """Hours between ``start`` and ``end`` that fall on Monday to Friday, in UTC."""
    total, t = 0.0, start
    while t < end:
        midnight = (t + dt.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        stop = min(end, midnight)
        if t.weekday() < 5:
            total += (stop - t).total_seconds() / 3600
        t = stop
    return total


def is_bot(user: dict | None) -> bool:
    user = user or {}
    return user.get("type") == "Bot" or user.get("login", "").endswith("[bot]")


def autofix_state(labels: set[str], timeline: list[dict], now: dt.datetime, grace: int) -> tuple[str, str, str, int]:
    """Whether to start the autofix agent in fix mode on a regression issue: (state, reason, culprit, hours).

    state is "no_culprit", "started" (an autofix already started for this culprit), "skip" (label autofix:skip),
    "acted" (someone acted after the bisect posted the culprit), "start" or "wait". hours counts only Monday to
    Friday hours since the culprit comment.
    """
    comments = [e for e in timeline if e.get("event") == "commented"]
    culprits = [
        (c, sha)
        for c in comments
        if is_bot(c.get("user"))
        for sha in markers_in(c.get("body", ""), "runtime-perf-culprit")
    ]
    if not culprits:
        return "no_culprit", "the bisect has not posted a culprit", "", 0
    posted, culprit = culprits[-1]
    if any(culprit in markers_in(c.get("body", ""), "runtime-perf-autofix") for c in comments if is_bot(c.get("user"))):
        return "started", "an autofix already started for this culprit", culprit, 0
    if "autofix:skip" in labels:
        return "skip", "labelled autofix:skip", culprit, 0
    since = parse_time(posted["created_at"])
    hours = int(working_hours(since, now))
    if "autofix:now" in labels:
        return "start", "labelled autofix:now", culprit, hours
    for event in timeline:
        if not event.get("created_at") or parse_time(event["created_at"]) <= since:
            continue
        kind = event.get("event")
        if kind == "commented" and not is_bot(event.get("user")):
            return "acted", f"@{event['user'].get('login')} commented", culprit, hours
        if kind == "cross-referenced" and "pull_request" in ((event.get("source") or {}).get("issue") or {}):
            return "acted", f"pull request #{event['source']['issue']['number']} links this issue", culprit, hours
        if kind == "connected":
            return "acted", "a pull request was connected to this issue", culprit, hours
        if kind == "referenced" and event.get("commit_id"):
            return "acted", f"commit {event['commit_id'][:11]} references this issue", culprit, hours
    if hours >= grace:
        return "start", f"{hours} working hours without action", culprit, hours
    return "wait", f"{hours} of {grace} working hours without action", culprit, hours


def easy_gate(decision: dict, lines: int, files: int, changed: list[str], max_lines: int, max_files: int) -> list[str]:
    """Why a drafted autofix PR is not an easy case; empty when it may go on to verification."""
    reasons = []
    if decision.get("decision") not in ("fix", "revert"):
        reasons.append(f"the decision is {decision.get('decision')}, not fix or revert")
    if decision.get("confidence") != "high":
        reasons.append(f"the agent's confidence is {decision.get('confidence')}, not high")
    if decision.get("revert_failed"):
        reasons.append("the revert does not apply cleanly")
    protected = [path for path in changed if PROTECTED_PATHS.search(path)]
    if protected:
        reasons.append(f"it touches protected paths: {', '.join(protected[:5])}")
    if decision.get("decision") == "fix" and (lines > max_lines or files > max_files):
        reasons.append(f"it changes {lines} lines in {files} files, more than {max_lines} lines or {max_files} files")
    return reasons


def median_hours(pairs) -> float | None:
    hours = [(parse_time(end) - parse_time(start)).total_seconds() / 3600 for start, end in pairs if start and end]
    return statistics.median(hours) if hours else None


def metrics_markdown(runs: list[Run], issues: list[dict], prs: list[dict], days: int) -> str:
    completed = [r for r in runs if r.conclusion]
    green = sum(r.conclusion == "success" for r in completed)
    share = f" ({100 * green / len(completed):.0f}%)" if completed else ""
    detect = median_hours(
        (next(iter(markers_in(i.get("body", ""), "runtime-perf-first-red")), None), i["createdAt"]) for i in issues
    )
    lines = [
        f"## Runtime perf auto-fix, last {days} days",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Green scheduled runs | {green} of {len(completed)}{share} |",
        f"| Regression issues opened | {len(issues)} ({sum(i['state'] == 'CLOSED' for i in issues)} closed) |",
        f"| Median time from first red run to issue | {'-' if detect is None else f'{detect:.1f} h'} |",
    ]
    group = [p for p in prs if p["headRefName"].startswith(AUTOFIX_BRANCH_PREFIX)]
    merged = [p for p in group if p.get("mergedAt")]
    closed = [p for p in group if p["state"] == "CLOSED"]
    merge_time = median_hours((p["createdAt"], p["mergedAt"]) for p in merged)
    timing = f", median {merge_time:.1f} h to merge" if merge_time is not None else ""
    lines.append(f"| Autofix PRs | {len(group)} opened, {len(merged)} merged, {len(closed)} closed unmerged{timing} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- GitHub and Slack


class GitHub:
    def __init__(self, repo: str):
        self.repo = repo

    def gh(self, *args: str) -> str:
        return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout

    def api(self, path: str, *args: str) -> object:
        return json.loads(self.gh("api", f"repos/{self.repo}/{path}", *args) or "null")

    def run(self, run_id: int) -> Run:
        return Run.from_api(self.api(f"actions/runs/{int(run_id)}"))

    def scheduled_runs(self, limit: int, workflow: str = PERF_WORKFLOW) -> list[Run]:
        query = f"actions/workflows/{workflow}/runs?branch=main&event=schedule&per_page={min(limit, 100)}"
        return [Run.from_api(r) for r in self.api(query)["workflow_runs"]]

    def scheduled_runs_since(self, since: str) -> list[Run]:
        runs, page = [], 1
        while True:
            query = f"actions/workflows/{PERF_WORKFLOW}/runs?branch=main&event=schedule&created=>={since}"
            batch = self.api(f"{query}&per_page=100&page={page}")["workflow_runs"]
            runs += [Run.from_api(r) for r in batch]
            if len(batch) < 100:
                return runs
            page += 1

    def records(self, run_id: int, cache: Path) -> list[session.Record]:
        """The run's perf records, downloaded once into ``cache``."""
        dest = cache / str(int(run_id))
        if not dest.exists():
            tmp = dest.with_suffix(".partial")
            tmp.mkdir(parents=True, exist_ok=True)
            # A run that failed before uploading perf results has no artifacts, which is not an error here.
            subprocess.run(
                ["gh", "run", "download", str(int(run_id)), "--repo", self.repo]
                + ["--pattern", "perf_results_*", "--dir", str(tmp)],
                check=False,
                capture_output=True,
            )
            tmp.rename(dest)
        records = []
        for path in sorted(dest.rglob("measurements.json")):
            try:
                records.append(session.Record.load(path))
            except (ValueError, TypeError, KeyError) as error:
                print(f"skipping {path}: {error}")
        return records

    def open_issues(self, label: str = ISSUE_LABEL) -> list[dict]:
        out = self.gh(
            "issue",
            "list",
            "--repo",
            self.repo,
            "--label",
            label,
            "--state",
            "open",
            "--limit",
            "100",
            "--json",
            "number,title,body,labels",
        )
        return json.loads(out or "[]")

    def issues(self, state: str, *args: str) -> list[dict]:
        out = self.gh(
            "issue", "list", "--repo", self.repo, "--label", ISSUE_LABEL, "--state", state, "--limit", "200", *args
        )
        return json.loads(out or "[]")

    def bot_prs(self, since: str) -> list[dict]:
        out = self.gh(
            "pr",
            "list",
            "--repo",
            self.repo,
            "--state",
            "all",
            "--limit",
            "200",
            "--search",
            f'"autofix" in:title created:>={since}',
            "--json",
            "number,headRefName,state,createdAt,mergedAt,body",
        )
        return json.loads(out or "[]")

    def ensure_label(self, label: str = ISSUE_LABEL) -> None:
        subprocess.run(
            ["gh", "label", "create", label, "--repo", self.repo, "--color", LABEL_COLORS[label]]
            + ["--description", "Opened by runtime-perf-watch.yaml"],
            check=False,
            capture_output=True,
        )

    def create_issue(self, title: str, body: str, label: str = ISSUE_LABEL) -> int:
        url = self.gh("issue", "create", "--repo", self.repo, "--title", title, "--label", label, "--body", body)
        return int(url.strip().rsplit("/", 1)[-1])

    def edit_issue(self, number: int, body: str) -> None:
        self.gh("issue", "edit", str(number), "--repo", self.repo, "--body", body)

    def comment(self, number: int, body: str) -> None:
        self.gh("issue", "comment", str(number), "--repo", self.repo, "--body", body)

    def close(self, number: int, body: str) -> None:
        self.gh("issue", "close", str(number), "--repo", self.repo, "--comment", body)

    def dispatch_bisect(self, runner_label: str, good: str, bad: str, script: str, issue: int) -> None:
        self.gh(
            "workflow",
            "run",
            BISECT_WORKFLOW,
            "--repo",
            self.repo,
            "--ref",
            "main",
            "-f",
            "tracy=false",
            "-f",
            "nd-mode=false",
            "-f",
            f"runner-label={runner_label}",
            "-f",
            f"commit-range={good},{bad}",
            "-f",
            f"test-script={script}",
            "-f",
            "timeout=60",
            "-f",
            "attempts=3",
            "-f",
            "download-artifacts=true",
            "-f",
            f"issue-number={issue}",
        )

    def timeline(self, number: int) -> list[dict]:
        """The issue's timeline events, comments included, oldest first."""
        out = self.gh(
            "api", "--paginate", f"repos/{self.repo}/issues/{int(number)}/timeline?per_page=100", "--jq", ".[]"
        )
        return [json.loads(line) for line in out.splitlines() if line.strip()]

    def dispatch_autofix(self, issue: int, culprit: str, waited_hours: int) -> None:
        self.gh(
            "workflow",
            "run",
            AUTOFIX_WORKFLOW,
            "--repo",
            self.repo,
            "--ref",
            "main",
            "-f",
            f"issue-number={issue}",
            "-f",
            f"culprit={culprit}",
            "-f",
            "mode=fix",
            "-f",
            f"waited-hours={waited_hours}",
        )


def slack(text: str) -> None:
    owners = " ".join(f"<@{o}>" for o in os.environ.get("ALERT_SLACK_OWNERS", "").split(",") if o)
    message = f"{owners} {text}".strip()
    url = os.environ.get("SLACK_WEBHOOK_URL")
    if not url:
        print(f"(no SLACK_WEBHOOK_URL) {message}")
        return
    request = urllib.request.Request(
        url, data=json.dumps({"text": message}).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=10):
        pass


def write_summary(text: str) -> None:
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            summary.write(text + "\n")


def write_outputs(**values: str) -> None:
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as out:
            for name, value in values.items():
                out.write(f"{name}={value}\n")


# ---------------------------------------------------------------- commands


def earlier_with_results(gh: GitHub, run: Run, cache: Path, suites) -> Iterator[tuple[Run, dict[Key, Evaluation]]]:
    """Scheduled runs before ``run`` that produced results, newest first, downloaded one at a time."""
    for r in gh.scheduled_runs(100):
        if r.id == run.id or parse_time(r.created_at) >= parse_time(run.created_at) or r.conclusion in NO_RESULTS:
            continue
        evaluations = evaluate(gh.records(r.id, cache), suites)
        if evaluations:
            yield r, evaluations


def history(gh: GitHub, run: Run, cache: Path, suites) -> list[tuple[Run, dict[Key, Evaluation]]]:
    """``run`` and the scheduled runs before it that produced results, newest first."""
    out = [(run, evaluate(gh.records(run.id, cache), suites))]
    out += itertools.islice(earlier_with_results(gh, run, cache, suites), BISECT_LOOKBACK_RUNS)
    return out


def previous_with_results(gh: GitHub, run: Run, cache: Path, suites) -> tuple[Run, dict[Key, Evaluation]] | None:
    """The newest scheduled run before ``run`` that produced results."""
    return next(earlier_with_results(gh, run, cache, suites), None)


def cmd_classify(args) -> int:
    gh = GitHub(args.repo)
    cache = Path(args.cache)
    suites = registry.load()
    run = gh.run(args.run_id)
    current = evaluate(gh.records(run.id, cache), suites)
    previous_run, previous = previous_with_results(gh, run, cache, suites) or (None, {})
    decision = {"run": dataclasses.asdict(run), "previous": previous_run and dataclasses.asdict(previous_run)}
    decision.update(decide(current, previous))
    Path(args.out).write_text(json.dumps(decision, indent=1) + "\n")
    write_outputs(
        **{
            "run-id": str(run.id),
            "previous-run-id": str(previous_run.id if previous_run else ""),
            "regressions": str(len(decision["regressions"])),
        }
    )
    write_summary(
        f"Run [{run.id}]({run.url}) against "
        + (f"[{previous_run.id}]({previous_run.url})" if previous_run else "no earlier run with results")
        + f": {len(decision['regressions'])} regressed, {len(decision['stale'])} need a golden update, "
        f"{decision['passing']} passing."
    )
    return 0


def cmd_act(args) -> int:
    gh = GitHub(args.repo)
    cache = Path(args.cache)
    decision = json.loads(Path(args.decision).read_text())
    if decision["previous"] is None:
        write_summary("No earlier run to confirm against; nothing to do.")
        return 0
    run, previous = Run(**decision["run"]), Run(**decision["previous"])
    suites = registry.load()
    dry = args.dry_run
    actions = []
    # (title, body) of each issue opened or updated, shown in full in dry runs.
    bodies = []
    open_issues, stale_issues = {}, {}
    try:
        for issue in gh.open_issues(ISSUE_LABEL):
            for value in markers_in(issue["body"], "runtime-perf"):
                open_issues[value] = issue
        for issue in gh.open_issues(STALE_LABEL):
            for value in markers_in(issue["body"], "runtime-perf-stale"):
                stale_issues[value] = issue
    except subprocess.CalledProcessError as error:
        if not dry:
            raise
        print(f"could not list issues in dry run: {error}")
    if not dry:
        gh.ensure_label(ISSUE_LABEL)
        gh.ensure_label(STALE_LABEL)
    runs = None
    for regression in decision["regressions"]:
        suite, environment = regression["suite"], regression["environment"]
        key = f"{suite}:{environment}"
        issue = open_issues.get(key)
        if issue is None:
            if runs is None:
                runs = history(gh, run, cache, suites)
            cases = [c["case"] for c in regression["cases"]]
            rng = commit_range((suite, environment), cases, runs)
            first_red = rng[2].created_at if rng else previous.created_at
            runner_label = BISECT_RUNNERS.get(environment)
            bisects = [f"{rng[0]}..{rng[1]}"] if rng and runner_label else []
            body = issue_body(regression, run, previous, first_red, bisects, rng)
            actions.append(f"open an issue for `{suite}` on `{environment}` ({len(cases)} cases)")
            bodies.append((issue_title(suite, environment), body))
            number = 0 if dry else gh.create_issue(issue_title(suite, environment), body)
            if bisects:
                actions.append(f"bisect `{rng[0][:11]}..{rng[1][:11]}` on `{runner_label}`")
                if not dry:
                    script = bisect_script(suites[suite], environment, cases, rng[1])
                    gh.dispatch_bisect(runner_label, rng[0], rng[1], script, number)
            if not dry:
                slack(f"Runtime perf regression: `{suite}` on `{environment}`, {len(cases)} cases. {issue_url(number)}")
            continue
        old_hash = next(iter(markers_in(issue["body"], "runtime-perf-cases")), None)
        if old_hash == cases_hash(regression["cases"]):
            continue
        first_red = next(iter(markers_in(issue["body"], "runtime-perf-first-red")), previous.created_at)
        bisects = markers_in(issue["body"], "runtime-perf-bisect")
        rng = None
        if bisects:
            good, bad = bisects[-1].split("..")
            rng = (good, bad, None)
        body = issue_body(regression, run, previous, first_red, bisects, rng)
        actions.append(f"update #{issue['number']}: the regressed cases of `{suite}` on `{environment}` changed")
        bodies.append((issue_title(suite, environment), body))
        if not dry:
            gh.edit_issue(issue["number"], body)
            gh.comment(issue["number"], f"The regressed cases changed in [run {run.id}]({run.url}); see the table.")
    closed = set()
    for suite, environment in decision["recovered"]:
        issue = open_issues.get(f"{suite}:{environment}")
        if issue is None:
            continue
        closed.add(issue["number"])
        actions.append(f"close #{issue['number']}: `{suite}` on `{environment}` passed twice")
        if not dry:
            gh.close(
                issue["number"],
                f"Passed in [run {previous.id}]({previous.url}) and [run {run.id}]({run.url}); closing.",
            )
    for stale in decision.get("stale", []):
        suite, environment = stale["suite"], stale["environment"]
        title = stale_issue_title(suite, environment)
        body = stale_issue_body(stale, run, previous)
        issue = stale_issues.get(f"{suite}/{environment}")
        if issue is None:
            actions.append(f"open a STALE issue for `{suite}` on `{environment}` ({len(stale['cases'])} cases)")
            bodies.append((title, body))
            if not dry:
                gh.create_issue(title, body, STALE_LABEL)
            continue
        if next(iter(markers_in(issue["body"], "runtime-perf-cases")), None) == cases_hash(stale["cases"]):
            continue
        actions.append(f"update STALE issue #{issue['number']}: the cases of `{suite}` on `{environment}` changed")
        bodies.append((title, body))
        if not dry:
            gh.edit_issue(issue["number"], body)
            gh.comment(issue["number"], f"The STALE cases changed in [run {run.id}]({run.url}); see the table.")
    for suite, environment in decision.get("stale_cleared", []):
        issue = stale_issues.get(f"{suite}/{environment}")
        if issue is None:
            continue
        actions.append(f"close STALE issue #{issue['number']}: `{suite}` on `{environment}` has no STALE cases")
        if not dry:
            gh.close(
                issue["number"],
                f"No STALE cases in [run {previous.id}]({previous.url}) and [run {run.id}]({run.url}); closing.",
            )
    now = dt.datetime.now(dt.timezone.utc)
    for issue in {i["number"]: i for i in open_issues.values()}.values():
        if issue["number"] in closed:
            continue
        try:
            timeline = gh.timeline(issue["number"])
        except subprocess.CalledProcessError as error:
            if not dry:
                raise
            print(f"could not read the timeline of #{issue['number']} in dry run: {error}")
            continue
        labels = {label["name"] for label in issue.get("labels", [])}
        state, reason, culprit, hours = autofix_state(labels, timeline, now, grace_hours())
        if state != "start":
            continue
        actions.append(f"start autofix for #{issue['number']} at `{culprit[:11]}`: {reason}")
        if not dry:
            gh.dispatch_autofix(issue["number"], culprit, hours)
            gh.comment(
                issue["number"],
                f"<!-- runtime-perf-autofix:{culprit} -->\nNobody has acted on the culprit yet ({reason}), so the "
                "autofix agent was started. It may draft a fix or revert PR, which stays a draft until it passes "
                "verification and a code owner reviews it.",
            )
    heading = "Would" if dry else "Did"
    write_summary(
        f"### {heading}\n"
        + ("\n".join(f"- {a}" for a in actions) if actions else "- nothing")
        + ("\n\nDry run: set the repository variable RUNTIME_PERF_WATCH_LIVE to true to act." if dry else "")
    )
    if dry:
        for title, body in bodies:
            write_summary(f"<details><summary>Issue: {title}</summary>\n\n{body}\n</details>\n")
    return 0


def issue_url(number: int) -> str:
    return f"https://github.com/{os.environ.get('GITHUB_REPOSITORY', 'tenstorrent/tt-metal')}/issues/{number}"


def cmd_health(args) -> int:
    gh = GitHub(args.repo)
    now = dt.datetime.now(dt.timezone.utc)
    problems = []
    for workflow, name, rule, hours in HEALTH_CHECKS:
        runs = gh.scheduled_runs(60, workflow)
        if rule == "no_pass":
            message = health(runs, now, args.hours, name)
        else:
            message = never_started(runs, now, hours, name)
        if message:
            url = f"https://github.com/{gh.repo}/actions/workflows/{workflow}?query=event%3Aschedule+branch%3Amain"
            problems.append(f"{message} ({url})")
    if not problems:
        print("every runtime workflow started, and a scheduled perf run passed in the last day")
        return 0
    text = "Runtime CI health:\n" + "\n".join(f"- {p}" for p in problems)
    write_summary(text)
    if args.dry_run:
        print("dry run: not posting to Slack")
    else:
        slack(text)
    return 0


def cmd_metrics(args) -> int:
    gh = GitHub(args.repo)
    since = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=args.days)).strftime("%Y-%m-%d")
    issues = gh.issues("all", "--search", f"created:>={since}", "--json", "number,state,createdAt,closedAt,body")
    write_summary(metrics_markdown(gh.scheduled_runs_since(since), issues, gh.bot_prs(since), args.days))
    return 0


def max_lines() -> int:
    return int(os.environ.get("RUNTIME_PERF_AUTOFIX_MAX_LINES") or 60)


def max_files() -> int:
    return int(os.environ.get("RUNTIME_PERF_AUTOFIX_MAX_FILES") or 3)


def cmd_autofix_gate(args) -> int:
    decision = json.loads(Path(args.decision).read_text())
    changed = [line for line in Path(args.changed_files).read_text().splitlines() if line]
    reasons = easy_gate(decision, args.lines, args.files, changed, max_lines(), max_files())
    write_outputs(gate="fail" if reasons else "pass", reason="; ".join(reasons))
    print("easy gate: " + ("; ".join(reasons) if reasons else "passed"))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "tenstorrent/tt-metal"))
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("classify", help="write decision.json for a perf run")
    p.add_argument("--run-id", type=int, required=True)
    p.add_argument("--out", default="decision.json")
    p.add_argument("--cache", default="perf-artifacts")
    p.set_defaults(func=cmd_classify)
    p = sub.add_parser("act", help="issues, Slack and bisects for decision.json")
    p.add_argument("--decision", default="decision.json")
    p.add_argument("--cache", default="perf-artifacts")
    p.add_argument("--dry-run", action="store_true", help="only report what would be done")
    p.set_defaults(func=cmd_act)
    p = sub.add_parser("health", help="alert when the runtime workflows stop starting or perf stops passing")
    p.add_argument("--hours", type=int, default=24, help="window for the perf no-pass rule")
    p.add_argument("--dry-run", action="store_true", help="do not post to Slack")
    p.set_defaults(func=cmd_health)
    p = sub.add_parser("autofix-gate", help="check whether a drafted autofix PR is an easy case")
    p.add_argument("--decision", required=True, help="the agent's decision.json")
    p.add_argument("--lines", type=int, required=True, help="changed lines")
    p.add_argument("--files", type=int, required=True, help="changed files")
    p.add_argument("--changed-files", required=True, help="file listing the changed paths, one per line")
    p.set_defaults(func=cmd_autofix_gate)
    p = sub.add_parser("metrics", help="summarize the auto-fix metrics")
    p.add_argument("--days", type=int, default=7)
    p.set_defaults(func=cmd_metrics)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
