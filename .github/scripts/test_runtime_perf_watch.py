# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of the decisions runtime_perf_watch.py makes from two perf runs.

Run with: python3 -m pytest --noconftest .github/scripts/test_runtime_perf_watch.py
"""

import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import runtime_perf_watch as watch  # noqa: E402

KEY = ("pgm_dispatch", "wh_n300_perf")


def evaluation(statuses, gated=True, blocked=None, suite=KEY[0], environment=KEY[1]):
    rows = {
        (case, "t"): {
            "status": status,
            "golden": 1.0,
            "actual": 1.2 if status == "REGRESSION" else 1.0,
            "change_pct": 20.0,
        }
        for case, status in statuses.items()
    }
    if blocked is None:
        blocked = "REGRESSION" in statuses.values()
    return watch.Evaluation(suite, environment, gated, blocked, rows)


def run(n, sha=None):
    return watch.Run(n, sha or f"{n:040x}", "failure", f"2026-12-0{n}T00:00:00Z", f"https://x/runs/{n}")


def test_a_regression_needs_both_runs():
    current = {KEY: evaluation({"a": "REGRESSION", "b": "REGRESSION"})}
    previous = {KEY: evaluation({"a": "REGRESSION", "b": "PASS"})}
    decision = watch.decide(current, previous)
    assert [c["case"] for c in decision["regressions"][0]["cases"]] == ["a"]
    assert decision["regressions"][0]["cases"][0]["previous_actual"] == 1.2


def test_one_noisy_run_opens_nothing():
    decision = watch.decide({KEY: evaluation({"a": "REGRESSION"})}, {KEY: evaluation({"a": "PASS"})})
    assert decision["regressions"] == [] and decision["recovered"] == []


def test_report_only_suites_never_open_issues():
    current = {KEY: evaluation({"a": "REGRESSION"}, gated=False)}
    decision = watch.decide(current, {KEY: evaluation({"a": "REGRESSION"}, gated=False)})
    assert decision == {"regressions": [], "recovered": [], "golden_updates": [], "passing": 0}


def test_recovered_when_neither_run_regressed():
    decision = watch.decide({KEY: evaluation({"a": "PASS"})}, {KEY: evaluation({"a": "PASS"})})
    assert decision["recovered"] == [list(KEY)] and decision["passing"] == 1


def test_golden_update_needs_the_same_stale_case_twice_and_an_unblocked_run():
    stale = evaluation({"a": "STALE", "b": "PASS"})
    assert watch.decide({KEY: stale}, {KEY: evaluation({"a": "STALE"})})["golden_updates"] == [list(KEY)]
    assert watch.decide({KEY: stale}, {KEY: evaluation({"b": "STALE"})})["golden_updates"] == []
    blocked = evaluation({"a": "STALE", "n": "NEW"}, blocked=True)
    assert watch.decide({KEY: blocked}, {KEY: evaluation({"a": "STALE"})})["golden_updates"] == []
    skipped = watch.decide({KEY: stale}, {KEY: evaluation({"a": "STALE"})}, skip_environments={KEY[1]})
    assert skipped["golden_updates"] == []


def test_commit_range_is_last_good_to_first_bad_skipping_runs_without_results():
    history = [
        (run(5), {KEY: evaluation({"a": "REGRESSION"})}),
        (run(4), {}),
        (run(3), {KEY: evaluation({"a": "REGRESSION"})}),
        (run(2), {KEY: evaluation({"a": "PASS", "b": "REGRESSION"})}),
        (run(1), {KEY: evaluation({"a": "PASS"})}),
    ]
    good, bad, first_bad = watch.commit_range(KEY, ["a"], history)
    assert (good, bad, first_bad.id) == (run(2).sha, run(3).sha, 3)
    assert watch.commit_range(KEY, ["a"], history[:3]) is None
    assert watch.commit_range(KEY, ["a"], [(run(5), {KEY: evaluation({"a": "PASS"})})]) is None


def test_classify_downloads_only_up_to_the_previous_run_with_results(monkeypatch):
    class FakeGitHub:
        def __init__(self, runs):
            self.runs, self.downloaded = runs, []

        def scheduled_runs(self, limit):
            return self.runs

        def records(self, run_id, cache):
            self.downloaded.append(run_id)
            return [] if run_id == 6 else [run_id]

    monkeypatch.setattr(watch, "evaluate", lambda records, suites: {KEY: records} if records else {})
    current = run(8)
    gh = FakeGitHub(
        [
            run(9),  # newer than the run being classified
            current,
            watch.Run(7, "s", "cancelled", "2026-12-07T12:00:00Z", "u"),
            watch.Run(17, "s", "startup_failure", "2026-12-07T00:00:00Z", "u"),
            run(6),  # failed before uploading results
            run(5),
            run(4),
        ]
    )
    previous_run, evaluations = watch.previous_with_results(gh, current, Path("unused"), None)
    assert (previous_run.id, evaluations) == (5, {KEY: [5]})
    assert gh.downloaded == [6, 5]


def test_bisect_script_pins_harness_and_golden_and_selects_exact_cases():
    suite = watch.registry.load()["pgm_dispatch"]
    script = watch.bisect_script(suite, "wh_n300_perf", ["b/k:2", "a/k:1"], "f" * 40)
    first, trap, test = script.splitlines()
    assert (
        first
        == f"git checkout {'f' * 40} -- tests/perf tests/tt_metal/tt_metal/perf_microbenchmark/dispatch/goldens/pgm_dispatch.json"
    )
    assert trap.startswith("trap 'git reset -q HEAD -- tests/perf ") and trap.endswith("' EXIT")
    assert test.startswith(
        'PERF_ENVIRONMENT=wh_n300_perf pytest --noconftest -p tests.perf.plugin "tests/perf/test_suites.py::test_perf[pgm_dispatch]"'
    )
    assert test.endswith("--perf-filter '^(a/k:1|b/k:2)$'")


def test_issue_body_carries_markers_the_next_run_reads():
    regression = {
        "suite": KEY[0],
        "environment": KEY[1],
        "cases": [
            {"case": "a", "metric": "t", "golden": 1.0, "actual": 1.2, "change_pct": 20.0, "previous_actual": 1.19}
        ],
    }
    rng = (run(1).sha, run(2).sha, run(2))
    body = watch.issue_body(regression, run(3), run(2), "2026-12-02T00:00:00Z", ["x..y"], rng)
    assert watch.markers_in(body, "runtime-perf") == [f"{KEY[0]}:{KEY[1]}"]
    assert watch.markers_in(body, "runtime-perf-cases") == [watch.cases_hash(regression["cases"])]
    assert watch.markers_in(body, "runtime-perf-first-red") == ["2026-12-02T00:00:00Z"]
    assert watch.markers_in(body, "runtime-perf-bisect") == ["x..y"]
    assert "| `a` | t | 1 | 1.2 | +20.0% | 1.19 |" in body
    assert "--suite pgm_dispatch --environment wh_n300_perf --force" in body


def test_cases_hash_ignores_order_and_values():
    a = [{"case": "a", "metric": "t", "actual": 1}, {"case": "b", "metric": "t", "actual": 2}]
    b = [{"case": "b", "metric": "t", "actual": 9}, {"case": "a", "metric": "t", "actual": 9}]
    assert watch.cases_hash(a) == watch.cases_hash(b) != watch.cases_hash(a[:1])


def test_health_alerts_only_without_a_recent_green_run():
    now = dt.datetime(2026, 12, 7, 12, tzinfo=dt.timezone.utc)
    runs = [
        watch.Run(1, "s", "failure", "2026-12-07T08:00:00Z", "u"),
        watch.Run(2, "s", "startup_failure", "2026-12-07T04:00:00Z", "u"),
        watch.Run(3, "s", "success", "2026-12-05T00:00:00Z", "u"),
    ]
    assert watch.health(runs, now, 24) == (
        "no scheduled run of (Runtime) Performance Tests passed on main in the last 24 h (1 failure, 1 startup_failure)"
    )
    assert watch.health(runs, now, 72) is None
    assert "started" in watch.health([], now, 24)


def test_metrics_markdown_counts_runs_issues_and_bot_prs():
    runs = [watch.Run(i, "s", c, "2026-12-01T00:00:00Z", "u") for i, c in enumerate(["success", "failure", None])]
    issues = [
        {
            "state": "CLOSED",
            "createdAt": "2026-12-02T06:00:00Z",
            "body": "<!-- runtime-perf-first-red:2026-12-02T00:00:00Z -->",
        }
    ]
    golden_body = "| Suite | Environment | Case |\n|---|---|---|\n| pgm_dispatch | wh_n300_perf | `a` | t |\n"
    prs = [
        {
            "headRefName": "auto/runtime-perf-goldens",
            "state": "MERGED",
            "createdAt": "2026-12-01T00:00:00Z",
            "mergedAt": "2026-12-01T10:00:00Z",
            "body": golden_body,
        },
        {
            "headRefName": "auto/runtime-perf-fix/12",
            "state": "CLOSED",
            "createdAt": "2026-12-01T00:00:00Z",
            "mergedAt": None,
            "body": "",
        },
    ]
    text = watch.metrics_markdown(runs, issues, prs, 7)
    assert "| Green scheduled runs | 1 of 2 (50%) |" in text
    assert "| Median time from first red run to issue | 6.0 h |" in text
    assert "| Golden-update PRs | 1 opened, 1 merged, 0 closed unmerged, median 10.0 h to merge |" in text
    assert "| Autofix PRs | 1 opened, 0 merged, 1 closed unmerged |" in text
    assert "| Golden values updated by merged bot PRs | 1 |" in text
