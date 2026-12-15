# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of the decisions runtime_perf_watch.py makes from two perf runs.

Run with: python3 -m pytest --noconftest .github/scripts/test_runtime_perf_watch.py
"""

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import runtime_perf_watch as watch  # noqa: E402

KEY = ("pgm_dispatch", "wh_n300_perf")


ACTUALS = {"REGRESSION": 1.2, "STALE": 0.7}


def evaluation(statuses, gated=True, blocked=None, suite=KEY[0], environment=KEY[1]):
    rows = {
        (case, "t"): {
            "status": status,
            "golden": 1.0,
            "actual": ACTUALS.get(status, 1.0),
            "change_pct": (ACTUALS.get(status, 1.0) - 1.0) * 100,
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


EMPTY_DECISION = {"regressions": [], "recovered": [], "stale": [], "stale_cleared": [], "passing": 0}


@pytest.mark.parametrize("status", ["REGRESSION", "STALE"])
def test_report_only_suites_never_open_issues(status):
    current = {KEY: evaluation({"a": status}, gated=False)}
    assert watch.decide(current, {KEY: evaluation({"a": status}, gated=False)}) == EMPTY_DECISION


def test_recovered_when_neither_run_regressed():
    decision = watch.decide({KEY: evaluation({"a": "PASS"})}, {KEY: evaluation({"a": "PASS"})})
    assert decision["recovered"] == [list(KEY)] and decision["passing"] == 1


def test_stale_needs_the_same_case_in_both_runs():
    current = {KEY: evaluation({"a": "STALE", "b": "STALE", "c": "PASS"})}
    decision = watch.decide(current, {KEY: evaluation({"a": "STALE", "b": "PASS", "c": "STALE"})})
    (stale,) = decision["stale"]
    assert (stale["suite"], stale["environment"]) == KEY
    assert [(c["case"], c["golden"], c["actual"], c["previous_actual"]) for c in stale["cases"]] == [
        ("a", 1.0, 0.7, 0.7)
    ]
    assert watch.decide({KEY: evaluation({"a": "STALE"})}, {KEY: evaluation({"a": "PASS"})})["stale"] == []


def test_a_regression_blocks_stale():
    current = {KEY: evaluation({"a": "STALE", "b": "REGRESSION"})}
    assert watch.decide(current, {KEY: evaluation({"a": "STALE", "b": "PASS"})})["stale"] == []
    blocked = evaluation({"a": "STALE", "n": "NEW"}, blocked=True)
    assert watch.decide({KEY: blocked}, {KEY: evaluation({"a": "STALE"})})["stale"] == []


def test_stale_cleared_only_when_both_runs_have_no_stale_cases():
    passing = evaluation({"a": "PASS"})
    assert watch.decide({KEY: passing}, {KEY: evaluation({"a": "PASS"})})["stale_cleared"] == [list(KEY)]
    assert watch.decide({KEY: passing}, {KEY: evaluation({"a": "STALE"})})["stale_cleared"] == []
    assert watch.decide({KEY: evaluation({"a": "STALE"})}, {KEY: passing})["stale_cleared"] == []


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
    assert "its author is assigned to this issue and is expected to fix or revert it" in body
    assert "within 48 working hours" in body and "`autofix:skip`" in body and "`autofix:now`" in body


STALE = {
    "suite": KEY[0],
    "environment": KEY[1],
    "cases": [{"case": "a", "metric": "t", "golden": 1.0, "actual": 0.7, "change_pct": -30.0, "previous_actual": 0.72}],
}


def test_stale_issue_body_has_the_update_command_for_both_runs():
    body = watch.stale_issue_body(STALE, run(3), run(2))
    assert watch.markers_in(body, "runtime-perf-stale") == [f"{KEY[0]}/{KEY[1]}"]
    assert watch.markers_in(body, "runtime-perf") == []
    assert watch.markers_in(body, "runtime-perf-cases") == [watch.cases_hash(STALE["cases"])]
    assert "not a regression" in body
    assert "| `a` | t | 1 | 0.7 | 0.72 | -30.0% |" in body
    assert (
        "python -m tests.perf update --from-run 3 --confirm-with-run 2 --suite pgm_dispatch --environment wh_n300_perf"
        in body.splitlines()
    )
    assert "[run 3](https://x/runs/3)" in body and "[run 2](https://x/runs/2)" in body
    assert "no hardware" in body and "[Test Only]" in body


class FakeGitHub:
    """Stands in for GitHub in cmd_act: lists the given open issues and records every write."""

    def __init__(self, issues=None):
        self.issues = issues or {}
        self.writes = []

    def open_issues(self, label):
        return self.issues.get(label, [])

    def scheduled_runs(self, limit):
        return []

    def records(self, run_id, cache):
        return []

    def timeline(self, number):
        return self.timelines.get(number, []) if hasattr(self, "timelines") else []

    def __getattr__(self, name):
        if name in {
            "ensure_label",
            "create_issue",
            "edit_issue",
            "comment",
            "close",
            "dispatch_bisect",
            "dispatch_autofix",
        }:
            return lambda *args: self.writes.append((name, *args))
        raise AttributeError(name)


def act(monkeypatch, tmp_path, decision, fake, dry_run):
    monkeypatch.setattr(watch, "GitHub", lambda repo: fake)
    monkeypatch.setattr(watch, "slack", lambda text: fake.writes.append(("slack", text)))
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    path = tmp_path / "decision.json"
    full = {"run": vars(run(3)), "previous": vars(run(2)), **EMPTY_DECISION, **decision}
    path.write_text(json.dumps(full))
    args = argparse.Namespace(repo="o/r", decision=str(path), cache=str(tmp_path / "cache"), dry_run=dry_run)
    assert watch.cmd_act(args) == 0
    return summary.read_text()


def test_dry_run_shows_each_issue_body_and_writes_nothing(monkeypatch, tmp_path):
    regression = {
        "suite": KEY[0],
        "environment": KEY[1],
        "cases": [
            {"case": "r", "metric": "t", "golden": 1.0, "actual": 1.2, "change_pct": 20.0, "previous_actual": 1.2}
        ],
    }
    fake = FakeGitHub()
    summary = act(monkeypatch, tmp_path, {"regressions": [regression], "stale": [STALE]}, fake, dry_run=True)
    assert fake.writes == []
    assert "- open an issue for `pgm_dispatch` on `wh_n300_perf` (1 cases)" in summary
    assert "- open a STALE issue for `pgm_dispatch` on `wh_n300_perf` (1 cases)" in summary
    assert f"<details><summary>Issue: {watch.issue_title(*KEY)}</summary>" in summary
    assert f"<details><summary>Issue: {watch.stale_issue_title(*KEY)}</summary>" in summary
    assert "| `r` | t |" in summary and "--confirm-with-run 2" in summary
    assert summary.index("### Would") < summary.index("<details>")


def stale_issue(number, cases):
    body = watch.stale_issue_body({**STALE, "cases": cases}, run(1), run(0))
    return {"number": number, "title": "t", "body": body}


def test_stale_issue_is_deduplicated_by_marker_and_updated_when_the_cases_change(monkeypatch, tmp_path):
    fake = FakeGitHub({watch.STALE_LABEL: [stale_issue(7, STALE["cases"])]})
    act(monkeypatch, tmp_path, {"stale": [STALE]}, fake, dry_run=False)
    assert [w[0] for w in fake.writes] == ["ensure_label", "ensure_label"]

    other = [{**STALE["cases"][0], "case": "b"}]
    fake = FakeGitHub({watch.STALE_LABEL: [stale_issue(7, other)]})
    act(monkeypatch, tmp_path, {"stale": [STALE]}, fake, dry_run=False)
    assert [w[:2] for w in fake.writes[2:]] == [("edit_issue", 7), ("comment", 7)]
    assert "--from-run 3 --confirm-with-run 2" in fake.writes[2][2]


def test_new_stale_issue_gets_its_own_label_and_no_bisect_or_slack(monkeypatch, tmp_path):
    fake = FakeGitHub()
    act(monkeypatch, tmp_path, {"stale": [STALE]}, fake, dry_run=False)
    assert fake.writes[2:] == [
        (
            "create_issue",
            watch.stale_issue_title(*KEY),
            watch.stale_issue_body(STALE, run(3), run(2)),
            watch.STALE_LABEL,
        )
    ]


def test_stale_issue_closes_when_both_runs_have_no_stale_cases(monkeypatch, tmp_path):
    issues = {watch.STALE_LABEL: [stale_issue(7, STALE["cases"])], watch.ISSUE_LABEL: []}
    fake = FakeGitHub(issues)
    summary = act(monkeypatch, tmp_path, {"stale_cleared": [list(KEY)]}, fake, dry_run=True)
    assert "- close STALE issue #7" in summary and fake.writes == []
    act(monkeypatch, tmp_path, {"stale_cleared": [list(KEY)]}, fake, dry_run=False)
    assert [w[:2] for w in fake.writes[2:]] == [("close", 7)]
    # The regression issue's recovery never closes a STALE issue, and the other way round.
    fake = FakeGitHub(issues)
    act(monkeypatch, tmp_path, {"recovered": [list(KEY)]}, fake, dry_run=False)
    assert fake.writes[2:] == []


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


NOW = dt.datetime(2026, 12, 7, 12, tzinfo=dt.timezone.utc)
NIGHTLY = [(w, name, hours) for w, name, rule, hours in watch.HEALTH_CHECKS if rule == "never_started"]


def nightly(conclusion, created="2026-12-07T04:00:00Z"):
    return [watch.Run(2, "s", conclusion, created, "u"), watch.Run(1, "s", "success", "2026-12-06T04:00:00Z", "u")]


def test_health_checks_cover_the_four_runtime_workflows_with_their_rules():
    rules = {w: (rule, hours) for w, _, rule, hours in watch.HEALTH_CHECKS}
    assert rules == {
        "runtime-perf-tests.yaml": ("no_pass", 24),
        "runtime-unit-tests.yaml": ("never_started", 36),
        "runtime-integration-tests.yaml": ("never_started", 36),
        "runtime-sanity-tests.yaml": ("never_started", 36),
    }


@pytest.mark.parametrize("workflow, name, hours", NIGHTLY)
@pytest.mark.parametrize("conclusion", ["success", "failure", None, "cancelled"])
def test_nightly_workflows_do_not_alert_when_the_latest_run_started(workflow, name, hours, conclusion):
    assert watch.never_started(nightly(conclusion), NOW, hours, name) is None


@pytest.mark.parametrize("workflow, name, hours", NIGHTLY)
def test_nightly_workflows_alert_on_startup_failure_or_no_run_in_the_window(workflow, name, hours):
    assert "failed to start" in watch.never_started(nightly("startup_failure"), NOW, hours, name)
    old = nightly("success", created="2026-12-05T23:00:00Z")[:1]
    assert watch.never_started(old, NOW, hours, name) == f"no scheduled run of {name} started on main in the last 36 h"
    assert "started on main" in watch.never_started([], NOW, hours, name)


def test_health_sends_one_slack_message_listing_every_unhealthy_workflow(monkeypatch):
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    runs = {
        "runtime-perf-tests.yaml": [watch.Run(9, "s", "success", now, "u")],
        "runtime-unit-tests.yaml": [watch.Run(8, "s", "startup_failure", now, "u")],
        "runtime-integration-tests.yaml": [],
        "runtime-sanity-tests.yaml": [watch.Run(7, "s", "failure", now, "u")],
    }

    class Fake:
        repo = "o/r"

        def scheduled_runs(self, limit, workflow):
            return runs[workflow]

    sent = []
    monkeypatch.setattr(watch, "GitHub", lambda repo: Fake())
    monkeypatch.setattr(watch, "slack", sent.append)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert watch.cmd_health(argparse.Namespace(repo="o/r", hours=24, dry_run=False)) == 0
    (text,) = sent
    lines = text.splitlines()[1:]
    assert len(lines) == 2
    assert "(Runtime) Unit Tests" in lines[0] and "failed to start" in lines[0]
    assert "(Runtime) Integration Tests" in lines[1]
    assert "https://github.com/o/r/actions/workflows/runtime-integration-tests.yaml?query=" in lines[1]
    sent.clear()
    assert watch.cmd_health(argparse.Namespace(repo="o/r", hours=24, dry_run=True)) == 0
    assert sent == []


def test_metrics_markdown_counts_runs_issues_and_bot_prs():
    runs = [watch.Run(i, "s", c, "2026-12-01T00:00:00Z", "u") for i, c in enumerate(["success", "failure", None])]
    issues = [
        {
            "state": "CLOSED",
            "createdAt": "2026-12-02T06:00:00Z",
            "body": "<!-- runtime-perf-first-red:2026-12-02T00:00:00Z -->",
        }
    ]
    prs = [
        {
            "headRefName": "auto/runtime-perf-autofix-11",
            "state": "MERGED",
            "createdAt": "2026-12-01T00:00:00Z",
            "mergedAt": "2026-12-01T10:00:00Z",
            "body": "",
        },
        {
            "headRefName": "someone/autofix-unrelated",
            "state": "OPEN",
            "createdAt": "2026-12-01T00:00:00Z",
            "mergedAt": None,
            "body": "",
        },
        {
            "headRefName": "auto/runtime-perf-autofix-12",
            "state": "CLOSED",
            "createdAt": "2026-12-01T00:00:00Z",
            "mergedAt": None,
            "body": "",
        },
    ]
    text = watch.metrics_markdown(runs, issues, prs, 7)
    assert "| Green scheduled runs | 1 of 2 (50%) |" in text
    assert "| Median time from first red run to issue | 6.0 h |" in text
    assert "| Autofix PRs | 2 opened, 1 merged, 1 closed unmerged, median 10.0 h to merge |" in text
    assert "Golden" not in text


CULPRIT = "c" * 40
BOT = {"login": "github-actions[bot]", "type": "Bot"}
PERSON = {"login": "author", "type": "User"}
# Friday 2026-12-04 12:00 UTC.
POSTED = "2026-12-04T12:00:00Z"


def utc(text):
    return dt.datetime.fromisoformat(text.replace("Z", "+00:00"))


def culprit_comment(created=POSTED):
    return {
        "event": "commented",
        "user": BOT,
        "created_at": created,
        "body": f"<!-- runtime-perf-culprit:{CULPRIT} -->",
    }


def test_working_hours_count_only_monday_to_friday():
    assert watch.working_hours(utc("2026-12-04T12:00:00Z"), utc("2026-12-07T12:00:00Z")) == 24
    assert watch.working_hours(utc("2026-12-05T00:00:00Z"), utc("2026-12-07T00:00:00Z")) == 0
    assert watch.working_hours(utc("2026-12-07T00:00:00Z"), utc("2026-12-09T00:00:00Z")) == 48


def state(timeline, now="2026-12-08T12:00:00Z", labels=(), grace=48):
    return watch.autofix_state(set(labels), timeline, utc(now), grace)


def test_autofix_waits_for_the_grace_period_in_working_hours():
    # Friday noon to Tuesday noon is 48 working hours; the weekend does not count.
    assert state([culprit_comment()])[:3] == ("start", "48 working hours without action", CULPRIT)
    assert state([culprit_comment()], now="2026-12-08T11:00:00Z")[0] == "wait"
    assert state([culprit_comment()], now="2026-12-08T11:00:00Z", grace=47)[0] == "start"


def test_autofix_needs_a_culprit_and_starts_only_once():
    assert state([])[0] == "no_culprit"
    started = {
        "event": "commented",
        "user": BOT,
        "created_at": POSTED,
        "body": f"<!-- runtime-perf-autofix:{CULPRIT} -->",
    }
    assert state([culprit_comment(), started])[0] == "started"
    # A marker for an earlier culprit does not block a new one.
    old = {**started, "body": "<!-- runtime-perf-autofix:" + "d" * 40 + " -->"}
    assert state([culprit_comment(), old])[0] == "start"


def test_labels_opt_out_or_skip_the_wait():
    assert state([culprit_comment()], labels={"autofix:skip"})[0] == "skip"
    assert state([culprit_comment()], now="2026-12-04T13:00:00Z", labels={"autofix:now"})[:2] == (
        "start",
        "labelled autofix:now",
    )
    assert state([culprit_comment()], labels={"autofix:skip", "autofix:now"})[0] == "skip"


@pytest.mark.parametrize(
    "event, reason",
    [
        ({"event": "commented", "user": PERSON}, "@author commented"),
        ({"event": "cross-referenced", "source": {"issue": {"number": 5, "pull_request": {}}}}, "pull request #5"),
        ({"event": "connected"}, "connected"),
        ({"event": "referenced", "commit_id": "e" * 40}, "commit eeeeeeeeeee"),
    ],
)
def test_the_author_acting_after_the_culprit_comment_stops_the_autofix(event, reason):
    after = {**event, "created_at": "2026-12-04T13:00:00Z"}
    result = state([culprit_comment(), after])
    assert result[0] == "acted" and reason in result[1]
    before = {**event, "created_at": "2026-12-04T11:00:00Z"}
    assert state([before, culprit_comment()])[0] == "start"


def test_bot_comments_and_issue_cross_references_are_not_action():
    bot = {"event": "commented", "user": BOT, "created_at": "2026-12-04T13:00:00Z", "body": "analysis"}
    issue_ref = {"event": "cross-referenced", "created_at": "2026-12-04T13:00:00Z", "source": {"issue": {"number": 6}}}
    assert state([culprit_comment(), bot, issue_ref])[0] == "start"


def regression_issue(number=11, labels=()):
    body = watch.marker(*KEY)
    return {"number": number, "title": "t", "body": body, "labels": [{"name": n} for n in labels]}


def test_act_starts_the_autofix_after_the_grace_period(monkeypatch, tmp_path):
    fake = FakeGitHub({watch.ISSUE_LABEL: [regression_issue()]})
    fake.timelines = {11: [culprit_comment("2026-01-02T00:00:00Z")]}
    summary = act(monkeypatch, tmp_path, {}, fake, dry_run=True)
    assert "- start autofix for #11 at `ccccccccccc`" in summary and fake.writes == []
    act(monkeypatch, tmp_path, {}, fake, dry_run=False)
    dispatch, comment = fake.writes[2:]
    assert dispatch[:3] == ("dispatch_autofix", 11, CULPRIT)
    assert comment[:2] == ("comment", 11) and f"<!-- runtime-perf-autofix:{CULPRIT} -->" in comment[2]


def test_act_does_not_start_the_autofix_on_an_issue_it_closes(monkeypatch, tmp_path):
    fake = FakeGitHub({watch.ISSUE_LABEL: [regression_issue()]})
    fake.timelines = {11: [culprit_comment("2026-01-02T00:00:00Z")]}
    act(monkeypatch, tmp_path, {"recovered": [list(KEY)]}, fake, dry_run=False)
    assert [w[0] for w in fake.writes[2:]] == ["close"]


DECISION = {"decision": "fix", "confidence": "high"}


def test_easy_gate_passes_a_small_confident_fix_or_a_clean_revert():
    assert watch.easy_gate(DECISION, 60, 3, ["tt_metal/a.cpp"], 60, 3) == []
    assert watch.easy_gate({**DECISION, "decision": "revert"}, 900, 12, ["tt_metal/a.cpp"], 60, 3) == []


@pytest.mark.parametrize(
    "decision, lines, files, changed, reason",
    [
        ({**DECISION, "decision": "no_fix"}, 0, 0, [], "not fix or revert"),
        ({**DECISION, "confidence": "medium"}, 5, 1, ["a.cpp"], "confidence is medium"),
        ({**DECISION, "decision": "revert", "revert_failed": True}, 0, 0, [], "does not apply cleanly"),
        (DECISION, 5, 1, ["tests/perf/suites.yaml"], "protected paths: tests/perf/suites.yaml"),
        (DECISION, 5, 1, ["x/goldens/a.json"], "protected paths"),
        (DECISION, 61, 1, ["a.cpp"], "61 lines in 1 files"),
        (DECISION, 10, 4, ["a.cpp"], "10 lines in 4 files"),
    ],
)
def test_easy_gate_refuses(decision, lines, files, changed, reason):
    reasons = watch.easy_gate(decision, lines, files, changed, 60, 3)
    assert any(reason in r for r in reasons), reasons
