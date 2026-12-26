---
name: Runtime perf auto-fix
overview: "Start a Blaze-style auto-fix process for tt-metal runtime, beginning with runtime perf (pgm_dispatch and the other tests/perf suites): first catch red runs automatically, then auto-open golden-update PRs for speedups, then add Claude-drafted fix PRs for regressions, always with a human approving."
todos:
  - id: align-owners
    content: "Phase 0: agree the design with Anirudh (tests/perf), runtime owners, Camilo (GitHub app/Vault), skrsticTT and Miguel (Claude pipeline)"
    status: completed
  - id: vault-app
    content: "Phase 0: get a tt-metal Vault role and GitHub app token for bot PRs, like Blaze's tenstorrent-vault-tokens-prod"
    status: completed
  - id: watch-workflow
    content: "Phase 1: add runtime-perf-watch.yaml (workflow_run) and runtime_perf_watch.py to classify runs from perf_results artifacts"
    status: completed
  - id: issue-slack
    content: "Phase 1: open or update one deduplicated issue on a repeated REGRESSION; Slack alert on startup_failure or no green run in 24h"
    status: completed
  - id: auto-bisect
    content: "Phase 1b: start bisect-dispatch.yaml with the last-green and first-red commit range and the failing case, then post the result on the issue"
    status: completed
  - id: update-ci-bot
    content: "Phase 2: add a --ci-bot mode to tests/perf/update.py that rejects --force, plus unit tests"
    status: completed
  - id: golden-pr-job
    content: "Phase 2: add a golden-pr job that opens or updates the auto/runtime-perf-goldens PR when the same STALE cases repeat"
    status: completed
  - id: agent-fix
    content: "Phase 3: Claude-drafted [autofix · needs human review] PRs from bisect results, with checklist, dedup marker and no auto-merge"
    status: completed
  - id: metrics
    content: Track share of green runs, time to detect, and bot PR merge rate and time to merge
    status: completed
isProject: false
---

# Runtime perf auto-fix: rollout plan

> This is the original plan as written. Where it differs from the "Decisions and their reasons" in
> [HANDOFF.md](HANDOFF.md), the decisions win. The differences:
>
> - No `--ci-bot` and no golden-update PR; STALE cases open an issue with the update command for a person.
> - The agent never re-baselines; goldens and tolerances stay a human step.
> - Fix PRs carry no CI badge links.
> - The perf harness (`tests/perf/`) and the benchmark sources are protected from the agent.
> - The culprit's author fixes first; an AI fix PR comes only after the grace period, and leaves draft only after
>   verification on the mapped runtime pipelines.
> - Autofix PRs are labelled `pr-complexity` / `pr-risk` / `pr-priority` by rules.
> - Never-started alerts cover all four runtime workflows.
> - Other suites go through the existing CI auto-triage bot, not a second system.

## Why start with runtime perf
- `(Runtime) Performance Tests` ran 156 times on main from Nov 3 to Dec 3 and passed only 4 times. `pgm_dispatch` failed every run from Nov 3 to Nov 23, and the workflow then failed to start for 10 days. Nobody noticed.
- The parts are already there:
  - [tests/perf/compare.py](tests/perf/compare.py) labels each test PASS, REGRESSION (too slow) or STALE (too fast, golden needs updating).
  - [tests/perf/update.py](tests/perf/update.py) writes only out-of-band speedups. It refuses the whole update if anything regressed, unless `--force` is given.
  - `python -m tests.perf update --from-run <id>` builds the update from a CI run's `perf_results_*` artifacts.
  - [.github/workflows/bisect-dispatch.yaml](.github/workflows/bisect-dispatch.yaml) takes `commit-range` and `test-script`.
- One suite registry, [tests/perf/suites.yaml](tests/perf/suites.yaml), covers `pgm_dispatch`, `rw_buffer`, `jit_build` and `pcie_mem_bench`. Anything built on it works for all four suites.

## Target flow

```mermaid
flowchart TD
  perfRun["Runtime Performance Tests (every 4h)"] --> watcher["runtime-perf-watch.yaml (workflow_run)"]
  watcher --> classify{"Classify the run from perf_results artifacts"}
  classify -->|"startup_failure or no green in 24h"| infraAlert["Slack alert to runtime owners"]
  classify -->|"same REGRESSION in 2 runs in a row"| issue["Open or update one GitHub issue"]
  issue --> bisect["Start bisect-dispatch.yaml with last green and first red commits"]
  bisect --> agent["Phase 3: Claude drafts a needs-human-review PR"]
  classify -->|"same STALE in 2 runs in a row, no regressions"| goldenPR["Phase 2: bot PR on auto/runtime-perf-goldens"]
  goldenPR --> owner["Runtime owner approves and merges"]
  agent --> owner
```

## Phase 0: alignment (week 1, no code)
- Agree the design with Anirudh Sathiya Narayanan, who wrote `tests/perf`. The "Updates never run in CI" rule (`refuse_in_ci()` in [tests/perf/update.py](tests/perf/update.py)) was deliberate. Proposed change: allow it only in a bot mode that opens a PR, never pushes to main, and never uses `--force`.
- Get the GitHub app and Vault token setup from Camilo. Blaze uses `tenstorrent/.github/actions/vault-secrets` with the `tenstorrent-vault-tokens-prod` app; see the `perf-baseline-pr` job in tt-blaze `nightly.yaml`. tt-metal needs its own Vault role with `contents: write` and `pull-requests: write`.
- Ask skrsticTT for the Claude Code pipeline behind the October "[autofix · needs human review]" PRs, and Miguel for his nightly-triage prompt. Phase 3 reuses these.
- Choose the reviewers and Slack channel or users for alerts. Agree that Blackhole `bh_p150_perf` stays alert-only until its 5-29% noise is understood. It may need `enforce: false` or wider `policy.environments` tolerances in `suites.yaml`.

## Phase 1: catch red runs (weeks 1-2)
New workflow `.github/workflows/runtime-perf-watch.yaml`:
- Trigger: `workflow_run` of `(Runtime) Performance Tests`, `types: [completed]`, scheduled runs on `main` only. This is the same pattern as Blaze's `bisect-on-red.yaml`.
- Download the run's `perf_results_*` artifacts and read each environment's `measurements.json` and comparison. A small script, `.github/scripts/runtime_perf_watch.py`, reuses `tests.perf.compare` rather than parsing logs.
- Compare with the previous scheduled run, using the last artifact or the Actions cache:
  - **Regression:** the same case (suite, environment and case) shows REGRESSION in 2 runs in a row. Open or update one issue labelled `runtime-perf-regression`. Prevent duplicates with a hidden marker such as `<!-- runtime-perf:<suite>:<env> -->`. Include the case table and run links, then send a Slack DM or channel ping.
  - **Infrastructure:** `startup_failure`, or no green run in 24h. Send a Slack alert only. This would have caught the Nov 23 - Dec 3 gap.
- Optional in Phase 1, otherwise Phase 1b: start `bisect-dispatch.yaml` with `commit-range=<last green sha>,<first red sha>`. Map runner labels from the SKU: `wh_n300_*` to `N300`, `bh_p150*` to `P150`. Use `test-script=pytest tests/perf/test_suites.py::test_perf[<suite>] -k <case>`, and post the result on the issue.
- Success: time to detect a regression goes from weeks to under 8 hours.

## Phase 2: auto PRs that update goldens after speedups (weeks 3-4)
This is Camilo's model.
- Change [tests/perf/update.py](tests/perf/update.py): `refuse_in_ci()` allows CI when a new explicit flag is set, for example `--ci-bot` or `PERF_UPDATE_ALLOW_CI=1`. In that mode `--force` is rejected. Add tests in [tests/perf/unit/test_compare_update.py](tests/perf/unit/test_compare_update.py) next to `test_update_is_refused_in_ci`.
- Add a `golden-pr` job to `runtime-perf-watch.yaml`. It runs only when the run has STALE cases, no REGRESSION, MISSING or ERROR, and the same STALE cases appeared in the previous run. It runs `python -m tests.perf update --from-run <id> --ci-bot`, commits to `auto/runtime-perf-goldens`, and opens or updates one PR.
  - The PR body lists each case with its old value, new value, change and runs.
  - It requests review from the runtime perf owners.
  - It uses the Vault token from Phase 0.
- Keep the existing `Check that no perf golden was modified` step in [.github/workflows/runtime-perf-tests-impl.yaml](.github/workflows/runtime-perf-tests-impl.yaml). The bot only writes goldens through PRs.
- Success: these PRs merge at a rate comparable to Blaze's (22 of 23), within a day.

## Phase 3: Claude-drafted fix PRs for regressions (weeks 5+)
This is the Miguel and skrsticTT model.
- Trigger: a Phase 1 issue whose bisect named a culprit commit.
- Run Claude Code with the issue, the bisect result, the failing cases and the culprit diff. It opens a PR titled `[autofix · needs human review]` that is either a fix or a re-baseline with a written justification. Re-baselines must cite why the slowdown is expected, for example a new feature that adds dispatch work.
- Guardrails, copied from skrsticTT's PRs:
  - a review checklist
  - an `autofixsig` marker to prevent duplicates
  - CI badge links
  - never auto-merge
  - never run `tests.perf update --force` without a human
- Reuse the existing AI summary action (`tenstorrent/tt-github-actions/.github/actions/ai_summary`) or a Claude Code action. Choose one in Phase 0.

## Later
- Extend the watcher to `runtime-unit-tests` (repeated failures of `runtime_sd_debug_tools_device_dispatch` on Wormhole) as issue-only, with no auto-fix.
- Keep `runtime-integration-tests` Galaxy link failures out of scope and route them to infrastructure triage.

## Metrics to report
- Share of green scheduled runs, and median time from first red run to an issue.
- Bot PRs opened, merged and closed, and time to merge, measured the same way as the Blaze numbers in `/tmp/autofix/`.
- Owner hours saved: number of goldens updated by the bot.
