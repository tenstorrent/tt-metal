# Runtime perf auto-fix: handoff

Read this first if you pick the work up on another machine, or as an agent in a new session. [PLAN.md](PLAN.md)
is the original plan as written; where it differs, the decisions below win. This file says what is built, what
is not, and how to continue. Owner: Manish Sudumbrekar (GitHub `msudumbrekar-TT`, Slack `U099A7FMKL2`).

Before the branch merges, delete this folder or move it to a design doc; it is working notes, not code.

## Status

Branch `msudumbrekar/runtime-perf-autofix`, draft PR
[#68821](https://github.com/tenstorrent/tt-metal/pull/68821). Every piece has code and unit tests. Nothing has
run on GitHub yet, because the new workflows only run from main.

| Piece | Files | Checked |
|---|---|---|
| `--confirm-with-run` for `python -m tests.perf update` | `tests/perf/__main__.py`, `update.py`, unit tests, README | 67 unit tests pass |
| Watcher: regression and STALE issues, bisects, author grace period, never-started alerts, metrics | `.github/scripts/runtime_perf_watch.py` | 121 tests pass; dry runs against real runs |
| Watch workflow | `.github/workflows/runtime-perf-watch.yaml` | `actionlint` clean |
| Bisect on perf runners; culprit posted, author @-mentioned and assigned, analysis requested | `.github/workflows/bisect-dispatch.yaml` | `actionlint`: the same 6 findings as main, none new |
| AI analysis comment, and AI fix PRs after the grace period (draft, easy gate, `pr-complexity`/`pr-priority`) | `.github/workflows/runtime-perf-autofix-agent.yaml` | `actionlint` clean |
| Verification on the mapped runtime pipelines, judged against main; `pr-risk`; ready only when low risk | `.github/workflows/runtime-perf-autofix-verify.yaml`, `.github/runtime-autofix-pipelines.yaml` | `actionlint` clean; judging tested |

Commits on the branch, oldest first:

- `17e83a55e49` WIP: tests/perf --ci-bot mode
- `da5f1265205` WIP: bisect-dispatch perf runners and runtime_perf_watch.py
- `f192b1e2dcc` WIP: runtime_perf_watch.py tests and dry-run mode
- `f43dc9d6c7f` Runtime perf auto-fix: watch and autofix workflows, README, plan and handoff notes
- `2356f810400` Runtime perf autofix agent: follow the AutoDebug and AutoFix skills of tenstorrent/skills
- `baa425067b5` Runtime perf auto-fix handoff: decisions, reasons and follow-up scope
- `f0d71a363aa` Runtime perf auto-fix: protect the perf harness, lighter classify, cleanups
- `787d65501b2` Runtime perf auto-fix: drop --ci-bot, STALE cases open an issue with the update command
- `afdcd30c390` Runtime perf auto-fix: assign the culprit's author, show issue bodies in dry runs
- `b6b2ff5fd3b` Runtime perf auto-fix: never-started alerts for runtime unit, integration and sanity
- `706ab32c634` Runtime perf auto-fix: author first, then AI fix PRs for small fixes
- `fb3df8fcefe` Runtime perf auto-fix: verify autofix PRs on the mapped runtime pipelines, judged against main
- `d483b68da1a` Runtime perf auto-fix: label autofix PRs by complexity, risk and priority
- the docs commit that adds this text

The `--ci-bot` from the first WIP commit is gone again; `git diff origin/main -- tests/perf` has only
`--confirm-with-run`, its tests, README text and this folder.

Dry runs on Dec 16 2026 (read-only, with the commands under "Working on it"):

- `classify` run 48678796961 against 48635425008: 6 enforced suite/environment pairs passing, 0 regressed,
  0 STALE; `act --dry-run`: nothing to do. No pair of runs since the goldens moved into `tests/perf` (Nov 24)
  has a regression or STALE case: earlier runs have no `perf_results_*` artifacts, the workflow did not start
  from Nov 24 to Dec 3, and every scheduled run with results since then passed. Issue bodies were checked on a
  decision with real case names injected, and by the unit tests.
- `health --dry-run`: perf had no passing scheduled run in 24 h (5 `startup_failure`, 1 in progress), and the
  latest scheduled Unit and Integration runs failed to start; Sanity was fine.
- `metrics --days 30`: 32 of 168 scheduled perf runs green (19%).

Not done or not verified:

- The live paths have never run: issues, author assignment, bisects, Slack, the agent, verification dispatches
  and `gh pr ready`. Everything is a dry run until `RUNTIME_PERF_WATCH_LIVE` is set.
- The real bisect and any verification dispatch have not run (they hold perf and CI runners; tell metal-infra
  first).
- No owner has agreed to the design yet.

## Decisions and their reasons

1. **No `--ci-bot` and no golden-update PR job.** Goldens moved into `tests/perf` on Nov 24 and were updated by
   hand once since (#67816, Dec 3), so a bot saves little. `--ci-bot` broke the `tests/perf` owner's deliberate
   rule that golden updates never run in CI, and it was the most contentious part of the review.
   `--confirm-with-run` stays; it is useful to people too. Revisit only if speedups turn out to be frequent, as a
   separate PR with numbers. With the golden PR job gone, `classify --skip-environments` and
   `GOLDEN_PR_SKIP_ENVIRONMENTS` are gone too: they only kept golden PRs off `bh_p150_perf`. A STALE issue on
   `bh_p150_perf` is just an issue a person can ignore or act on.
2. **STALE cases open an issue with the command.** When the same cases are STALE (faster than golden beyond the
   tolerance) in two runs in a row, the watcher opens or updates one issue per suite and environment (label
   `runtime-perf-golden-update`) with the case table, both runs and the exact
   `python -m tests.perf update --from-run ... --confirm-with-run ...` command. It runs on a laptop with no
   hardware, and the result goes in a `[Test Only]` PR. The issue closes when two runs in a row have no STALE
   cases. No bisect, agent or Slack for these. Reason: the update stays a human step, but nobody has to work out
   the command.
3. **The culprit's author fixes it first.** The bisect @-mentions the culprit commit's author and assigns the
   issue to them; an AI analysis comment may help, but no PR yet. Reason: the author knows the change best, and
   a bot PR in the first hours would compete with them. Authors without repo access cannot be assigned; the job
   warns and the mention still reaches them.
4. **AI fix PR only as a fallback.** If nobody acts within the grace period (`RUNTIME_PERF_AUTOFIX_GRACE_HOURS`,
   default 48 working hours, Monday to Friday UTC), the agent drafts a fix or revert. Acting means a comment by a
   person, a linked or connected pull request, or a commit that references the issue. `autofix:skip` opts out,
   `autofix:now` skips the wait. The PR leaves draft only if it passes the easy gate (checked by code: fix or
   revert, high confidence, a revert applies cleanly, no protected path, `pr-complexity` low or medium), passes
   verification (5), and is `pr-risk:low` (11).
5. **Verification before review.** The bot runs the scheduled runtime pipelines the change could affect (the path
   map `.github/runtime-autofix-pipelines.yaml` picks perf, unit, integration or sanity; limited to the
   regression's architecture and the mapped SKUs) on the PR branch, and judges them against main: a job blocks
   only if it failed on the PR but passed in main's latest scheduled run of the same job; jobs already failing on
   main don't block; jobs with no main result in 5 runs block; runs that never started or were cancelled block.
   Perf must show the issue's cases PASS or STALE and no new REGRESSION on that architecture. Each push starts a
   new round, up to `max_rounds_per_pr` (3). Reason: reviewers see evidence instead of an untested AI diff, and
   main's own red jobs do not hide the result. PR Gate and Merge Gate already run by themselves on PRs opened
   with the Vault app token.
6. **No automatic approval or merge.** Code owners (requested automatically when the PR leaves draft) and the
   culprit's author review and approve; the bot's token cannot approve. This matches tt-blaze's bot PRs and LLK
   Autofix, which also wait for a person. Possible later step: queue the merge after approval.
7. **Dry runs show the full text** of every issue they would open or update, in `<details>` blocks in the job
   summary, so the dry-run days after merge can be reviewed before going live.
8. **Never-started alerts for all four runtime workflows.** Perf keeps "no scheduled run passed in 24 h" (it runs
   every 4 hours). Unit (`0 4 * * *`), integration (`0 5 * * *`) and sanity (`0 3 * * *`) are nightly, so they
   alert when no scheduled run was created in 36 h or the latest ended in `startup_failure`; not on ordinary test
   failures, which their per-job `slack-report` already covers. Reason: in the month to Dec 7 most of their
   missing coverage was runs that never started, and that alerts no one today.
9. **The Vault GitHub token is only for writing autofix PRs** (push, open, mark ready, back to draft). The IT SOP
   for Vault grants covers Entra groups, AppRoles and GitLab CI, not GitHub Actions, so metal-infra must say how
   to request one for a tt-metal workflow; the "pr" permission bundle is the likely fit. `GITHUB_TOKEN` may
   dispatch workflows in tt-metal (`llk-pr-review-command.yaml` does), so bisects, the agent and verification
   runs need no Vault.
10. **tt-metal already has a CI auto-triage bot** ("CI auto triage" label; `triage-ci.yaml`, tt-auto-triage, n8n;
    Metal Infra's "Auto-Triage Info" page). It files issues for consistently failing jobs, AI-picks an owner from
    commit history, pings #full-ci-triage and opens test-disabling PRs after 7 days. It filed issues for runtime
    unit (147), integration (26) and sanity (15) but only one for runtime perf, and none at all since Aug 31 2026
    (its pilot stopped Sep 3), so it may be paused; confirm with metal-infra. So: runtime perf stays with this
    system, and metal-infra should add "(Runtime) Performance Tests" to the triage bot's denylist so the two never
    file duplicate issues. Unit, integration and sanity do not get a second issue system here (see "Beyond perf").
11. **Autofix PRs carry tt-metal's existing labels** `pr-complexity:low|medium|high`, `pr-risk:low|medium|high`
    and `pr-priority:p0..p3` (about 30,000 PRs use them; LLK Autofix too), computed by rules from facts, never
    from the AI's rating, which only appears in the PR body as information:
    - complexity, when the draft opens: low is a clean revert or a fix of at most 20 changed lines in 1 file;
      medium is within `RUNTIME_PERF_AUTOFIX_MAX_LINES` (60) and `RUNTIME_PERF_AUTOFIX_MAX_FILES` (3); high is
      bigger.
    - priority, when the draft opens: p1 when the suite has open regression issues on 2 or more environments, or
      any issue case is slower by more than `RUNTIME_PERF_AUTOFIX_P1_PCT` (10) percent; p2 otherwise.
    - risk, after each verification round: low when every pipeline passed and the change is a revert or touches
      only files the culprit changed, and no `shared_paths` (dispatch, allocator, fabric); medium when it passed
      but touches other files or a shared path; high on any blocking result.
    The PR leaves draft only with `pr-risk:low` and `pr-complexity` low or medium; this replaces the 1500-line
    hard cap the agent had before.

Earlier decisions that still hold:

- **Why this started.** Almeet suggested tt-metal get auto-fix like the model repos and tt-blaze. Manish asked
  Camilo Vega (tt-blaze bot PRs for perf baselines) and Miguel Tairum (model-side auto-fix), who pointed to
  [tenstorrent/skills](https://github.com/tenstorrent/skills).
- **Perf only in this PR.** Perf cases have numbers and goldens, so a bot can judge them.
- **TT-Skills for the agent.** The agent fetches AutoDebug and AutoFix at `TT_SKILLS_SHA` and keeps only the
  perf inputs, the decision, the protected paths and the JSON output.
- **Agent never re-baselines.** It cannot edit goldens, tolerances, workflows, instruction files, the perf
  harness (`tests/perf/`) or the benchmark sources, so it cannot make a case pass by measuring less work. Fix PRs
  carry no CI badge links (PLAN.md listed them).
- **Dry run by default.** Nothing writes to GitHub or Slack until `RUNTIME_PERF_WATCH_LIVE=true`.

## How it flows

1. **Detect.** `(Runtime) Performance Tests` finishes a scheduled run on main; `runtime-perf-watch.yaml` runs
   `classify`, which compares this run's and the previous run's `perf_results_*` with the goldens on main.
   Report-only suites (`enforce: false`) are ignored.
2. **Issue.** `act` opens one issue per suite and environment whose same cases regressed in both runs (label
   `runtime-perf-regression`), updates it when the cases change, and closes it after two passing runs. STALE
   cases get their own issue with the update command (decision 2).
3. **Bisect.** For a new issue on `wh_n300_perf` or `bh_p150_perf`, `act` starts `bisect-dispatch.yaml` on the
   last good to first red range, with the harness and golden pinned.
4. **Author assigned.** The bisect posts the culprit, starts with "@author, the bisect points at your commit;
   please fix or revert it.", and assigns the issue.
5. **Analysis comment.** The bisect starts `runtime-perf-autofix-agent.yaml` in `analysis` mode; it posts one AI
   analysis comment for the author, with no branch or PR.
6. **Grace period.** Every watcher run checks each open issue's timeline. When nobody acted within the grace
   period, or on `autofix:now`, it starts the agent in `fix` mode once per culprit.
7. **Easy gate.** The agent's `post` job (which never runs the AI) refuses protected paths, opens a draft PR with
   the Vault token, sets `pr-complexity` and `pr-priority`, and checks the easy gate. On failure: label
   `autofix:needs-human`, comment on the issue, stop.
8. **Verification.** `runtime-perf-autofix-verify.yaml` dispatches the mapped pipelines on the PR branch and
   lists the runs in a PR comment; each push starts a new round (up to 3). When all runs finish, it judges them
   against main and posts one summary on the PR (replacing the last) and a short one on the issue.
9. **Labels.** It sets `pr-risk` from the result and the files touched.
10. **Ready for code owners.** All passed and `pr-risk:low`: it marks the PR ready (Vault token), requests review
    from the culprit's author, labels `autofix:verified`; CODEOWNERS are requested automatically. Otherwise the PR
    stays a draft with `autofix:needs-human` and the reason on the issue. Nothing merges automatically.

Daily, `health` sends one Slack alert listing every runtime workflow that stopped starting (decision 8).
Weekly, `metrics` writes green runs, time to detect and autofix PR outcomes to the job summary.

## Settings

Repository variables:

| Variable | Default | Effect |
|---|---|---|
| `RUNTIME_PERF_WATCH_LIVE` | unset | `true` makes the watch and verification act; otherwise dry runs only |
| `RUNTIME_PERF_AUTOFIX_GRACE_HOURS` | 48 | working hours the author has before fix mode starts |
| `RUNTIME_PERF_AUTOFIX_MAX_LINES` | 60 | changed lines for `pr-complexity:medium` |
| `RUNTIME_PERF_AUTOFIX_MAX_FILES` | 3 | changed files for `pr-complexity:medium` |
| `RUNTIME_PERF_AUTOFIX_P1_PCT` | 10 | slowdown above which an autofix PR is `pr-priority:p1` |
| `RUNTIME_PERF_BOT_VAULT_ROLE` | unset | OSPO Vault role for the PR token |
| `RUNTIME_PERF_BOT_GITHUB_TOKEN` | unset | Vault GitHub token name (for example `tenstorrent--tt-metal--runtime-perf-autofix-pr`, a placeholder until metal-infra names it) |

Secret: `RUNTIME_PERF_AUTOFIX_API_KEY` (Anthropic key) turns on the agent, for both analysis comments and fix PRs.

Labels:

| Label | Set by | Meaning |
|---|---|---|
| `runtime-perf-regression` | watcher | a suite regressed on an environment in two runs in a row |
| `runtime-perf-golden-update` | watcher | the same cases were STALE in two runs; the issue has the update command |
| `autofix:skip` | a person | never start an AI fix PR for this issue |
| `autofix:now` | a person | start the AI fix PR without waiting for the grace period |
| `autofix:verified` | verify workflow | verification passed with `pr-risk:low`; the PR is ready for review |
| `autofix:needs-human` | agent or verify workflow | the PR stays a draft; the reason is on the issue |
| `pr-complexity:*`, `pr-priority:*` | agent, when the draft opens | rules in decision 11 |
| `pr-risk:*` | verify workflow, each round | rules in decision 11 |

The `autofix:*` labels are created by the agent workflow on first use; the `pr-*` labels already exist.

## Who to ask

- metal-infra: they own `.github/`. Review of the workflows, the triage bot, the Slack channel (currently the
  `SLACK_METAL_INFRA_PIPELINE_STATUS_ALERT` webhook), perf runners for bisects and verification runs, and how
  to request the Vault token for a GitHub Actions workflow.
- Anirudh Sathiya Narayanan, author of `tests/perf`: light review of `--confirm-with-run`, the only change there.
- Camilo Vega: the Vault and GitHub app setup he used for tt-blaze (tt-blaze#6827, `perf-baseline-pr` in
  `nightly.yaml`).
- skrsticTT and Miguel Tairum: their autofix prompts and lessons; Miguel's `tt-autodebug` plugin
  (`autodebug`, `autofix`) is what the agent follows, pinned by `TT_SKILLS_SHA`.
- Pavle Petrovic: Sanity auto-triage and AI failure summaries, before any work beyond perf.

## Working on it

```bash
git fetch origin && git checkout msudumbrekar/runtime-perf-autofix
python3 -m pytest --noconftest tests/perf/unit
(cd .github/scripts && python3 -m pytest --noconftest test_runtime_perf_watch.py)
actionlint .github/workflows/runtime-perf-watch.yaml .github/workflows/runtime-perf-autofix-agent.yaml \
    .github/workflows/runtime-perf-autofix-verify.yaml .github/workflows/bisect-dispatch.yaml
```

Try the watcher against real runs without writing anything (needs `gh` 2.20 or newer; `--repo` goes before the
subcommand):

```bash
gh run list --repo tenstorrent/tt-metal --workflow runtime-perf-tests.yaml --branch main --event schedule --limit 60
python3 .github/scripts/runtime_perf_watch.py --repo tenstorrent/tt-metal classify --run-id <id> \
    --cache /tmp/perf-cache --out /tmp/decision.json
GITHUB_STEP_SUMMARY=/tmp/summary.md python3 .github/scripts/runtime_perf_watch.py --repo tenstorrent/tt-metal \
    act --decision /tmp/decision.json --cache /tmp/perf-cache --dry-run
python3 .github/scripts/runtime_perf_watch.py --repo tenstorrent/tt-metal health --dry-run
python3 .github/scripts/runtime_perf_watch.py --repo tenstorrent/tt-metal metrics --days 30
python3 .github/scripts/runtime_perf_watch.py --repo tenstorrent/tt-metal verify-start --pr <autofix PR> --dry-run
```

The real bisect, once metal-infra knows (it holds a perf runner for up to an hour). Take `test-script` from
`bisect_script()` for the issue's cases and pin, and use a scratch issue:

```bash
gh workflow run bisect-dispatch.yaml --repo tenstorrent/tt-metal --ref msudumbrekar/runtime-perf-autofix \
  -f runner-label=N300-perf -f commit-range=<good>,<bad> -f test-script="<bisect_script() output>" \
  -f issue-number=<scratch issue> -f timeout=60 -f attempts=3 -f tracy=false -f nd-mode=false \
  -f download-artifacts=true
```

Gotchas seen on the reserved Blackhole machine:

- `/tmp` and `/var/tmp` are wiped; work under `/localdev/msudumbrekar` and push often.
- The home directory (9.4 GB) fills up. Point caches elsewhere before committing, or pre-commit fails:
  `export XDG_CACHE_HOME=/localdev/msudumbrekar/.cache PRE_COMMIT_HOME=$XDG_CACHE_HOME/pre-commit`.
- The system `gh` (2.4) lacks `run download --pattern`; a newer one is in `/localdev/msudumbrekar/.local/bin`.
- Pushing changes under `.github/workflows/` needs a token with the `workflow` scope
  (`gh auth refresh -h github.com -s workflow`); `git -c credential.helper= -c
  'credential.helper=!gh auth git-credential' push` uses the `gh` token instead of the stored VS Code one.
- Stage files by name: the checkout may show unrelated submodule changes (`tt_metal/third_party/umd`).

## Next steps

1. Tests before merge: the commands under "Working on it", including the dry runs against real runs. The real
   bisect needs a heads-up to metal-infra first, because it holds a perf runner.
2. metal-infra: review of `.github/` (they own it); whether the CI auto-triage bot is paused, and whether they
   will denylist "(Runtime) Performance Tests" from it; the Slack channel (currently
   `SLACK_METAL_INFRA_PIPELINE_STATUS_ALERT`); perf runners for bisects and verification runs (a cap per run?);
   how to request a Vault token for a GitHub Actions workflow.
3. Team buy-in on "author first, then AI fix PR after the grace period", and on code owners receiving bot PRs.
4. Light review of `tests/perf` by its owners (now only `--confirm-with-run`).
5. Remove `tests/perf/autofix/` (or move it to a design doc), mark ready, merge.
6. Read a few days of dry-run summaries, then set `RUNTIME_PERF_WATCH_LIVE=true`.
7. Optional, last: the Vault token and the Anthropic API key turn on analysis comments and AI fix PRs.

## Open questions

- Agent reasoning effort: the agent uses `high`; Mark O'Connor recommends `xhigh` for AutoDebug, and
  llk-pr-review defaults to `xhigh`.
- A cap on bisects started per watcher run (tt-blaze uses 3).
- Whether `bisect-dispatch.yaml` should rerun the bad end before searching, so a flaky failure doesn't blame an
  innocent commit.
- Queueing the merge automatically after a code owner approves a `pr-risk:low` / `pr-complexity:low` PR, as LLK
  Autofix does (later, once the PRs are trusted).
- Who applies the `pr-*` labels to ordinary PRs today (minaliuTT's account, last on Nov 25), and whether our rules
  should match theirs.
- Whether a pipeline run dispatched with `GITHUB_TOKEN` triggers `workflow_run` when it completes. If it does not,
  collect by hand with `gh workflow run runtime-perf-autofix-verify.yaml -f pr-number=<n> -f action=collect`, or
  add a schedule.
- A "referenced" commit event (a commit message naming the issue) counts as the author acting, even on a branch
  that never merges.
- A revert that touches a `shared_paths` file ends up `pr-risk:medium`, so it waits for a person.

## Beyond perf (follow-up, not started)

Main, Nov 7 to Dec 7 2026:

| Workflow | Runs | Passed | Failed | Never started |
|---|---|---|---|---|
| (Runtime) Performance Tests | 100 | 20 | 12 | 58 |
| (Runtime) Unit Tests (nightly) | 29 | 5 | 5 | 19 |
| (Runtime) Integration Tests (nightly) | 26 | 2 | 7 | 17 |
| (Runtime) Sanity Tests (nightly) | 29 | 23 | 1 | 5 |

- Never-started alerts for all four are done (decision 8).
- Issues for unit, integration and sanity failures come from the existing CI auto-triage bot (decision 10), not
  from a second system here.
- The follow-up is to add what that bot lacks (hardware bisect, assigning the culprit's author, verified fix PRs
  like the ones here) to it, with metal-infra and Pavle Petrovic, whose Sanity auto-triage and AI failure-summary
  work overlaps.
