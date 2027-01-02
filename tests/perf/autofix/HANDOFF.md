# Runtime CI auto-fix: handoff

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
| Watcher: perf regression and STALE issues, unit and sanity job issues, bisects, author grace period, never-started alerts, metrics | `.github/scripts/runtime_perf_watch.py` | 258 tests pass; dry runs against real runs |
| Watch workflow (perf, and unit and sanity jobs) | `.github/workflows/runtime-perf-watch.yaml` | `actionlint` clean |
| Bisect on perf and civ2 runners; culprit posted, author @-mentioned and assigned, analysis requested | `.github/workflows/bisect-dispatch.yaml` | `actionlint`: the same 6 findings as main, none new |
| AI analysis comment, AI fix PRs after the grace period, AI repairs of failed checks | `.github/workflows/runtime-perf-autofix-agent.yaml` | `actionlint` clean |
| Verification on the runtime pipelines, then PR Gate and the static checks; `pr-risk`; the repair loop | `.github/workflows/runtime-perf-autofix-verify.yaml`, `.github/runtime-autofix-pipelines.yaml` | `actionlint` clean; judging tested |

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
- `19d3baa6b46` Runtime perf auto-fix: docs for the new flow
- `81f556112f7` Runtime perf auto-fix: no SIGPIPE-prone checks, look up late verification runs before judging
- `c5c134f5f38` Runtime perf auto-fix: priority set when the issue opens, shorter wait for p1
- `d4622cf50f0` AI PRs pass pre-commit, PR Gate and the static checks before review
- `af02191a063` Self-repair loop for failed PR checks
- `38b1250c5ee` Unit and sanity regressions get issues, bisects and verified fixes
- the docs commit that adds this text

The `--ci-bot` from the first WIP commit is gone again; `git diff origin/main -- tests/perf` has only
`--confirm-with-run`, its tests, README text and this folder.

Dry runs (read-only, with the commands under "Working on it"):

- Dec 16, perf: `classify` run 48678796961 against 48635425008: 6 enforced suite/environment pairs passing, 0
  regressed, 0 STALE; `act --dry-run`: nothing to do. `health --dry-run`: perf had no passing scheduled run in
  24 h, and the latest scheduled Unit and Integration runs failed to start. `metrics --days 30`: 32 of 168
  scheduled perf runs green (19%).
- Dec 17, sanity: `classify-jobs` on run 49965387399 (the latest): every job passed; 7 passed two nights in a
  row, so nothing is filed. `act-jobs --dry-run`: nothing to do.
- Dec 17, unit: `classify-jobs` on run 45109343130 (Nov 23, the last scheduled unit run that started):
  `runtime_sd_debug_tools_device_dispatch` failed its test step on `wh_n300_civ2` and `wh_n150_civ2` two nights in
  a row (it times out in `MeshWatcherFixture.TensixTestWatcherSharedNocSameCmdBuf`); 58 other jobs passed twice.
  `act-jobs --dry-run` would open two p1 issues (one test, two SKUs) with the right range (870f8ca89 good,
  738fbb8b2 first failing) and rerun the bad end first. That rerun would now be refused (the run is older than
  GitHub's 30-day rerun window), and the watcher then says "No bisect" on the issue.

Not done or not verified:

- The live paths have never run: issues, comments on triage issues, author assignment, reruns, bisects, Slack,
  the agent, verification dispatches, `gh pr ready` and repairs. Everything is a dry run until
  `RUNTIME_PERF_WATCH_LIVE` is set.
- The real bisects and any verification dispatch have not run (they hold perf, civ2 and CI runners; tell
  metal-infra first). Whether the registry commands find their binaries in a `tt_bisect.sh` build
  (`build_metal.sh --build-all`) is checked by reading the scripts only.
- Neither unit nor perf can be tried live until they start again: as of Dec 17 the last scheduled unit run that
  started was Nov 23, and the last perf run Dec 11; every scheduled run since ended in `startup_failure`.
- No owner has agreed to the design yet.

## Decisions and their reasons

1. **No `--ci-bot` and no golden-update PR job.** Goldens moved into `tests/perf` on Nov 24 and were updated by
   hand once since (#67816, Dec 3), so a bot saves little. `--ci-bot` broke the `tests/perf` owner's deliberate
   rule that golden updates never run in CI, and it was the most contentious part of the review.
   `--confirm-with-run` stays; it is useful to people too. Revisit only if speedups turn out to be frequent, as a
   separate PR with numbers.
2. **STALE cases open an issue with the command.** When the same cases are STALE (faster than golden beyond the
   tolerance) in two runs in a row, the watcher opens or updates one issue per suite and environment (label
   `runtime-perf-golden-update`) with the case table, both runs and the exact
   `python -m tests.perf update --from-run ... --confirm-with-run ...` command, for a `[Test Only]` PR by a person.
   No bisect, agent or Slack for these. Reason: the update stays a human step, but nobody has to work out the
   command.
3. **The culprit's author fixes it first.** The bisect @-mentions the culprit commit's author and assigns the
   issue to them; an AI analysis comment may help, but no PR yet. Reason: the author knows the change best, and
   a bot PR in the first hours would compete with them.
4. **AI fix PR only as a fallback, with a shorter wait for p1.** If nobody acts within the grace period, the
   agent drafts a fix or revert. The wait is `RUNTIME_PERF_AUTOFIX_GRACE_HOURS` (48) working hours for p2 and
   `RUNTIME_PERF_AUTOFIX_GRACE_HOURS_P1` (8) for p1, Monday to Friday UTC. The priority is set when the issue
   opens and written in it (decision 13). Reason for the shorter p1 wait: a p1 is a suite slower on several
   environments or by more than 10 %, a sanity job, or a unit test failing on several SKUs; a day of red on those
   costs more than an unwanted draft PR, which the author can close. Acting means a comment by a person, a linked
   or connected pull request, or a commit that references the issue. `autofix:skip` opts out, `autofix:now` skips
   the wait.
5. **Verification before review.** The bot runs the scheduled runtime pipelines the change could affect (the path
   map `.github/runtime-autofix-pipelines.yaml`; limited to the issue's architecture and the mapped SKUs) on the PR
   branch, and judges them against main: a job blocks only if it failed on the PR but passed in main's latest
   scheduled run of the same job; jobs already failing on main don't block; jobs with no main result in 5 runs
   block; runs that never started or were cancelled block. Perf must show the issue's cases PASS or STALE and no
   new REGRESSION on that architecture. A unit or sanity issue's own pipeline always runs on the issue's SKU,
   and its job must succeed (decision 15). Reason: reviewers see evidence instead of an untested AI diff, and
   main's own red jobs do not hide the result.
6. **No automatic approval or merge.** Code owners (requested automatically when the PR leaves draft) and the
   culprit's author review and approve; the bot cannot approve, merge, enable auto-merge or use admin rights.
7. **Dry runs show the full text** of every issue they would open or update, in `<details>` blocks in the job
   summary, so the dry-run days after merge can be reviewed before going live.
8. **Never-started alerts for all four runtime workflows.** Perf keeps "no scheduled run passed in 24 h". Unit,
   integration and sanity are nightly, so they alert when no scheduled run was created in 36 h or the latest
   ended in `startup_failure`. Integration gets nothing else from this system.
9. **The Vault GitHub token is only for writing autofix PRs** (push, open, mark ready, back to draft), fetched per
   job and revoked at the end of it. `GITHUB_TOKEN` dispatches the bisects, the agent and verification runs.
   metal-infra must say how to request the Vault role for a GitHub Actions workflow.
10. **Unit and sanity are in, at the manager's request.** This reverses the earlier "leave unit, integration and
    sanity to the CI auto-triage bot". Reason: that bot files issues and pings owners but has no hardware bisect,
    no culprit author and no verified fix, and its last runtime issue was Aug 31 2026. To avoid two issue
    systems for one failure, the watcher looks for an open "CI auto triage" issue whose AUTO-TRIAGE-METADATA
    block names the same workflow (`(Runtime) Unit Tests`) and job (`runtime-unit-tests / <name> [<sku>]`, the
    form the bot writes). If there is one, it posts one comment there with its marker and the
    `runtime-ci-regression` label, and uses that issue from then on (updates are comments; on two passing
    nights it says so and removes its label instead of closing someone else's issue). A closed triage issue
    does not count. Confirm with metal-infra that this is acceptable, and that they still want perf on the
    triage bot's denylist.
11. **Autofix PRs carry tt-metal's existing labels** `pr-complexity:*`, `pr-risk:*` and `pr-priority:*`, computed
    by rules from facts, never from the AI's rating (which only appears in the PR body as information):
    complexity from the diff size (`RUNTIME_PERF_AUTOFIX_MAX_LINES` 60, `RUNTIME_PERF_AUTOFIX_MAX_FILES` 3),
    priority from the issue, risk after verification (low only when every pipeline passed and the change touches
    only the culprit's files and no `shared_paths`).
12. **AI PRs wait for pre-commit, clang-tidy and PR Gate.** The agent's `precommit` job runs the repository's
    pre-commit hooks on the changed files (read-only token, and never on a diff that touches the hooks'
    scripts), keeps their fixes, and records a failure. After runtime verification passes, the PR leaves draft
    only so that PR Gate (which skips drafts, and runs clang-tidy) and the static checks run; a `checks` round in
    the verify workflow waits for both, and requests review only when both passed on the current head. A check
    that errors, is missing or did not run after the PR left draft counts as failed, and the PR goes back to
    draft. Reason: code owners should never review a PR that fails the checks every human PR must pass.
13. **Priority at issue time.** Perf: p1 when the suite regressed on two or more environments or a case is more
    than `RUNTIME_PERF_AUTOFIX_P1_PCT` (10) % slower. Unit and sanity: p1 for any sanity job, or a test failing on
    two or more SKUs; p2 otherwise. It is written in the issue (or our comment on a triage issue) and updated when
    it changes.
14. **The repair loop and its stop rules.** When PR Gate, the static checks or pre-commit fail on an autofix PR,
    `verify-checks` decides from facts, not from the AI:
    - a failure before the check itself ran (runner, checkout, container) or a check that also fails on main is
      rerun once; failing again stops the loop;
    - otherwise the agent runs in `repair` mode with the PR diff and the last 80 lines of each failed check's log
      (untrusted), and returns a whole replacement diff or `give_up`; the post job checks it like a first draft
      and pushes one "Repair attempt N" commit on top of the PR head;
    - the loop stops (draft, `autofix:needs-human`, one comment on the issue) when the AI gives up, the repair is
      refused or unchanged, the same check fails with the same error signature after a repair, a check did not
      run, or the PR used `max_rounds_per_pr` (3) attempts. The first draft is attempt 1, so at most two
      repairs. The limit, the size limits and the protected paths are read from main.
    The attempts and their results are one table comment on the PR. Reason: most failures on bot PRs are
    formatting, lint or a small build error; a person should only see the PR when it passes or the bot is stuck.
15. **Unit and sanity regressions.** A regression is a matrix job that failed its test step (`failure` or
    `timed_out`) in this scheduled run and in the previous scheduled run that ran it; nights that skipped or
    cancelled it do not count. A job that failed in any other step (set-up, download, container) is infra: it is
    listed in the job summary and gets no issue or bisect. One issue per pipeline and job with the SKU, both run
    links, the last passing and first failing commits, the registry command, the team and the last 60 lines of
    the failing action (colours stripped, @-mentions and HTML comments defused); updated when the failing step,
    the error signature or the priority changes; closed after two passing nights. Before bisecting, the failing
    job is rerun at the first failing commit; if it passes the issue says "not reproducible, likely flaky" and
    nothing is bisected; if the rerun did not finish it is not a confirmation either. The bisect runs the
    registry command with `ARCH_NAME` as the impl workflow sets it, on the SKU's runner (`wh_n150_civ2`,
    `wh_n300_civ2`, `bh_p150b_civ2`; other SKUs get no bisect and the issue says so). The author, analysis,
    grace and fix flow is the same as perf, with `tests/` protected.
16. **At most 3 bisects per watcher run**, perf and jobs together; the rest are queued as a marker on the issue
    and started first by the next watcher run. Verification rounds are limited by `max_rounds_per_pr`.
17. **AI marking.** Every AI-written PR and commit says so: labels `ai-generated` and `automated`, a title starting
    `[autofix · needs human review] [Bug fix]` (the category CONTRIBUTING.md asks for), the first line of the body
    "Drafted by AI (Claude) ...", and an `AI-generated: runtime perf auto-fix` trailer on every commit, repairs
    included.
18. **Security rules.** See the table below; each is enforced in code or workflow config, and most are checked by
    a test in `.github/scripts/test_runtime_perf_watch.py` that fails if a workflow changes.

| Rule | Where it is enforced | Test or lint |
|---|---|---|
| The bot never approves, merges, enables auto-merge, uses admin, force-pushes, or pushes anywhere but `auto/runtime-perf-autofix-*` | post job pushes only `HEAD:refs/heads/${BRANCH}`; no merge or review commands anywhere | `test_the_bot_never_merges_approves_force_pushes_or_skips_ci` |
| No `[skip ci]`, no skipped hooks | `clean_text` defuses CI-skip markers in AI text; commits never use `--no-verify` or `SKIP=` | same test; `test_clean_text_removes_what_could_act_on_github` |
| Autofix and repair diffs never change workflows, tests, goldens, tolerances, benchmarks, CODEOWNERS or instruction files | `PROTECTED_PATHS` from main, in the precommit job (before hooks run) and again in the post job; the AI's tools deny those paths too | `test_protected_paths`, `test_a_job_fix_that_touches_tests_is_refused` |
| A repair adds no skip/xfail/disable marker, `continue-on-error` or `\|\| true` | `diff_problems` in the easy gate, on the full diff | `test_the_gate_refuses_a_diff_that_hides_a_failure` |
| Every check fails closed | missing, errored, cancelled or not-yet-run checks and runs count as failures; unknown verification results block; an unconfirmed bad end starts no bisect | `test_verify_checks_*`, `test_collect_*`, `test_job_issue_verification`, `test_a_bad_end_that_passes_when_rerun_is_reported_flaky` |
| Least privilege | `permissions: {}` at workflow level (stricter than the `contents: read` default in copilot-instructions), scopes per job; the AI job has a read-only token, no id-token, no shell; only `post` writes | `test_workflows_start_with_no_permissions_and_never_use_pull_request_target`, `test_the_ai_job_has_no_write_token_no_id_token_and_no_shell`, `test_the_jobs_watcher_runs_from_main_with_least_privilege` |
| Text from others is data; AI text is cleaned before posting | the prompt says so; issue markers are trusted only from `github-actions[bot]`; log excerpts and AI text go through `clean_text` | `test_job_issue_text_trusts_only_the_watcher`, `test_the_log_excerpt_is_defused`, `test_clean_text_*` |
| Scripts come from main; no `pull_request_target`; no `${{ }}` in `run:` | checkouts with a write token use `ref: main`; values go through `env:` | `test_checkouts_with_a_write_token_run_scripts_from_main`, `test_workflows_start_with_no_permissions_and_never_use_pull_request_target`, `test_no_expression_inside_a_run_block` (the three autofix workflows); `test_the_bisect_runners_exist_in_bisect_dispatch_with_the_sku_runner` (no input in a `run:` of bisect-dispatch) |
| Actions pinned to a full SHA; `persist-credentials: false` | every `uses:` in the autofix workflows | `test_actions_are_pinned_and_checkouts_keep_no_credentials` |
| The loop cannot raise its limits | `max_rounds_per_pr`, the size limits, `issue_pipelines` and the protected paths are read from the main checkout | indirectly, `test_checkouts_with_a_write_token_run_scripts_from_main` and `test_the_jobs_watcher_runs_from_main_with_least_privilege`; no test reads a limit from a PR branch, because nothing does |

Not enforceable here: that the Vault role's token is short-lived and scoped to tt-metal (metal-infra sets the
role; the workflow revokes the token at the end of each job), that branch protection forbids pushes to main by
the bot (repository settings), and that CODEOWNERS review is required (branch protection).

Earlier decisions that still hold:

- **TT-Skills for the agent.** The agent fetches AutoDebug and AutoFix at `TT_SKILLS_SHA`.
- **Agent never re-baselines.** It cannot edit goldens, tolerances, tests, workflows, instruction files, the perf
  harness or the benchmark sources, so it cannot make a case pass by measuring less work.
- **Dry run by default.** Nothing writes to GitHub or Slack until `RUNTIME_PERF_WATCH_LIVE=true`.

## How it flows

1. **Detect.** `runtime-perf-watch.yaml` runs on `workflow_run` of the scheduled runs on main, with scripts from
   main. Perf: `classify` compares this run's and the previous run's `perf_results_*` with the goldens. Unit and
   sanity: `classify-jobs` compares each matrix job with the previous scheduled run that ran it (decision 15).
2. **Issue.** `act` / `act-jobs` open, update and close issues (`runtime-perf-regression`,
   `runtime-perf-golden-update`, `runtime-ci-regression`), or comment on an open triage issue (decision 10).
3. **Confirm (unit and sanity).** The first failing night's job is rerun; its completion starts the watcher again,
   which reads the result.
4. **Bisect.** Within the budget of 3 per run, `bisect-dispatch.yaml` on the SKU's or perf runner, last good to
   first bad.
5. **Author assigned.** The bisect posts the culprit, @-mentions its author and assigns the issue, and asks the
   agent for an analysis comment.
6. **Grace period.** Every watcher run checks each open issue; when nobody acted within the wait for its
   priority, or on `autofix:now`, it starts the agent in `fix` mode once per culprit.
7. **Draft PR.** The AI job drafts; the precommit job runs the hooks; the post job checks the easy gate and opens a
   draft PR (Vault token), labelled as AI-made, with `pr-complexity` and `pr-priority`.
8. **Runtime verification.** The verify workflow dispatches the mapped pipelines (and the issue's own pipeline on
   its SKU) on the PR branch, then judges them against main and sets `pr-risk`.
9. **PR Gate and static checks.** Passed with `pr-risk:low`: the PR leaves draft so they run; the `checks` round
   requests review from the culprit's author and labels `autofix:verified` once both pass.
10. **Repair.** A failed check starts the repair loop (decision 14); a verification failure stops with
    `autofix:needs-human`.

Daily, `health` sends one Slack alert listing every runtime workflow that stopped starting. Weekly, `metrics`
writes green runs, time to detect and autofix PR outcomes to the job summary.

## Settings

Repository variables:

| Variable | Default | Effect |
|---|---|---|
| `RUNTIME_PERF_WATCH_LIVE` | unset | `true` makes the watch and verification act; otherwise dry runs only |
| `RUNTIME_PERF_AUTOFIX_GRACE_HOURS` | 48 | working hours the author has before fix mode starts, p2 |
| `RUNTIME_PERF_AUTOFIX_GRACE_HOURS_P1` | 8 | the same for p1 issues |
| `RUNTIME_PERF_AUTOFIX_MAX_LINES` | 60 | changed lines for `pr-complexity:medium`, and the easy gate's limit |
| `RUNTIME_PERF_AUTOFIX_MAX_FILES` | 3 | changed files for the same |
| `RUNTIME_PERF_AUTOFIX_P1_PCT` | 10 | slowdown above which a perf issue is p1 |
| `RUNTIME_PERF_BOT_VAULT_ROLE` | unset | OSPO Vault role for the PR token |
| `RUNTIME_PERF_BOT_GITHUB_TOKEN` | unset | Vault GitHub token name (a placeholder until metal-infra names it) |

In `.github/runtime-autofix-pipelines.yaml` (read from main): `rules`, `always`, `skus`, `max_rounds_per_pr` (3),
`shared_paths`, and `issue_pipelines` (`[unit, sanity]`, the pipelines whose job issues may get an AI fix).

Secret: `RUNTIME_PERF_AUTOFIX_API_KEY` (Anthropic key) turns on the agent.

Labels:

| Label | Set by | Meaning |
|---|---|---|
| `runtime-perf-regression` | watcher | a perf suite regressed on an environment in two runs in a row |
| `runtime-perf-golden-update` | watcher | the same cases were STALE in two runs; the issue has the update command |
| `runtime-ci-regression` | watcher | a unit or sanity job failed its test step two nights in a row (also added to an adopted triage issue) |
| `autofix:skip` | a person | never start an AI fix PR for this issue |
| `autofix:now` | a person | start the AI fix PR without waiting for the grace period |
| `autofix:verified` | verify workflow | verification and the PR checks passed; review requested |
| `autofix:needs-human` | agent or verify workflow | the PR stays a draft; the reason is on the issue |
| `ai-generated`, `automated` | agent | the PR was written by the AI agent |
| `pr-complexity:*`, `pr-priority:*` | agent, when the draft opens | decision 11 |
| `pr-risk:*` | verify workflow, each round | decision 11 |

## Who to ask

- metal-infra: they own `.github/`. Review of the workflows, the triage-bot overlap (decision 10), the Slack
  channel (currently the `SLACK_METAL_INFRA_PIPELINE_STATUS_ALERT` webhook), perf and civ2 runners for bisects
  and verification runs, the Vault role, and why unit and perf stopped starting.
- Anirudh Sathiya Narayanan, author of `tests/perf`: light review of `--confirm-with-run`, the only change there.
- Camilo Vega: the Vault and GitHub app setup he used for tt-blaze.
- skrsticTT and Miguel Tairum: their autofix prompts; Miguel's `tt-autodebug` plugin is what the agent follows.
- Pavle Petrovic: Sanity auto-triage and AI failure summaries, which overlap with the unit and sanity issues.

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
python3 .github/scripts/runtime_perf_watch.py --repo tenstorrent/tt-metal classify-jobs --run-id <unit or sanity run> \
    --out /tmp/jobs.json
GITHUB_STEP_SUMMARY=/tmp/jobs.md python3 .github/scripts/runtime_perf_watch.py --repo tenstorrent/tt-metal \
    act-jobs --decision /tmp/jobs.json --dry-run
python3 .github/scripts/runtime_perf_watch.py --repo tenstorrent/tt-metal health --dry-run
python3 .github/scripts/runtime_perf_watch.py --repo tenstorrent/tt-metal metrics --days 30
python3 .github/scripts/runtime_perf_watch.py --repo tenstorrent/tt-metal verify-start --pr <autofix PR> --dry-run
```

The real bisect, once metal-infra knows (it holds a runner for up to an hour per commit). Use a scratch issue:

```bash
gh workflow run bisect-dispatch.yaml --repo tenstorrent/tt-metal --ref msudumbrekar/runtime-perf-autofix \
  -f runner-label=N150-civ2 -f commit-range=<good>,<bad> -f test-script="$(cat script.sh)" \
  -f issue-number=<scratch issue> -f timeout=10 -f attempts=3 -f tracy=true -f nd-mode=false \
  -f download-artifacts=true
```

Gotchas seen on the reserved Blackhole machine:

- `/tmp` and `/var/tmp` are wiped; work under `/localdev/msudumbrekar` and push often.
- The home directory fills up. Point caches elsewhere before committing, or pre-commit fails:
  `export XDG_CACHE_HOME=/localdev/msudumbrekar/.cache PRE_COMMIT_HOME=$XDG_CACHE_HOME/pre-commit`.
- The system `gh` (2.4) lacks `run download --pattern`; a newer one is in `/localdev/msudumbrekar/.local/bin`.
- Pushing changes under `.github/workflows/` needs a token with the `workflow` scope
  (`gh auth refresh -h github.com -s workflow`); `git -c credential.helper= -c
  'credential.helper=!gh auth git-credential' push` uses the `gh` token instead of the stored VS Code one.
- Stage files by name: the checkout may show unrelated submodule changes (`tt_metal/third_party/umd`).
- The jobs API returns HTTP 502 for pages of 100 jobs on the unit matrix; the watcher reads 50 per page.

## Next steps

1. Tests before merge: the commands under "Working on it", including the dry runs against real runs.
2. metal-infra: review of `.github/`; the triage-bot overlap and comments on its issues (decision 10); the Slack
   channel; runners for bisects (3 per watcher run) and verification runs; the Vault role; and the startup
   failures of unit (since Nov 24) and perf (since Dec 11), without which neither can be tried live.
3. Team buy-in on "author first, then AI fix PR after the grace period", the 8-hour p1 wait, and code owners
   receiving bot PRs.
4. Light review of `tests/perf` by its owners (only `--confirm-with-run`).
5. Remove `tests/perf/autofix/` (or move it to a design doc), mark ready, merge.
6. Read a few days of dry-run summaries, then set `RUNTIME_PERF_WATCH_LIVE=true`.
7. Optional, last: the Vault token and the Anthropic API key turn on analysis comments and AI fix PRs.

## Open questions

- Agent reasoning effort: the agent uses `high`; Mark O'Connor recommends `xhigh` for AutoDebug.
- Queueing the merge automatically after a code owner approves a `pr-risk:low` / `pr-complexity:low` PR (later,
  once the PRs are trusted).
- Whether a pipeline run dispatched with `GITHUB_TOKEN` triggers `workflow_run` when it completes. If it does not,
  collect by hand with `gh workflow run runtime-perf-autofix-verify.yaml -f pr-number=<n> -f action=collect`, or
  add a schedule.
- A "referenced" commit event counts as the author acting, even on a branch that never merges.
- Whether metal-infra accepts our comment and label on tt-auto-triage issues, or wants the triage bot to defer
  to (or replace) ours for runtime unit and sanity.
- The bisect timeout is the registry entry's per-SKU timeout (5 to 10 minutes); a test near its budget may need
  more on a bisect runner, and a timeout counts as a skipped commit, not a bad one.
- More SKUs could bisect once `bisect-dispatch.yaml` gets their runners (`wh_n300_civ2` is the only N300; galaxy,
  LLMBox, LoudBox and the viommu Blackhole SKUs have none today).
