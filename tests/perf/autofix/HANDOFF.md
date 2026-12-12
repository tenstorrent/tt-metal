# Runtime perf auto-fix: handoff

Read this first if you pick the work up on another machine, or as an agent in a new session. The design and
its reasoning are in [PLAN.md](PLAN.md), the original plan as written. This file says what is built, what is
not, and how to continue. Owner: Manish Sudumbrekar (`msudumbrekar`, Slack `U099A7FMKL2`).

Before the branch merges, delete this folder or move it to a design doc; it is working notes, not code.

## Status

Branch `msudumbrekar/runtime-perf-autofix`, pushed, no PR yet. All five plan phases have code. Nothing has run on
GitHub yet, because the new workflows only run from main.

| Piece | Files | Checked |
|---|---|---|
| `--ci-bot` golden updates in CI (cannot force) | `tests/perf/update.py`, `__main__.py`, `session.py`, unit tests | 68 unit tests pass |
| Watcher: classify runs, issues, Slack, metrics | `.github/scripts/runtime_perf_watch.py`, `test_runtime_perf_watch.py` | 11 tests pass; `classify` and `act --dry-run` run against real runs |
| Watch workflow and golden-update PR job | `.github/workflows/runtime-perf-watch.yaml` | `actionlint` clean |
| Bisect on perf runners, culprit posted on the issue | `.github/workflows/bisect-dispatch.yaml` | `actionlint` findings same as main; culprit parser tested |
| Claude-drafted fix PRs (draft, human review) | `.github/workflows/runtime-perf-autofix-agent.yaml` | `actionlint` clean; diff checks tested in a scratch repo |

Not done or not verified:

- The live paths have never run: creating, editing and closing issues, starting bisects, Slack posts, the
  golden PR push and the agent. Everything is a dry run until `RUNTIME_PERF_WATCH_LIVE` is set (below).
- No owner has agreed to the design yet (see Phase 0).
- PLAN.md's Phase 3 allows the agent to re-baseline with a justification. The code does not: the agent can never
  touch goldens, tolerances or workflows, and a person re-baselines with `--force`. Change it only if the owners ask.
- The autofix PR body has no CI badge links (PLAN.md lists them).
- Later scope from PLAN.md (runtime unit tests, issue-only) is not started.

PLAN.md's to-do list says every item is completed. That means the code exists; the Phase 0 items (owner
agreement, Vault token) are only drafted.

## Decisions and their reasons

- **Why this started.** Almeet suggested tt-metal get auto-fix like the model repos and tt-blaze. Manish asked
  Camilo Vega (tt-blaze bot PRs for perf baselines) and Miguel Tairum (model-side auto-fix). Miguel pointed
  to [tenstorrent/skills](https://github.com/tenstorrent/skills).
- **Perf only in this PR.** Perf cases have numbers and goldens, so the bot can judge them and a speedup has a
  mechanical fix. Other suites are a follow-up (see below), kept out so the `--ci-bot` change gets a focused
  review.
- **Why `--ci-bot` exists.** Goldens are measured, not chosen: every golden records the CI run it was copied
  from. Tolerances in `tests/perf/suites.yaml` are what test writers decide, and the bot never touches them.
  A test also fails when a case gets more than its tolerance faster (STALE), so after a real speedup someone must
  re-record the golden; Anirudh does it by hand today (#67816). `--ci-bot` lets a bot propose that re-recording
  in a PR, only for speedups seen in two runs. If Anirudh declines, drop `--ci-bot` and the `golden-pr` job and
  have the watcher comment the command to run on the issue instead.
- **TT-Skills for the agent.** Manish wants the agent to use Miguel's skills rather than a custom prompt. The
  agent fetches AutoDebug and AutoFix at `TT_SKILLS_SHA` and keeps only the perf inputs, the decision, the
  protected paths and the JSON output.
- **Agent never re-baselines.** It cannot edit goldens, tolerances or workflows; that stays a human `--force`.
  It also cannot edit the perf harness or the benchmark sources, so it cannot make a case pass by measuring
  less work.
- **Dry run by default.** Nothing writes to GitHub or Slack until `RUNTIME_PERF_WATCH_LIVE=true`.
- **Existing alerts.** The perf jobs already post a Slack alert per failed job (`slack-report`). The watcher
  adds deduplicated issues, bisects, and alerts when the workflow never starts, which today alerts no one.

## Beyond perf (follow-up, not started)

Main, Nov 7 to Dec 7 2026:

| Workflow | Runs | Passed | Failed | Never started | Repeated failures |
|---|---|---|---|---|---|
| (Runtime) Performance Tests | 100 | 20 | 12 | 58 | covered here |
| (Runtime) Unit Tests (nightly) | 29 | 5 | 5 | 19 | `runtime_sd_debug_tools_device_dispatch` on `wh_n300_civ2` and `wh_n150_civ2` |
| (Runtime) Integration Tests (nightly) | 26 | 2 | 7 | 17 | `galaxy_trace_exec_buf_end`, `galaxy_eth` on Galaxy |
| (Runtime) Sanity Tests (nightly) | 29 | 23 | 1 | 5 | none |

In order of value:

1. "Never started" alerts for all four: make `health` in `runtime_perf_watch.py` take a list of workflows.
2. One issue per test job failing in two nightly runs in a row, from the GitHub jobs API (no artifacts needed).
3. Bisect those with the failing job's command on N150/N300 runners.
4. Drafted fixes for functional failures with the same TT-Skills agent, fed the failure logs.
5. Galaxy integration failures: issue only, routed to infrastructure triage.

## PR description

Template sections: PR Category (Feature), Summary, Notes for reviewers, Verification, Code owners. Title:
`[Feature] Runtime perf auto-fix: watch scheduled perf runs, auto-bisect regressions, bot PRs for goldens and
drafted fixes`. Leave the code-owner ping unticked until Anirudh has seen `--ci-bot`.

## How it flows

1. `(Runtime) Performance Tests` finishes a scheduled run on main; `runtime-perf-watch.yaml` starts.
2. `runtime_perf_watch.py classify` downloads this run's and the previous run's `perf_results_*` artifacts,
   compares both with the goldens on main and writes `decision.json`. Report-only suites (`enforce: false`)
   are ignored.
3. `act` opens one issue per suite and environment whose same cases regressed in both runs (hidden marker
   `<!-- runtime-perf:<suite>:<env> -->`, label `runtime-perf-regression`), updates it when the cases change,
   and closes it after two passing runs. For a new issue it finds the last good and first red commits and, on
   `wh_n300_perf` or `bh_p150_perf`, starts `bisect-dispatch.yaml` with the harness and golden pinned.
4. `bisect-dispatch.yaml` posts the culprit on the issue and starts `runtime-perf-autofix-agent.yaml`, which
   drafts a fix, revert or "no fix". A separate job refuses diffs to workflows, goldens, `tests/perf/` (harness
   and tolerances), the benchmark sources and instruction files, then opens a draft
   `[autofix · needs human review]` PR. Nothing merges automatically.
5. When the same cases are STALE (faster than golden) in both runs, the `golden-pr` job runs
   `python -m tests.perf update --ci-bot --confirm-with-run` and opens a PR from `auto/runtime-perf-goldens`.
6. Daily: Slack alert if no scheduled run passed in 24 h. Weekly: metrics in the job summary.

## Turning it on

Repository settings a tt-metal admin sets, in this order:

1. Merge with nothing set. The watch runs dry and writes "Would ..." to its job summary. Read a few days of it.
2. Variable `RUNTIME_PERF_WATCH_LIVE=true`: issues, bisects and Slack go live.
3. OSPO Vault (ticket): role `tenstorrent--tt-metal--runtime-perf-bot`, token
   `tenstorrent--tt-metal--runtime-perf-goldens-pr` (`contents: write`, `pull-requests: write`, app
   `tenstorrent-vault-tokens-prod`, as tt-blaze's perf-baseline PRs). Then variables
   `RUNTIME_PERF_BOT_VAULT_ROLE` and `RUNTIME_PERF_BOT_GITHUB_TOKEN`: golden and autofix PRs go live.
4. Secret `RUNTIME_PERF_AUTOFIX_API_KEY` (Anthropic key): the agent goes live.

Defaults in the workflow `env` blocks: reviewers `msudumbrekar`, Slack owner `U099A7FMKL2`, golden PRs skip
`bh_p150_perf` (noisy).

## Phase 0: who to ask (drafts, not sent)

- Anirudh Sathiya Narayanan, author of `tests/perf`: OK the `--ci-bot` exception to "updates never run in CI".
  It cannot force, skips report-only suites, only writes speedups seen in two runs, and only via a reviewed PR.
- Camilo Vega: the Vault and GitHub app setup he used for tt-blaze (tt-blaze#6827, `perf-baseline-pr` in
  `nightly.yaml`).
- skrsticTT and Miguel Tairum: their autofix prompts and lessons. Miguel's
  [tenstorrent/skills](https://github.com/tenstorrent/skills) `tt-autodebug` plugin (`autodebug`, `autofix`) is
  for interactive debugging with hardware; the issue body points owners to it. The autofix agent follows the
  same AutoDebug and AutoFix method, fetched at the commit pinned by `TT_SKILLS_SHA` in
  `runtime-perf-autofix-agent.yaml`; bump it to pick up their improvements.

## Working on it

```bash
git fetch origin && git checkout msudumbrekar/runtime-perf-autofix
python3 -m pytest --noconftest tests/perf/unit
(cd .github/scripts && python3 -m pytest --noconftest test_runtime_perf_watch.py)
actionlint .github/workflows/runtime-perf-watch.yaml .github/workflows/runtime-perf-autofix-agent.yaml
```

Try the watcher against real runs without writing anything (needs `gh` 2.20 or newer for `run download --pattern`):

```bash
python3 .github/scripts/runtime_perf_watch.py classify --run-id <scheduled run id> --cache /tmp/perf-cache
python3 .github/scripts/runtime_perf_watch.py act --dry-run --cache /tmp/perf-cache
```

Gotchas seen on the reserved Blackhole machine:

- `/tmp` and `/var/tmp` are wiped; work in `/localdev/msudumbrekar/tt-metal` and push often.
- The home directory (9.4 GB) fills up. Point caches elsewhere before committing, or pre-commit fails:
  `export XDG_CACHE_HOME=/localdev/msudumbrekar/.cache PRE_COMMIT_HOME=$XDG_CACHE_HOME/pre-commit`.
- Pushing changes under `.github/workflows/` needs a token with the `workflow` scope
  (`gh auth refresh -h github.com -s workflow`). The stored VS Code git credential needs SAML re-authorization;
  `git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push` uses the `gh` token instead.
- Stage files by name: the checkout may show unrelated submodule changes (`tt_metal/third_party/umd`).

## Next steps

1. Send the Phase 0 messages; open the draft PR once the owners have seen the design.
2. After merge, read the dry-run summaries, then set `RUNTIME_PERF_WATCH_LIVE`.
3. File the OSPO Vault ticket and ask for the API key.
4. Remove this folder before merging, or move it to a design doc.
