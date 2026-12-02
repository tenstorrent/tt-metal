# HAL perf-generation experiment

Can AI agents optimize Blackhole LLK code better when it is written on the HAL than when it uses raw TT/TTI
instruction macros? Three autonomous Claude Code agents got the same task: make `tt_llk_blackhole/llk_lib` faster,
as measured by the LLK perf tests. Each worked alone, on its own tree and chips.

| Arm | Model | Starting tree | Spend | Attempts / kept |
|---|---|---|---|---|
| `tt-fable` | Fable 5.2 | `main` @ `a02666f6101` (production TT/TTI `llk_lib`) | $120 | 22 / 6 |
| `hal-fable` | Fable 5.2 | `njokovic/HAL-blackhole-port-final` @ `5f0e679f5e3` + code-size and perf fixes | ~$72 | 18 / 7 |
| `hal-opus` | Opus 5.5, xhigh effort | same as `hal-fable` | $100 | 24 / 7 |

This folder records the experiment: every script that set it up, ran it, watched it and scored it, plus the
results of each arm.

## Layout

```
HAL_experimental/
├── README.md            this file
├── .env.example         every path and setting the scripts need; copy to .env (git-ignored) and fill in
├── env.sh               sourced by every shell script: loads .env, `need VAR` stops on a missing setting
├── halx_env.py          the same for the Python scripts
├── prompts/             what the agents were told
│   ├── brief.tmpl.md      the task brief (one per arm, @LLK@/@ARM@ filled with the arm's paths)
│   └── docs_note.md       note appended for HAL arms that had the HAL design docs
├── setup/               building the arms
│   ├── setup.sh           export each tree into a fresh git repo ("Baseline." commit), shared toolchain, empty log
│   ├── make_tools.sh      per-arm llk-test / llk-log wrappers, brief.md, Claude Code deny-list settings
│   ├── start_daemon.sh    one chip-queue daemon per arm, on that arm's chips
│   ├── run_opus.sh        rebuild both arms for an Opus rerun (fallback rule)
│   └── bwrap.apparmor     AppArmor profile that lets bubblewrap create user namespaces on Ubuntu
├── sandbox/
│   └── sandbox.sh         bubblewrap jail: read-only /, empty tmpfs home, only the arm dir writable, private /tmp and PIDs
├── run/                 starting and resuming agents
│   ├── launch.sh          claude -p "$(cat brief.md)" inside the sandbox, $200 cap, stream-json transcript
│   ├── resume.sh          resume the same session after an infrastructure interruption (cost and cap carry over)
│   └── hal_docs_resume.sh stop Fable HAL when its queue is idle and resume it with the HAL docs note
├── agent_tools/         the only tools the agent used to touch hardware and the log (templates: make_tools.sh fills @ARM@/@LLK@)
│   ├── llk-test           compile this tree and run a test through the arm's own chip queue
│   └── llk-log            append one attempt record to log.jsonl
├── queue/
│   └── chip_queue_daemon.py  the daemon outside the sandbox that compiles and runs queued jobs on the arm's chips
├── monitor/             watching the run (no intervention in the agents)
│   ├── status.py          progress summary per arm
│   ├── watch_problems.sh  exits when an arm dies, a chip job crashes or a test file changes
│   ├── watch_kept.sh      exits on a new kept record (used to refresh the live page)
│   └── backup_runs.sh     copies perf run reports every 5 min (the perf framework prunes old run dirs)
├── analysis/            scoring
│   ├── sweep_race.py      baseline vs final perf sweep per arm: L1_TO_L1 TILE_LOOP per-test sums, suite average
│   ├── compare_cycles.py  all arms on one scale (TT/TTI baseline = 100), mean over the common tests
│   ├── gen_page.py        builds the live comparison page
│   └── page_tmpl.html     template for that page
└── results/
    ├── usage.json         cost and token usage per arm, from the transcripts
    ├── cmp_cycles.json    output of compare_cycles.py (common-scale cycles per test)
    ├── cmp_cycles_v56.json  frozen per-kernel values used where a Fable HAL baseline run dir was pruned
    └── <arm>/
        ├── brief.md       the exact prompt that arm received (its absolute paths written as $EXP / $EXP_OPUS_HAL)
        ├── model, started_at, resumes, resumed_at, docs_added_at, pauses.json, cost_adjust_usd
        ├── final.json     the agent's own report: summary, kept commits, measured deltas, ideas not kept
        ├── log.jsonl      one record per attempt: file, function, idea, kept/reverted, cycles before/after
        ├── sweep_race*.json  sweep_race.py output (final and, where taken, earlier checkpoints)
        ├── git_log.txt    the arm's history: "Baseline." plus one commit per kept change
        └── patches/       every kept change as a git patch, applicable to that arm's starting tree
```

## How a run worked

1. `setup.sh` exports the arm's `tt_metal/tt-llk` (plus the read-only headers the LLK build needs from `tt_metal/hw`,
   `hostdevcommon` and `ttnn`) with `git archive` into `$EXP/<arm>/repo` and makes a new git repo with one
   commit, `Baseline.`. No history or branch names reach the agent. Both arms get the same `.claude` skills and agents,
   the same SFPI toolchain and the same Python test environment.
2. `make_tools.sh` writes the arm's `brief.md`, its `llk-test` / `llk-log` wrappers and a Claude Code `settings.json`
   that denies edits to tests, `tools/tests`, `.claude`, the wrappers, the queue and the log, and denies `git push`,
   `tt-smi`, `pip`, `sudo` and web access.
3. `start_daemon.sh` starts the arm's chip-queue daemon outside the sandbox on that arm's two Blackhole chips.
4. `launch.sh` runs `claude -p "$(cat brief.md)"` once, non-interactively, inside `sandbox.sh`, with
   `--max-budget-usd 200` and the full stream-json transcript written to `transcript.jsonl`.
5. The agent loops on its own: profile, change the LLK, `llk-test` functional and perf tests, commit or revert,
   `llk-log` every attempt, and keep `final.json` current. It stops when it runs out of ideas or budget.
6. Scoring: `sweep_race.py` compares each arm's own baseline and final full perf sweeps; `compare_cycles.py` puts all
   arms on one scale.

Isolation: one bubblewrap sandbox per arm (no `/dev/tenstorrent`, no SSH or GitHub tokens, private `/tmp` and PID
namespace), separate chips, separate queues, and no shared notes, memory or logs. Neither brief mentions the other
arm. All arms had the repo's LLK skills and ISA docs; the HAL arms also had the 15 HAL Confluence design pages as
Markdown (Fable HAL from 2026-11-30 21:52, partway through; Opus HAL from the start).

## Timeline

- 2026-11-30 16:53 UTC: Fable arms launched (`tt-fable`, `hal-fable`).
- 2026-11-30 18:24: `tt-fable` lost its login (infrastructure); resumed in the same session at 19:21.
- 2026-11-30 21:52: `hal-fable` given the HAL design docs and resumed in the same session.
- 2026-12-01 08:46: `hal-fable` finished on its own (first stop); resumed 14:38 with no time limit.
- 2026-12-01 09:47: `hal-opus` launched.
- 2026-12-01 14:29: `tt-fable` finished ($120.19, 6 kept).
- 2026-12-01 21:32: `hal-opus` finished ($99.77, 7 kept).
- 2026-12-01 22:00: `hal-fable` finished (~$72, 7 kept).

## Results in one line

On a common scale where the TT/TTI starting point is 100 (mean over 62 perf tests, lower is faster):
TT/TTI 100 → 94.1, HAL Fable 96.0 → 93.7, HAL Opus 96.1 → 92.4. Against its own start, TT/TTI gained 5.3%,
HAL Fable 2.5%, HAL Opus 3.9%. One run per arm, so read this as a strong hint rather than proof.

## Configuration

Nothing in the scripts is hard-coded to a machine. Copy `.env.example` to `.env` next to it and fill in absolute paths:

| Setting | Used by | What it is |
|---|---|---|
| `MAIN_REPO`, `HAL_REPO` | `setup.sh` | tt-metal checkouts the TT/TTI and HAL arms are exported from |
| `EXP` | all | directory of one run; each arm lives in `$EXP/<arm>` |
| `EXP_OPUS_HAL`, `EXP_OPUS` | analysis, monitor, `run_opus.sh` | the Opus HAL run and the optional full Opus rerun |
| `SHARED_DIR` | `setup.sh`, `sandbox.sh` | read-only toolchain shared by all arms (SFPI copy) |
| `TOKEN_FILE` | `launch.sh`, `resume.sh` | long-lived Claude Code token (`claude setup-token`) |
| `CLAUDE_HOME_RO` | `sandbox.sh` | directory holding `bin/claude`, bound read-only into the sandbox |
| `CLAUDE_CREDENTIALS` | `setup.sh` | optional credentials file copied into each arm's config |
| `CHIPS_TT`, `CHIPS_HAL` | `start_daemon.sh`, `watch_problems.sh` | chips per arm |
| `SWEEP_BACKUP`, `OUT_DIR` | analysis, `backup_runs.sh` | perf-run backups; where `cmp_cycles.json` and the page go |

A variable set in the environment overrides `.env` (for example `EXP=/other/run run/launch.sh hal`). `.env` and the
token file are never committed; `.gitignore` here ignores `.env`.

## Running it

```bash
cp .env.example .env && $EDITOR .env
sudo cp setup/bwrap.apparmor /etc/apparmor.d/bwrap && sudo apparmor_parser -r /etc/apparmor.d/bwrap   # Ubuntu only
setup/setup.sh && setup/make_tools.sh
setup/start_daemon.sh tt && setup/start_daemon.sh hal
run/launch.sh tt &  run/launch.sh hal &                      # MODEL=opus EFFORT=xhigh for the Opus arm
monitor/watch_problems.sh                                     # returns on a problem or when an arm finishes
PY=$MAIN_REPO/tt_metal/tt-llk/tests/.venv/bin/python               # any Python with pandas
$PY analysis/sweep_race.py tt && $PY analysis/sweep_race.py hal && $PY analysis/compare_cycles.py
```

`llk-test` calls `.claude/scripts/chip_queue.py` from the arm's own tree (it comes from the HAL tree's `.claude`).

## Provenance

These are the scripts that ran the experiment, moved from one flat folder into the layout above. The only edits
since the run: every machine path now comes from `.env`, the agent tool templates use `@ARM@`/`@LLK@` placeholders
(`make_tools.sh` fills them), `hal_docs_resume.sh` takes the session id as an argument, and the chip-queue daemon
requires `CHIP_QUEUE_ROOT`/`CHIP_QUEUE_MAIN` instead of falling back to a home-directory default. The logic is
unchanged; `analysis/compare_cycles.py` run on the original data reproduces `results/cmp_cycles.json` exactly.
Full transcripts (3.5 MB to 11 MB each) and raw perf run directories are not included; they stay in the arm
directories.
