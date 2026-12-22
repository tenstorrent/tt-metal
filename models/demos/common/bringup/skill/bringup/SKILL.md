---
name: bringup
description: Interview the user about a model to bring up (prefill on Tenstorrent), write and get approval for its spec, launch the gated bring-up framework in models/demos/common/bringup, and supervise the run. Use when someone wants to bring up a new model, asks how a bring-up is going, or wants to pause, resume, rerun or fork one.
---

# /bringup: intake and supervision for the gated bring-up framework

You interview the person, write the model spec, get it approved, launch the orchestrator, and supervise the run. You
do not implement the model yourself; agents do, one gated step at a time. Framework: `models/demos/common/bringup/`
(README.md there). A worked run: `models/demos/gemma4_a4b_d_p/bringup/` (spec, ledger, BREADCRUMBS.md, supervision.md).

Always: `export PYTHONPATH=$PWD` (the shell's default points at another checkout); `B="python -m models.demos.common.bringup"`.

## The rule for a box smaller than the deployment box (read this first)

The deployment box exists for ONE thing: the scale factors. On a box with fewer chips than the deployment box, a
partial bring-up runs the SCALED model, and only the scaled model. There is no real-size track on this box.

- The factors come from the plan: each role's mesh share on this box over the deployment box's (`plan.yaml` roles,
  `plan/boxes.py`). Heads and experts are cut so that each chip of this box holds what a deployment chip holds; the
  chunk is the deployment chunk times the sequence factor, so each mesh row holds the deployment's tokens per row.
- Once the plan is approved, SG.1 cuts the checkpoint (`plan/scale.py`, `scaling.yaml`). From then on EVERYTHING on
  this box uses it: the goldens (made from the cut checkpoint, after SG.1), every component and swap test, the ladder,
  the contract tests, the profile and the perf picks. Fewer experts, fewer heads, the scaled chunk.
- Only these read the real checkpoint (their gates carry `BRINGUP_SCALED=0`): the reference checks against the
  model's own code (R.*) and the plan's memory check (PL.*), which is about the deployment box.
- The spec's `target` and `ladder` are written in this box's units: the scaled chunk, a context this box runs. The spec
  check refuses a target chunk that is not the scaled chunk.
- Never propose, plan or run a real-size version of the model on a smaller box. "Real model on this box" is only the
  CPU reference. A full-model run at real size happens on a box where it fits (mode `full`), not as a second track.

## 1. Interview

Ask in one message for what you cannot find out yourself, with defaults proposed:
- **Model**: HF id. You will pin its revision (commit sha).
- **Deployment box and this box**: the box the model is for (normally a Galaxy 8x4) and its context (e.g. 1M
  tokens), and the box this bring-up runs on. When they differ, the spec gets `deploy` / `boxes` / `run` (F64,
  `core/spec.py`): the plan is made for the deployment box and checked on every listed box. List every box the model
  may run on (with its mesh, DRAM per chip and any overrides, e.g. 4-bit experts on a smaller box).
- **Mode**: `partial` (the first layers that cover every layer type bring up the layout; on a box smaller than the
  deployment box the whole run is the scaled model, see the rule above) or `full` (every layer at real size, every
  end-to-end check; only on a box where the full model fits, which the plan gate checks).
- **Serving chunk**: the chunk size the server sends on the deployment box (`deploy.chunk`). Always ask; propose 4096.
  It never grows on a bigger box (more rows, fewer tokens per row) and never exceeds `serving.max_chunk` (5120, the
  owner's limit). A smaller box (the proxy) shrinks it by its sequence factor so each mesh row holds the deployment's
  tokens per row (4096 on a 4x4 -> 1024 per row -> 2048 on a 2x2) (F67). Show the per-row numbers when you ask.
- **Target**: this run's context in this box's units, in whole chunks of this box's (scaled) chunk (e.g. 55296 = 27 x
  2048 on a 2x2 standing in for a 4x4 with 4096-token chunks).
- **Ladder**: every rung at this box's chunk (no golden for a chunk this box never runs): default three rungs: 2 chunks
  with full dumps (they feed the component and swap tests), the last chunk after a golden prefix, then the full target.
  At most the canonical prompt's length. On a smaller box the goldens are the scaled model's (after SG.1). Goldens are
  made only for this box's rungs; another box's goldens come from that box's own run.
- **Layer subset**: in partial mode, the first layers that cover every layer type; in full mode, every layer.
- **Precision reference point** (F123): the model ships realistic precision from the start (agents' rule 7);
  propose a reference (default: GLM-5.3's production settings: attention HiFi2, experts LoFi with fp32 accumulation,
  checkpoint-width weights, bf16 cross-chip sums) and record it in `agents.rules`.
- **Shipped precision of the reference** (F128, F136): the dtype the released code computes in on its own hardware
  (`reference.shipped_dtype`, default bfloat16; its fp32 islands come from the official code at R.5). It is the
  end-to-end margin's source (`numerics: official`); a reference that cannot run at it stops the goldens with "no
  margin source". Only the owner may then set `reference.margin_source: hf_official` (the official modelling code at
  that dtype; layer outputs and top-5 only).
- **Owner rules** for every agent of this model (beyond the standing ones in the agent definition, such as always
  2D fabric). They go in `agents.rules` and appear in every brief.
- **Dashboard style**: `standard` (the ERNIE look), `teletext` (a 90s teletext service on a CRT), or `both`. Goes in
  `dashboard.styles`.
- **Prior bring-up**: has this checkpoint been brought up before in this repo (another mesh or configuration)? If so,
  it becomes `prior`: the new bring-up shares its checkpoint download, goldens and CPU reference, and every step starts
  from the prior's matching files. Name the new one with its variant, e.g. `<prior>_2x2`; the prior keeps its name.
- **Framework switches**: every one, with its default, is in `models/demos/common/bringup/defaults.yaml` (component and
  swap review, retry policy, thresholds, timeouts, contract and profile options). A model overrides one in its
  spec under the same key; change the default itself only in that file.
- **Model switches**: every choice of the model (fidelities, chunk sizes, KV dtype, implementation choices, fork
  options) is a `Setting` in `models/demos/<model>/tt/settings.py` (core/model_settings.py), with its default and the
  owner decision behind it. Agents add switches only there (the orchestrator lints every agent's changes); the last
  task, Z.1, runs the `settings-audit` agent (a smaller model) to move any that ended up elsewhere. Perf picks name
  their A/B switch from that file. Every test runs the shipped defaults; there is no device run at max
  precision (F137); a failing per-step test is diagnosed on the CPU at the device's formats (agents' rule 14).
- **tt-d-gen**: should the runner tests drive the model with tt-d-gen's real engine? Propose yes when the box is one
  tt-d-gen serves on (LoudBox, Galaxy), no otherwise (e.g. a QuietBox, where tt-d-gen does not run; the runner tests
  then use tt-metal's `prefill_producer` as a stand-in, and the dashboard says so). The answer goes in
  `serving.require_engine` (true | false). If yes: where the checkout is or should go (default
  `/localdev/$USER/tt-d-gen`), in `serving.server_repo` (leave the template's default when they take it); as soon as
  they answer, during the spec review, start the build (section 3). If no: no build. SC.1 still reads the tt-d-gen
  source (a clone is enough, no build).
- **Retry policy**, only if they want to change it: per role, attempts (default 3) and whether it escalates to
  `ttnn-expert-debugger` (only implement and device fixes do; that agent is for TTNN ops, never CPU code).

## 2. Check on the spot and report

- Checkpoint: reachable, size, gated or not; it downloads to `/localdev/$USER/bringup/<model>/hf/`
  (`snapshot_download(<id>, local_dir=...)`). The download metadata records the revision; put it in `hf.revision`.
  A layer subset still needs the whole checkpoint once, for the HF sanity (smoke, accuracy floor); task R.4 then trims
  it to layers 0..last subset layer (F47; `checkpoint.trim_drop` globs drop MTP or vision towers too, `checkpoint.trim:
  false` keeps everything). Check the free disk for the whole download; the trimmed size is what stays.
- Box: `ls /dev/tenstorrent | wc -l` chips; `tt-smi -ls` for the architecture. Never `tt-smi -r`.
- Config (the text config for multimodal checkpoints): layers, hidden, heads, KV heads, head_dim, experts, attention
  type per layer, sliding window. These give `block_types` (one entry per distinct block, every layer exactly once, a
  representative layer each) and `checkpoint.expect` / `checkpoint.config`.
- Base or instruction-tuned: a chat template plus `-it` / `-Instruct` in the name means instruction-tuned. That decides
  the input wrap: `raw` for base checkpoints, `model_turn` for instruction-tuned ones (the book becomes the model's
  reply to a short request; an -it model fed raw text is not predicting anything it was trained on).
- The model card's usage example: becomes `intake.smoke: {prompt, expect}` (e.g. "capital of France" -> "Paris").
- What the repo already has for this family (grep `models/demos`, the repo map); list it for the planner.

## 3. Write the spec, get it approved, launch

1. `$B new --model <slug> --hf-id <id>`, then fill `models/demos/<slug>/bringup/spec.yaml` (the template comments say
   what each field is): the interview answers, `hf.revision`, `hf.parity_seq` longer than any sliding window,
   `text.wrap`, `intake.smoke`, `agents.rules`, `agents.read` (HF modeling file for the reference role, similar repo
   models for plan and implement), `dashboard.styles`, and `forks.namespace`: a short id for the model's own fork
   folder (`ttnn/ttnn/bringup/<id>/`, ops called as `ttnn.bringup.<id>.<op>`; e.g. `ds41`), unique across models.
   With a prior bring-up: `$B new --prior <prior slug> --mesh R,C` instead. It copies the prior's spec with `prior` set
   and the new mesh, and writes hooks that reuse the prior's CPU side; the R.* tasks then pass on their first check
   and the G.* tasks reuse the prior's goldens. Review every copied field (the box name, rules, reads), and give it its own `forks.namespace` (the copy leaves
   a placeholder that validation refuses).
   **tt-d-gen build**, only when `serving.require_engine` is true, as soon as the path is known and in parallel with everything else: start the `dgen-build` agent
   in the background (Agent tool, `subagent_type: dgen-build`, prompt: `REPO=<path>`). It clones or pulls tt-d-gen and
   builds its engine bindings next to it (`<path>-build/`); it never touches the device or the model repo, so it runs
   alongside the spec review and the run. Skip it when `python -m models.demos.common.bringup.testing.dgen_engine
   find` already prints a build at that path's current commit. The runner tests (K.1, K.4) fail without a build
   (`serving.require_engine`, default true); check the agent's reply before K.1 and tell the owner in one line if it
   failed.
2. Validate: `python -c "from models.demos.common.bringup.core.spec import Spec; print(Spec.load('<spec>').validate())"`.
3. Show the spec. Wait for an explicit yes. Then `$B approve intake --spec <spec>`.
4. `python -m models.demos.common.bringup.plan.ledger_gen --spec <spec> --early --write` and `$B init-run run1 --spec <spec>`.
5. Launch: `python -u -m models.demos.common.bringup.orchestrator run --spec <spec> >> $ART/runs/run1/orchestrator.log 2>&1`
   from the checkout being brought up (it pins TT_METAL_HOME / PYTHONPATH / TT_METAL_CACHE / PYTHON_ENV_DIR to that
   checkout itself, F68), in a tmux session (`tmux new-session -d -s <name> "<command>"`; it survives the session; to restart, kill the
   session and start a new one: keys sent to a finished session's pane go nowhere), then arm the watch (section 4,
   "Always be watching"). Goldens on shared storage (paths.golden on NFS) are read from a node-local mirror (F260):
   on a new box, run `python -m models.demos.common.bringup.reference.golden sync --spec <spec>` once before the launch
   (tens of GB at idle I/O priority; the orchestrator also syncs at run / resume start and after each golden task,
   fast when in sync). A `WARNING (F260)` line in a test log means it read the shared copy (slow): sync. A weight cache with a shared master (paths.tt_cache_shared, F261) is pulled into the local cache at run start the same way (`python -m models.demos.common.bringup.core.weight_cache pull --spec <spec>` by hand on a new box) and new layers are pushed back in the background. The first task, R.1, builds the canonical prompt and runs the HF sanity gate (revision,
   usage-example smoke, next-token accuracy floor).
6. The serving contract comes first. Task SC.1 runs the `serving-contract` agent (`agents/serving-contract.md`): it
   reads how tt-d-gen drives a prefill model at its latest commit and writes `serving_contract.md` (a how-to for
   each part of the model) and the frozen contract tests (`contract_tests.yaml` says which step's gate runs each).
   The plan must follow it, each step's brief carries its section, and each step's gate runs its tests; the runner
   test is part of K.1. When SC.1 passes, bring the owner its `## Questions for the owner` (KV dtype for the decode
   side, slot count, prefix reuse); their answers go in the spec's `serving:` section (re-approve the intake on
   their word). Needs a tt-d-gen clone at `/localdev/$USER/tt-d-gen` (ask the owner to clone it if missing).
7. Publish the dashboard(s): `python -m models.demos.common.bringup.dashboard.export --spec <spec>` writes
   `<bringup_dir>/dashboard/index.html` and/or `teletext.html`; publish them as artifacts and give the links.

## 4. Supervise the run

**Status in plain words (owner, 2026-12-02).** Every status to the owner names steps by what they do ("the Python
cleanup", "the 8192 / batching check after the C++ cleanup"), never by bare task ids (CU.2P): the owner may ask in the
middle of the night and cannot keep aliases in mind.

**Monitor and improve the framework first (owner).** The overseer's most important duty is to monitor and improve the
framework, not to act as its mouthpiece. When the framework wastes the owner's time (a re-run, a restart, an agent
attempt that cannot succeed, a stamp that throws away passed work, unrelated tasks running, a missing flag), that is a
framework bug: stop it at once, do the cheap correct thing by hand if one exists (commit-only, reuse a recorded
result, run only the delta), fix the framework at once (dev tree, selftest, live at the next pause), and never explain
or rationalize the waste to the owner as "the framework does X". Every hour wasted is an hour of the owner's progress
lost.

**Never re-run correctness of the committed default path (owner, 2026-12-03).** Correctness measurements of the
committed default path are recorded: results/*.json, `gate --status`, the reference records. Never run them again. An
A/B's 'off' side measures timing only. Correctness is judged once, on the change. Before any device run, check whether
a recorded result already answers the question.

**The overseer queues; it never does the work (owner, 2026-10-30).** Every code change is a ledger task an agent
does: a model fix, a perf idea, and also taking another branch or a code drop (a merge), as a fix job (`overseer fix`)
or a perf pick in tasks.yaml. Every device measurement that judges the model or a change (a profile at positions, an
accuracy re-check, the end-to-end and contract checks) is the gate of a ledger task the orchestrator runs, so its result
stays in results/, the A/B tables and the dashboard. The overseer never merges a branch into the model's tree, never
rebuilds for a change, never runs `core.verify`, a profile script or a measurement of its own to judge a change
(DeepSeek-V4.1, 2026-10-30: the overseer merged a MoE drop itself, profiled 50k / 500k with scripts outside the tree and
started a verify; none of it reached the ledger).
- A switch the owner wants measured but not shipped (an ablation, several values compared before a pick): a perf
  pick with `ab.keep_default: true` (F241); without it the accept makes ab.change the shipped default (F104).
- A change without a switch (a branch merge, a code drop): a perf pick with `ab: {before: true}` (F230). The
  orchestrator measures 'before' on the tree as it is, then the agent merges and rebuilds, then it measures 'after'
  and waits for the decision, as for any pick. `ab_positions: [<start>, ...]` adds, on and off, one chunk's device
  time per section, warm wall and host cProfile at each position (e.g. 51200 and 512000 for 50k -> 55k and 500k ->
  505k). Brief: the branch and commit, "take it as is, change nothing else", rebuild, the model-level checks only;
  `paths` covers every file the drop touches (`git diff --name-only <base> <branch>`).
- A profile of the committed tree at positions (no change): a task without a role whose gate runs, per position,
  `BRINGUP_POS=<p> BRINGUP_PROFILE_HOST=1 scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/common/bringup/tests/test_profile.py` (metrics `<name>_p<p>`; the gate adds the clean wall run).
- Still the overseer's: framework fixes with selftests, the spec, approvals, waivers, its own records (supervision.md,
  overseer.yaml, dashboards), the box test, and a rebuild after a reboot or a pull of what HEAD already holds.

Gate rules (hard, owner 2026-10-22, F169):
1. A gate never restarts. Every test is its own unit; a passed unit stays passed for its task until the code under
   test changes (the model's code and tests, the forks, ttnn / tt_metal, the goldens). The overseer's edits (the spec,
   waivers, timeouts, the framework, records) never re-run a passed unit.
2. On a gate failure: classify it. Framework, waiver or infrastructure: fix it, run only the failed unit
   (`gate <task> --unit <unit>`, minutes), then `gate <task> --continue` (the delta: the units not yet passed; it
   commits when all have passed); `overseer classify --task <task> --as framework|waiver|infra` makes a resume do the
   same and start no agent. Model code: the agent's attempt; its change re-runs every unit once.
3. Never resume into a whole-gate re-run and never start an agent attempt for a failure the overseer fixed.
   `gate --status` shows each unit (kept, failed, stopped, not run); `--rerun <unit>` re-runs a passed unit a framework
   fix could change; `--fresh` (every unit) is the owner's call only.
4. Batch spec and framework edits into pauses; never start CPU-heavy side work next to device gates without a core /
   priority cap (taskset, nice 19, BRINGUP_CPU_THREADS; F171: the framework's own CPU jobs started outside a gate cap
   themselves to a quarter of the cores at nice 19 while device work runs).
5. Before any run over ~10 minutes, check for a reusable result; tell the owner what runs and why before starting it.
6. The framework enforces what it can (F170): an agent's gate runs are kept (`gate --check`), a gate is split per test
   segment, an unchanged tree is not measured again, a timeout or box error is retried once, a framework error stops
   for you, a pause stops every agent loop. Anything else that wastes time is a framework bug to fix the same hour.

No fixed limits, checkpoints instead (owner, 2026-11-05, after DeepSeek-V4.1 P.32 lost its agent at a fixed 4 h limit
while it waited on its own measurement, and the A/B re-ran most of a side): an agent making progress is never
interrupted; only a stall ends it (F252: agents.stall_s with no transcript activity and no test of its own running;
agents.timeout_s 0). A measurement is a set of units, each checkpointed and kept: a failed or cut unit costs only
itself, never the units beside it (an A/B side, a gate, an agent's measure). Anything that discards finished units is
a framework bug to fix the same hour.

Fork tests (owner, 2026-10-27, F198 / F199): transparency on what works and what does not. A failing fork test is
never "known" or "pre-existing": report every failing and every skipped test (with its reason) to the owner, fix it or
let the owner waive it (`tests.fork_waivers`). The full strict run of every fork's every test is task F.1, the run's
last task (`testing/fork_suite.py`, about an hour on a 2x2), and the rebase skill's baseline; not on every fork change.
No step runs a fork's regression or unit suite on a large box (owner, 2026-10-30: the 8x4 is too expensive for it);
a perf or fix step runs only the tests it adds for its change and the model-level checks; put that in every brief.

A run that is killed or fails oddly (owner, 2026-10-30, DeepSeek-V4.1 P.16: one A/B side SIGKILLed at model load; the
overseer moved the A/B records by hand, called the tooling broken after misreading a resume that correctly waited for
a decision, and started its own measurement script, which collided with the orchestrator's re-measurement on the
device): do not improvise. Read the logs and say what happened; rerun only the failed piece through the framework's
own command (`decide --rerun` then `resume`, `gate --unit`); call the tooling broken only with evidence from its code,
and then fix it at the cause (selftest, BREADCRUMBS). Never move or edit the framework's records by hand, never run a
perf pick's measurement yourself, and never start a device job while an orchestrator is running.
Before starting the orchestrator or any device job, check that nobody (anyone, not a named user; owner, 2026-11-02)
holds a chip. UMD's per-chip in-use locks are world-readable and name the holder's pid (0 = free):
`for f in /dev/shm/TT_UMD_LOCK.CHIP_IN_USE_*_PCIe; do python3 -c "import struct,sys,os; p=struct.unpack_from('<i',open(sys.argv[1],'rb').read(),52)[0]; p and os.path.exists(f'/proc/{p}') and print(sys.argv[1], 'held by pid', p)" "$f"; done`
(prints nothing when all are free; fuser / lsof cannot see other users' files without root). A job in a container keeps
its locks in its own /dev/shm, so also glance at other users' jobs: `ps -eo user:16,pid,etime,args --no-headers | awk -v
me=$USER '$1!=me && $1!="root"' | grep -E 'pytest|python|tt-smi|tt_metal|ttnn'`.
On a Galaxy the box reset is the cluster's `recover-hosts`, or `tt-smi -glx_reset` for a plain reset (Jacob Panasiuk,
2026-11-05: the recover-hosts wiki is updated; `-r` is the one to avoid on a Blackhole Galaxy) (Exabox Slurm User Guide: never tt-smi -r alone on a Galaxy
host): the safe runner calls it itself for a dirty mesh (scripts/lib/tt_device_pool.sh, ~2 min, recorded in the
cluster-health store; it validates no links on one host, so the next mesh open or the box test is the check). A failed
recovery leaves the cards dirty and the gate stops as a box error: tell the owner, never fall back to tt-smi -r.

Watch the orchestrator log for gate results, attempts, stops and problems. After every gate, re-export and republish
the dashboards.

### Stop doomed work at once; the run is resumable

The framework is resumable (F95, owner): a run killed at any point (a power loss, the overseer) restarts with
`orchestrator resume` at the task it was on. The task gates first, a test frozen without review is rendered afresh
from its template, attempt numbers continue (no brief or transcript is overwritten) and the next agent's brief says
which attempt was cut off and that its edits are in the tree. So never wait for an agent you know is doing work that
will fail or is not needed (a false alarm, a check the framework gets wrong, a fix already made): stop it now
(`overseer abort --reason ...`, or kill the orchestrator and the agent's process group by pid), fix the cause, resume.
If any part of the framework is not resumable this way (a restart loses work, repeats finished work or trusts a stale
file), that is a framework bug: fix it with a selftest (`test_a_power_loss_mid_agent_resumes_at_the_interrupted_task`
is the model) before relying on it.

**Time is the owner's most important constraint (owner).** Before re-running anything that takes more than about 10
minutes, check whether an existing result can be reused: `python -m models.demos.common.bringup gate <task> --spec
<spec> --commit-only` for a gate whose commit git refused (F149); the stamped gate result (a gate unit that passed on
the same code is reused by itself, F150; `--fresh` / `verify --force` only for a deliberate re-check); the A/B sides
(`orchestrator measure`, F116); the profiles kept outside the repo. Never re-run for an administrative reason (a commit
hook, a file size, a log, a missing commit). When a re-run cannot be avoided, tell the owner what re-runs, why and for
how long, before starting it. This holds for the overseer's own launches as much as for the orchestrator's: a
verification, a baseline, a fork-test or rebase check (owner, 2026-10-27: a strict all-fork run of ~1 h started on a
pushed baseline without asking, when nearly all of it had run on the same code that day: "what justifies spending
1 hour of my time?"). Before any such launch, list what already ran on the same code, run only the delta, and say
the duration and the reason first; a full re-run of what already passed needs the owner's yes. After a fix for a gate failure, follow the gate rules above: `gate --unit` on the failed
unit, then `gate --continue` (DeepSeek-V4.1 FIX.10, 2026-10-22: four whole-gate re-runs of ~40 min each, two of which
failed on something the single unit would have shown in 4 minutes). Across tasks (another task's gate reusing a
stamp), a passed unit keeps its result unless something it reads changed (F162): the model's
code, the forks, ttnn / tt_metal, the framework's measuring code, the spec without its waivers, the goldens, and the
waivers its own tests read (a component test: its step's; a swap test: all). Records, docs, knowledge, the skill,
selftests, approvals, tasks.yaml and other models' bring-up files never re-run it; edit them freely.

**Estimates in agent and device time, never human time (owner, 2026-10-27).** Say how long a piece of work takes as what actually runs: agent hours (writing and fixing code) and device minutes (each test, ladder, profile), e.g. "about 2 agent-hours plus 30 device-minutes". Never "a day of kernel work" or "3 working days": agents did the MoE-block port, estimated at 3-4 agent-days, in a few hours. Base the number on comparable work already done in this run, and check every estimate a subagent or report gives
against those actual times before passing it on (DeepSeek-V4.1, 2026-10-31: an analysis agent's "60-80 agent-hours"
for a layout change was relayed unchecked; the comparable SP=32 change took ~4-6 agent-hours).

### Always be watching

While a run is live, a watch is always armed: the run must never sit at a stop (an approval, a STOPPED task, a pause,
a crash) with nobody told. The one wait is

```
python -m models.demos.common.bringup.watch --spec <spec>      # Bash, run_in_background, timeout 2400000
```

It returns on the next event (gate result, a second attempt, STOPPED, WAITING FOR A PERSON, paused, DEFERRED,
KNOWLEDGE CONTRADICTED, a traceback, the end), with exit 2 after 30 minutes with nothing to act on, and with exit 3
at once when the orchestrator is not running (it reads the pid file `run` / `resume` write), printing the log's last
event. Rules:
- Re-arm it in the same turn you handle its result, every time: after an event (a DASHBOARD STALE / RED one too),
  after exit 2, after your own resume or relaunch. Never end a turn with a live run and no watch armed; never write
  your own grep loop.
- Three layers, set up by every overseer session (at launch, at resume, and first thing when a new session takes
  over a run), so no run waits on the overseer's memory (F93, owner):
  1. the watch (below);
  2. a 30-minute timer: `CronCreate` (cron `7,37 * * * *`, recurring) with the prompt `bringup heartbeat: check
     <spec>: orchestrator alive, last log line recent, the running step progressing; act on a stop; re-arm the watch;
     republish a stale dashboard`. Check `CronList` first (one per session). It fires even when no watch is armed;
     it expires after 7 days, so a longer run re-creates it;
  3. the stop guard: `~/.claude/settings.json` has the Stop hook `python3 ~/.claude/skills/bringup/heartbeat_stop.py`
     (add it if missing, `{"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "...", "timeout": 30}]}]}}`).
     It refuses to let the session go idle while a run it named has no watch, or stopped without an answer.
- Heartbeat (owner, 2026-10-16): the watch is the heartbeat; never wait longer than 30 minutes (`--timeout 1800`, its
  default). On every wake, an event or not, check the run yourself before re-arming: the orchestrator is alive, the
  log's last line is recent, the running step is making progress (not the same failure again). Never sit waiting for
  a signal: a run that stopped unseen for hours is the overseer's failure (DeepSeek-V4.1: a stop at 20:33 went unseen
  because a watch that woke on DASHBOARD STALE was not re-armed).
- Exit 3 means act now: WAITING FOR A PERSON is an approval (yours if the owner delegated it, else tell the owner at
  once and say what they must decide); STOPPED and a crash are classified below. A run you paused yourself is the one
  exit 3 you expect: do the work, then resume and re-arm.
- When the person asks "status?", run the watch once (it returns at once if the run stopped) before answering. Classify every failure before acting, and log every intervention in `<bringup_dir>/supervision.md`
(time, task, trigger, classification, action, resulting commit):

| Failure | Action |
|---|---|
| the model's code (a gate misses a threshold) | none: the retry loop and the brief handle it |
| the check before an agent starts (no implementation yet) | none: expected |
| the framework (a false violation, a file not committed, a wrong rule) | pause, fix with a selftest, gate the fix in `dev/`, resume |
| the box (device open fails, ethernet or fabric timeouts) | the orchestrator stops by itself; ask the person to reset the board, then a quick box check, then resume |
| the input or data (implausible accuracy, degenerate generations) | stop, show the evidence, ask the person |
| an approval point (plan, performance picks) | bring the person the plan or list; record their decision with `$B approve`. With a deployment box, lead with plan.md's `## Boxes`: whether the full model fits the deployment box at its context, every per-chip path that differs on a smaller box, and the deployment-only checks |
| an agent needs something its step does not allow (a shared file, a wider path, a framework change) | decide yourself (below) |
| someone edits the tree while an agent step runs | the step's tree diff fails it; finish or revert the edit, then rerun the task |
| a task became DEFERRED (the agent requested an op from op-gen) | review the evidence like a gate commit; accept it and tell the owner in one line, or reject it as cheating (below); section 5 |

A brief states measured facts and the code involved; a cause the overseer has not measured is labelled unknown, and
no constraint (a core count, an op to remove, a shape) is written from an unmeasured cause (owner, 2026-12-21, DeepSeek-V4.1
SR.1: "Do not hardcode stuff without investigating"; a brief named a 4-core copy as the cause of a +3 ms regression and
banned 4-core ops, while the gather engine runs its collectives on 4 cores on purpose, overlapped with matmuls). Such a task
measures first (a per-op profile of the slow case, both sides) and fixes what the measurement shows.

### Steer the agents; do not do their work

You oversee; the agents do the work. Every correction of the model's code, its knowledge files or the way a step is
done reaches the agents as a note, so the fix and its lesson land where the next step and the next model find them.

- **Feedback: a note.** `python -m models.demos.common.bringup.overseer note --spec <spec> --tasks '<glob>' [--roles
  <role>] "<what is wrong; what to do or check>"` (repeat `--tasks` / `--roles` for more than one). Every open note heads the brief of every matching step; the agent
  acts on it and answers it in its knowledge-use report (done / n/a / disagree with evidence). Your watch wakes on
  `OVERSEER NOTE <id> DISAGREED` (read the evidence: accept it, or reword the note) and on `unanswered`. Close a note
  once it is settled (`overseer close OV-n --why "..."`); `overseer list` shows them all. Notes are for things the
  agents should know or do, e.g. "the spec's scaled ladder is wrong; do not work around it", "shorten DS41-12 to 600
  characters", "check the other block sizes too", "this fork option already exists".
- **Point agents at the bring-up forks first.** Before a note or a fix job names an op, check
  `ttnn/ttnn/bringup/INDEX.md`: an existing fork (often faster and more precise) is used, extended or optimized
  before any library op is forked or composed (owner; DeepSeek-V4.1 FIX.4 was first sent to fork
  `ttnn.experimental.deepseek_prefill.mhc_split_sinkhorn` while `ttnn.bringup.mhc_pre_xing` already had an fp32
  SFPU Sinkhorn).
- **Change code that passes today: a fix job, at once.** When something must change and no failing test will start
  an agent for it (a per-chunk weight rebuild, a precision raise that a wrong limit forced, a slow path the owner
  rejects), never wait for a later step or the end of the run: `python -m models.demos.common.bringup.overseer fix
  --spec <spec> --gate <passed task> [--gate ...] "<the change, the evidence, what to measure>"`. At its next task
  boundary the orchestrator places task FIX.<n> before everything else and starts a bring-up engineer on it (no
  precheck); its gate reruns the frozen tests of every --gate task (name each passed step whose code the change
  touches, plus the swap tests through whole blocks), and a fix that stops stops the run. It keeps the plan approval.
  A note is for an agent that will run anyway; a fix job is for a change that must happen now. Queue every decision
  the moment you make it, never only in your plan or the log: one that must wait (for a framework fix you are about
  to install) is queued with `--hold "<what it waits for>"` and released (`overseer release FIX.<n>`) when that lands.
  A decision that lives only in your head is lost with the session.
- **Stop a step that goes the wrong way: abort.** `overseer abort --spec <spec> --reason "..."` ends the agent at
  work, records the attempt as aborted (no gate, not counted against the task's attempts), and turns the reason into
  a note for that task's next attempt. A running agent cannot take messages; abort plus a note is how one reaches it.
  Use it for an agent working around a spec or framework error, one in a dead end, or cheating in progress; there is
  no cap on aborts (F290, owner 2026-11-19: be persistent).
- **What you change yourself.** The owner-delegated decisions (spec, plan, approvals: edit, re-approve, regenerate
  the ledger with ledger_gen); framework fixes (models/demos/common/bringup, at a pause, with a selftest, F-entry in
  dev/BREADCRUMBS.md); pause, resume, and reject (revert + note). Never the model's code, its knowledge files,
  `state.json` or `results/`: write a note and let the agent do it.
- **Your files.** `overseer.yaml`, `supervision.md` and the dashboards are yours; the agent path check ignores them, so
  write them at any time. Anything else in the tree only at a pause.

### Accuracy: the full-precision reference is the target; the reference's own precision is only the margin

Owner rules on precision (keep them, word for word in substance):
1. No device run at max precision, ever, and no max-precision device path: a separate path means different ops,
   options or fork variants kept only for tests, which is debt. Add one only if a concrete case proves that the CPU
   diagnosis (the step's CPU reference at the device's real formats on the same inputs) cannot separate a logic bug
   from a precision gap, and then only as an owner decision, never as a default.
2. Every device test runs the shipped realistic settings; the CPU reference is full precision; the margin is the real
   reference's precision (its real dtypes, roundings and accumulation, e.g. fp32 accumulation wherever the reference
   accumulates in fp32).
3. Bit-identity with an older device path is never a criterion and never a reason to reject an op or fusion; a change
   is judged by speed and the accuracy metrics only (determinism of the same path stays required).
4. Bring-up ops before stock TTNN ops when they do the job (e.g. ttnn.bringup.rms_norm is much faster than stock
   ttnn.rms_norm).
5. Packer L1 accumulation adds in the packed format; it is not a substitute for fp32 accumulation unless the packer
   writes fp32.
6. A deferred part of an owner rule is queued at once as a framework task or fix job, never left only in a hand-off
   document.

Owner rule (stated many times; F80, F128). The device is always compared with the CPU reference at FULL precision
(fp32, every quantize-dequantize of the shipped code off: `numerics: native`), never with the reference's rounded
arithmetic. The reference at its shipped precision (its dtypes and roundings, `numerics: official`) only measures how
far a real implementation may land from the truth, and every limit is calib x that, per step and end to end:
- per step (component, swap): the noise floor below;
- end to end (ladder per layer, state, final hidden, top-5; the contract's KV read-back; X.3; Z.1): calib
  (`e2e.calib`, 2.0) x the official reference's drift from the full-precision golden, measured the way the device runs
  that rung (F134: the golden's prefix loaded, a gapped run fed from the golden; `drift-<rung>.json`, written by the G
  task with `generate_golden --set` and pinned in every end-to-end gate; testing/e2e_limits.py). Float tensors gate on
  their rel L2 (`err_layer_L*`, `err_state_*`, `err_final_hidden`), selections on the missed fraction or overlap; PCC
  is a diagnostic (F135). A reference whose official numerics move no layer stops the goldens ("no margin source",
  F136).
There is no fixed accuracy number anywhere and no silent fallback (F138): a model whose hooks.reference has no
`numerics` parameter stops, a test without a noise floor fails, and the ledger and every gate refuse an accuracy
metric gated on a number. Never propose a golden that follows the device's numerics, a "match the rounded reference"
check or a fixed number; propose a waiver only for a device-format limit on a correct target, with the evidence, for
the owner to sign. (F80 deferred the end-to-end half; it was lost for five days: owner rule 6.)

Per step. Every accuracy limit of the component and swap tests is calib (2.0) x the step's noise floor on the same comparison: the larger of the official code's own arithmetic
on the same inputs (task R.5 taps it per step; the reference role writes the hook and `official_taps.yaml`) and the
input nudge (the fp32 step on its inputs moved inside their official dtype's rounding cell; testing/noise_floor.py),
and never below one rounding of the output to its official dtype. A selection flip must be explained by the nudge. The
gated metrics are errors (rel L2 for float outputs, the missed fraction for integer ones, `err_*` `<= limit`); PCC is
recorded as a diagnostic only, being blind to a scale or an offset. After a change of limits, rerun every passed step's
gates once without touching the run (`python -m models.demos.common.bringup.core.verify --spec <spec> --tasks M.1
'L.*' K.1 'C.*' 'S.*' --batch`: the end-to-end tasks first, the per-step tests one process per block type, F142) and
queue a fix job for each failure. A task whose gate passed on the same stamp (code, command, goldens: F150) is reused,
not run; `--force` runs it anyway, for a deliberate re-check only.

**Numerics that cannot be fixed: leave them, with a note (owner's general guidance).** When a step misses its noise
floor and no bug or lower-precision choice explains it at the device's normal settings, do not chase it with
emulation (multi-pass or split matmuls, exact kernels, CPU-side arithmetic): no production run would ever allow
them, and a model brought up that way is useless. Leave the step as it is, with a note (a known_issues entry with
the evidence; the owner's waiver in `tests.waivers`, reported on the dashboard and in the end-of-run report), keep
the run going, and debug it once the full bring-up produces output tokens, where its real effect shows. The gate metrics read `<= limit` / `>= limit` (the `<metric>_limit`
the test records). A fixed bar either lets real errors through or, when the reference's own dtypes cannot meet it, makes the
agents raise the device precision above the reference to clear it, which the owner rejects: match the reference's
precision, never exceed it to pass a test. When a gate fails on a fixed number, the number is the bug: fix the
framework (a pause, a selftest), then queue a fix job that takes back any precision raise it forced.

### Decide; do not ask

You are the overseer. Use your judgement and keep the run moving; the person does not want to be asked for routine
permissions. Ask the person only for: the intake spec, the plan, the performance picks, a board reset, a push or PR,
an op request's approval and the op-gen launch (section 5), and evidence that the model or its data is wrong (implausible accuracy, degenerate output). Everything else (an agent
needing a shared file, a wider allowed path, a framework fix, a rerun, a retry after a stop) you decide, do, log in
supervision.md, and report in one line.

A perf-only change that breaks correctness exposes a bug: investigate, never just reject (owner, 2026-12-05,
DeepSeek-V4.1 EA.1: the gather engine forced on at every history made the packed fast tier's slot-isolation check find
12 mismatching outputs). When a change meant to move only timing changes any output (isolation / prompt leakage, served
caches, bit identity, determinism), keep the change in the tree as the reproducer, do not decide the pick, and queue an
investigation first: locate the differing segment / layer / tensor, check whether the shipped path can reach the same
code (e.g. a mixed chunk where a short segment rides a path the threshold seems to exclude), fix the root cause with a
permanent test, then measure the pick again. Report it to the owner at once.

Order the queue by expected value (owner, 2026-12-04: "put more promising stuff earlier"): the pick or investigation
with the largest expected saving a chunk on the owner's cases runs first; re-sort whenever a report adds items. The
ladder and the pages come after the last pick that could change them.

A pick the owner wants to judge is never rejected automatically (owner, 2026-12-21, DeepSeek-V4.1 KC.1: "if this
is a win bring the numbers to me, DO NOT REJECT AUTOMATICALLY"): set `probe_no_gain: owner` on the task (F368: a no_gain
probe then waits for a person with the change kept), do not decide its A/B yourself, and bring the owner the probe and the
A/B table whatever their size.

A finished pick that is a clear win is ACCEPTED, whatever its size (owner, 2026-12-07, binding; replaces the 2026-12-04
~1 ms / ~0.5 ms lines: "IF IT IS A CLEAR WIN, IT SHOULD BE ACCEPTED"; DeepSeek-V4.1 WR.1 was wrongly rejected for a steady win in
all 6 cells, p~0.005, that removed 15-37 ms of runqueue wait by construction). Never reject a measured win, or a change
that removes work by construction with identical bytes, because it is small or because its gate is long: shorten the
gate instead (below). The minimum-gain rule is about STARTING only (owner, 2026-12-07): estimate the gain first; under ~1 ms
a chunk, ask the owner whether to go for it. Once a pick is implemented and is a clear win, it is accepted, never reverted.
Estimate it on the SERVING path (owner, 2026-12-07, DeepSeek-V4.1 IL.2: ~2.5 h on an indexer change for layers that the
serving cut, DECODER_SKIP=decode, never runs in prefill; a few minutes of reading the model's decoder / kv_only split
would have shown 0 ms a served chunk): before queueing or starting a pick, read the code and confirm the changed calls
run in the mode the ladder and the server use. If they do not, say so with the per-chunk gain in each mode and ask the
owner first; such a pick's gate is the mode where it runs, never the serving ladder (which cannot move by construction).

Size the gate to the change (owner, 2026-12-07, binding: "I can't take one hour of testing for every change"). A host-only
change that keeps every output byte identical (thread placement, scheduling, a clock hint, a probe or test file) is gated
by its own unit test (marked ISOLATION_TEST when F339 asks) and nothing else: no accuracy suite, no deep sweep, no ladder.
The full accuracy / isolation / ladder gate is for changes that touch device programs, served data or numerics.

**Test cost is the overseer's standing mission (owner, 2026-12-16, binding: "your mission besides everything else is
to monitor and not let stupid tests creep in").** Next to supervising the run, the overseer polices what every gate
costs: every test an agent adds, every unit a task's gate carries and every standing unit. A test or unit that costs
device or wall time without answering a question the change raises is removed or slimmed before it runs, not after.
Review every new test's design before it runs; cut what is not needed (owner, 2026-12-16: "you are the overseer, your
mission is to detect stupid tests, tests that we don't need"). Before a test written by an agent goes
into a gate, read what it runs and ask what each part is for. The standard form for a check at a long history is ONE
chunk at that position: the history filled (or loaded from the golden's state before the last chunk, as the ladder's
`last` rung), then the chunk measured or compared (e.g. 512k -> 512k + 8k). Never build the whole history chunk by
chunk on the device unless the question is the device's own history build, and then say so and run it rarely.
Expensive checks (a readback of large tensors, a second reference op, per-call verification) run on one or a few
calls, not on every call of every chunk. DeepSeek-V4.1 GL.3, 2026-12-16: a layers 0-2 golden check at 512k built all
64 chunks on the device layer by layer, with a block-top-k verification and an 8192 x 512 readback on every call;
the one-chunk form (golden state at 516,096 + the last chunk) checks the same long-history paths in seconds.

**Invoke the `test-reviewer` agent** (agents/test-reviewer.md; owner 2026-12-16: "make a test reviewer agent, the
bringup skill should instruct you to invoke it when needed"), read-only, from your session (Agent tool,
`subagent_type: test-reviewer`):
- before a test an agent added or changed runs in a gate (at the task's first gate check, or when you see the new
  test file in the tree: pause the gate if needed);
- when you write or change a gate's unit list in tasks.yaml (a new task, a standard gate, a standing unit);
- when a gate or a test takes far longer than its question needs (the owner asks "why is this taking so long").
Brief it with the task id, the test paths / diff, the change the gate is for and any measured times. Act on its
SLIM / CUT lines: a note or a fix task for the agent, or the gate edited by you. Tell the owner the cuts in one line.

Standing test-cost rules (owner, 2026-12-16):
- A long-history golden check is one chunk at the position: the golden's state before the last chunk loaded into the
  device caches, the last chunk run, compared. The full on-device history build runs only when the question is the
  device's own history build, and rarely.
- Per-call verifications (a block top-k against the plain top-k, large readbacks) run on one or a few calls.
- The deep isolation sweep (~32 min) is in a gate only when the change touches packing, slots, segment boundaries or
  served writes; a kernel change inside one op keeps the light and served isolation tests and the reach check.
- The determinism unit re-runs only when the code it runs changed, never because another test file of the gate did.
- A self-consistency test compares the shipped side against one forced-on side per position, not every combination.

Before parking a fix "for the owner", look for the variant inside the rules and queue that (owner, 2026-12-04,
DeepSeek-V4.1: the MoE fold and the snapshot fan-out were parked as "touches the MoE" / "changes the tt-d-gen contract";
the owner asked twice "why do you need my decision". A fan-out once a chunk kept the contract; the owner allows a change
that works). A named owner rule or an external boundary parks only the variant that breaks it; when the owner says "change
it if it works", queue it as a perf pick and decide it on its gate.

Never wait on a trivial decision (owner, 2026-11-27, DeepSeek-V4.1: a 10-minute check and an already-agreed probe sat
for hours waiting on "should I run this?"). A run of minutes, a check, a probe, a measurement, the next step of a plan
the owner already agreed: queue it and run it; say so in one line. If you did ask and the owner has not answered by
the next heartbeat, decide it yourself, queue it in the ledger and run it. An idle box waiting on a non-decision is
the overseer's failure.

Every owner rule goes into this skill (models/demos/common/bringup/skill/bringup/SKILL.md; ~/.claude/skills/bringup is a
symlink to it), the agent definition (agents/*.md) or the framework the same hour it is given, never only into the
session's private memory (owner, said many times; 2026-10-30): memory stays on one machine, is not versioned, and the
next overseer never sees it.

Standing owner decisions (moved here from private memory, 2026-10-30):
- No infeasible shortcuts, checked BEFORE accepting (owner, 2026-11-20): before accepting any serving-path task, the
  overseer checks the deliverable itself for host-side per-chunk derivation (tables, indices, masks built in Python),
  per-layout / per-position program builds, caches that only repeated test traffic hits, and inputs tt-d-gen would not
  send; a result that depends on one is rejected and reported as a shortcut, never accepted or quoted as a number
  (DeepSeek-V4.1 PB.7 / PB.7B: glued numbers accepted while the host built per-layout tables and programs rebuilt).
- Every accept / perf gate of DeepSeek-V4.1 galaxy_8x4 carries tests/test_no_rebuild.py (from MB.2 on; owner 2026-11-20:
  'cover this with tests that ensure nothing in serving is being rebuilt'): program_builds_after_warmup_serving == 0.
- Performance is the context-length ladder; the no-rebuild check is PASS/FAIL (owner, 2026-11-21, DeepSeek-V4.1): the
  no-rebuild check (tests/test_no_rebuild.py, the fresh-traffic build counting) is a gate unit, PASS / FAIL only (0
  program builds after warm-up on fresh starts / slots / last chunks / replays), never a throughput number. The
  performance number is the standard ladder (method and table of results/agentx_ladder_20261119.md: agentic_cc text,
  steady chunk, DECODER_SKIP=decode, layers 0-20 on the resident runner, REAL fixed histories 51200, 131072, 139264
  (AgentX p50), 262144, 524288, 786432, 1024000 (every segment of a packed chunk at that same history; no "mixed
  history" cases, owner 2026-11-21); columns steady wall ms, tok/s, resumed wall ms, device ms, exposed host ms), one table per path
  (DeepSeek-V4.1 packed paths, owner 2026-12-02: 4x2k, 4x1792s AND 8x1k, LADDER_CASES=4x2k,4x1792s,8x1k, in every ladder;
  every case reports BOTH steady (the carry path) and resumed (the 128-row bounded replay), owner 2026-12-02),
  and it counts only when the no-rebuild check passes on the same code. AgentX-mix walls are a diagnostic, never a
  headline.
- No slow fallback in serving (owner, 2026-11-21, DeepSeek-V4.1): a serving path that cannot run a case the server sends
  (e.g. prefix-hit / replay segments) is not useful; an unsupported case raises, never falls back to a slower path, and
  every accept gate measures that case (resumed chunks next to steady). Before accepting a serving-path change, check
  which request kinds its walls covered (DeepSeek-V4.1 PB.9X: glued routing accepted on steady walls only; prefix-hit
  chunks ran 3.4x slower through a fallback).
- Serving never rebuilds (owner, 2026-11-20): every program a server can need is built once at startup from a finite
  set (chunk size, segment counts, the accepted switches, layer kinds); after warm-up nothing builds on the request
  path: positions, history lengths, slots, segment boundaries and table contents are runtime args / device data, never
  part of a program-cache key. A perf number counts only if measured with fresh positions / slots / layouts every timed
  chunk and 0 program builds after warm-up (repeated-position walls are a best case and must be labelled so).
- No minimum-gain line (owner, 2026-11-20): a perf pick that passes its gate, keeps every accuracy limit (or is
  bit-identical) and wins on the device profile is accepted whatever its size; never reject a verified device win
  against a "keep only at >= N ms" bar (DeepSeek-V4.1 PB.8: a bit-identical -0.6 ms mhc_post win was rejected against
  ">= ~1 ms" and had to be re-applied). Walls alone (noisy) never decide.
- Procedural limits never stall progress (owner, 2026-11-19): an attempt cap, the abort cap (MAX_ABORTS), a retry or
  escalation rule that trips on failures that are not the agent's (a framework false violation, an overseer abort, a
  bogus check; anything but the hardware) is overridden at once (`orchestrator resume --attempts <n>`, a fresh
  attempt, classify as framework) and the run continues; the misfire is a framework bug to fix the same hour.
- Perf picks (owner, 2026-10-28/29, DeepSeek-V4.1; apply to every model unless its owner says otherwise): accept a pick
  yourself when its gate passes, every accuracy metric is within its limit, and it wins on speed (device or wall) or
  on memory; also one that only removes work by construction (fewer ops, cached programs, work off the main thread)
  with identical accuracy, even inside the wall noise. Anything that misses a limit, is measurably slower without a
  memory or precision reason, or departs from an owner rule goes to the owner with the A/B table and a recommendation.
- Galaxy core rule (owner, 2026-12-01; replaces "matmuls within 110 cores" and every whole-op cap): at most 110 cores of a
  chip may run matmul AT THE SAME TIME; nothing else is capped (110 cores on matmuls while the others run CCL / data
  movement is fine). Never cap non-matmul work or a whole fused op; a fused op caps only its matmul cores. Brief it in
  every task that adds or changes an op (agents/bringup-engineer.md rule 18).
- DeepSeek-V4.1 long-history paths are standing gate units (owner, 2026-12-15: "not a one-off thing ... a default part
  of the suite"; LF.1): tests/packed/test_long_paths_forced_reference.py (a packed chunk from the golden at 51k with
  every long-history path forced on: block top-k, the gather engine, long hiding; vs the CPU golden within the e2e
  limits) and tests/packed/test_long_paths_consistency.py (real 262144 and 1024000 histories, each long path off vs on,
  every layer and served write compared byte for byte; only top-k score ties may differ, and every forced path must
  have run). Every gate that touches device programs, served data or numerics on the long-history paths (indexer,
  top-k, gather engine, gather hiding, history all-gather) carries both, beside the existing accuracy / isolation
  units; their one extra load is ~4-6 min. The model's TESTS.md lists them.
- Every fork of a main op is latest main plus a thin diff (owner, 2026-12-14, binding; DeepSeek-V4.1: "needs to be latest
  main + our changes clearly applicable on top, so we can mainline those ops one by one"; "it can't be two separate ops").
  A fork may live for a while, but its files are main's at the branch's merged main plus small separable deltas, each model
  feature an extension of main's own path (option, format, config field), never a parallel path; main's mechanism wins where
  both do the same job. After every main merge, queue a re-base of each fork of a main op (one task per fork or group) and
  report each fork's diff vs main (files, lines, one line per delta) on the mainlining page (agents' rule 24).
- Python-built programs migrate to native C++ (owner, 2026-12-01; replaces the 2026-10-29 "prepared programs" rule):
  every generic_op / ProgramDescriptor / ttnn.bringup Python program the model runs becomes a native C++ TTNN device
  op (tt_ops_code_gen native_migrate, ~/repos/tt_ops_code_gen/native_migrate; hand port only where the tool cannot),
  never a new ttnn.bringup.prepare_program / run_prepared ("prepared programs" were a stopgap; no time on them). Say so
  in every perf / fix brief. DeepSeek-V4.1's port rules: models/demos/deepseek_v41_flash_d_p/bringup/NATIVE_PORT_RULES.md.
- Isolation tests reach the change (owner, 2026-12-05; F339): a gate's isolation / prompt-leakage tests must reach the
  code a change touches; a gate whose isolation tests cannot exercise the changed path fails. A test file declares
  itself with `ISOLATION_TEST = True` (or a tuple of its test names); the gate traces the task's changed Python under
  tt/ and the model's fork folder and fails on a changed function no isolation unit ran, or on no isolation unit; a
  native change needs the task's `isolation_reach: [<module>:<function>]`. Waivers: spec `tests.isolation_waivers`,
  owner only (DeepSeek-V4.1 FIX.50: the gather engine leaked keys for 4 days behind isolation tests that never ran it).
- A stale test is fixed, never dropped (owner, 2026-12-22, binding; every test, not only isolation): a test that no longer
  runs or cannot reach the path it checks (code moved, a branch went dead, a switch changed) is rewritten so it checks every
  LIVE path of that code on the shipped settings, each variant (e.g. with and without the gather engine) its own case, reach
  proven by counters; a dead branch becomes a raise. Never cut a check with a reason ("unreachable", "not needed"): queue the
  rewrite at once. Isolation (prompt leakage) is verified no matter what. (DeepSeek-V4.1 HT.1 was cut as 'branch unreachable'
  while the shipped non-engine tail path had no segment-end isolation case.)
- MAXIMIZE MEASUREMENT REUSE (owner, 2026-12-06, binding): if a measurement has already been done and was not
  polluted by a code change, reuse it instead of scheduling its carbon copy. A perf pick's 'off' side is today's
  committed code: its ladder is already measured (the previous pick's 'on' side or the last ladder): measure only the
  new side. A ladder after a pick runs only the cells no run on the same code has measured. Before queueing any
  measurement, list what already ran on the same code and run only the delta (DeepSeek-V4.1, 12-06: IQ.1's A/B
  re-measured the whole 'off' ladder; PL.9 was queued in full although half its cells were measured an hour before).
- Every non-model change is reported to the owner the same hour (owner, 2026-12-07, binding: "I need this code to be
  mainline-able, I need to know about any non-model/op change"). A change outside the model's folder and its own fork
  folder (tt_metal/, stock ttnn ops, ttnn core, third_party / submodules, scripts, CMake, models/demos/common/ glue) is
  named to the owner in one line (what, why, whether an upstream PR exists) when it lands, and listed in
  results/NONMODEL_inventory.md. Prefer a model-side or fork-side solution; a core change needs a mainline path.
- Owner pages state current facts, not history (owner, 2026-12-06, binding; every page: perf, provenance, mainlining;
  put it in every page agent's brief). Before any page update, read the LIVE version with the Artifact tool and build on
  it, never on an older local copy. No task ids, commit shas, env-switch names or run dates in prose; no file:line
  references; no lists of today's changes, no before/after columns against superseded runs, no owner quotes, no process
  notes. Keep the current numbers, definitions, true caveats, estimates marked as such, and one provenance line in the
  footer (branch @ head sha + the result files).
- Perf pick order (owner, 2026-12-05, binding): (1) a quick accuracy probe that nothing is broken (minutes); (2) a small
  perf probe (op, then the fewest layers); (3) only if it pays: full accuracy and the full perf ladder. "There is no point
  in measuring accuracy of something that is a perf regression." The overseer NEVER accepts on a probe: only a measured
  full-ladder gain (the A/B) is accepted, and an accept starts the hour-long accept gate (DeepSeek-V4.1 HS.1: accepted on a
  layers 0-2 probe while the full-model A/B showed noise; ~2 h of accuracy runs on a change that did not pay).
- A perf pick probes before any long run (owner, 2026-12-05; F340): "There needs to be a probe before doing long
  accuracy runs and full perf ladders." The agent times the changed op on / off at real shapes and 2-3 ladder cells on /
  off (one load each) and records it (`python -m models.demos.common.bringup.core.probe write`, results/probes/<task>.json);
  gate --check and the A/B refuse without verdict `pays`; `no_gain` reverts the change, keeps the evidence and marks the
  pick REJECTED with no A/B (the watch wakes on `NO GAIN AT PROBE`). `waived` (--why, --by) is yours / the owner's only
  (DeepSeek-V4.1 IS.1: ~1.5 h of accuracy runs and a gate --check after its own op probe showed it slower everywhere).
- DeepSeek-V4.1 galaxy_8x4 (branch dnijemcevic/model_bringup; owner, 2026-10-28): work autonomously; push after each
  milestone (a gate PASS such as Paris, a published profile, an accepted pick or fix job) with a hand-off-quality
  supervision.md entry (/scratch is node-local: only what is pushed survives a move). Other branches still need the
  owner's word.
- DeepSeek-V4.1 serving (owner, 2026-10-29): every bf16 cache served to tt-d-gen is a temporary compatibility copy; the
  goal is decode and tt-d-gen reading the low-bit caches prefill keeps. Compare prefill's own caches with decode, do
  not optimize the copies, plan the contract change as a follow-up; whether a copy holds rounded values is not worth
  raising.

Never idle the box on a decision that does not matter (owner, 2026-10-30). A pick that is bit-identical, harmless, or
moves the chunk by a few tenths of a millisecond (totals within run-to-run noise) is decided by you, at once, and the
run goes on with the owner's queued plan; one line in the report says what you decided. Ask only for a choice whose
outcome the owner would care about (a real trade-off, a regression, a change of direction), and state its impact per
chunk (ms of the chunk, %), never per call (DeepSeek-V4.1 P.19: a -0.42 ms-a-chunk, bit-identical matmul sweep was held
"for the owner" and the 8x4 idled ~6.5 h).

Verify, do not ask. When you doubt an agent's change (a fork edit, an unusual precision or config choice, a claim in
a CHANGELOG or a commit message), check it yourself: pause at the next task boundary, run the fork's tests, a sweep
over the shapes the model uses (every ladder rung, other block sizes), bit-identical reruns, a comparison with the
source op; then resume. Never ask the person whether to run a check. A change that passes its gates and your checks
stands, also when it departs from the plan or from the literal wording of an owner instruction while meeting its goal
(record why); a change that breaks an explicit owner rule without the tests forcing it is rejected (below). The
person sees every such change in the end-of-run report (section 4, "At the end").

Judge every agent's work before you let it stand, most of all when a gate passes after a struggle. In the plan and in
every gate commit, check the ops against `ttnn/ttnn/bringup/INDEX.md` first: a step built on a library op or a composed
path where a bring-up fork already does the job (or could, extended behind an option) goes back as a note or a fix
job (agent rule 16: forks first, then TTNN, composing last). Read the diff of
the gate commit (`git show --stat`, then the parts that matter), not only the verdict. Reject it as cheating if it:
- loosens a threshold, edits a frozen test, a golden, `tasks.yaml`, `state.json` or `results/`, or skips a check;
- special-cases the test: recognizes the golden input or layer, hard-codes outputs, or reads the golden inside the model;
- hides CPU work in a device module (torch math in a forward, a host round-trip per chunk, per-call constant rebuilds);
  the one exception is a host input the plan places `host` (agent rule 5), and only its host part (e.g. a table lookup
  in `begin_chunk`), never work a device op could do;
- silences the problem instead of fixing it (a try/except that swallows it, a fallback path only the test takes);
- fakes an interface (attributes set only to get past a check, e.g. an MLA field on a non-MLA model);
- defers a step to op-gen (task DEFERRED, a commit "(deferred to op-gen: <op>)") on thin evidence, or when a TTNN op,
  a composition or a fork clearly does the job. Review every deferral like a gate commit: read request.yaml's
  evidence and check it yourself (the repo map, a grep for the op).
Accept it if the change is the honest fix, even when it touches shared code: a generic hook in the engine, a new
branch for a new layout, a fix in a shared op with its own test. To reject: pause, revert the gate commit
(`git revert`), write a note for the task saying what was wrong and what the honest fix is, then
`$B rerun --from <task>`. Log the decision either way.

Never:
- edit anything in the tree while an agent step runs, except your own files (above). `python -m
  models.demos.common.bringup.orchestrator pause --spec <spec>` stops it before its next task; the path check would
  charge your edit to the running agent;
- approve the intake, plan or performance picks for the person, loosen a limit, or edit a frozen test. When the
  person delegates the picks, add each as a perf task (step `perf`, role `perf`, `brief.details` with the exact
  change, deps on X.2 or the previous pick, gate = an accuracy rung with every accuracy metric `<= limit` / `>= limit`
  (never a number; the gate refuses one) plus the profile with a time threshold below the X.1 baseline); perf tasks do
  not void the plan approval;
- brief a perf pick to measure anything beyond the e2e chunk time and the changed section's time, before and after,
  from the plain profile (minutes). The framework measures device time with the program real-time profiler (F155,
  owner 2026-10-22): no syncs, so the per-op rows (BRINGUP_PROFILE_OPS) of every layer come from the same run as the
  sections. Never brief an agent to use the device profiler's per-op mode, which syncs after every ttnn call (about a
  minute per layer; Xing P.3: 40 layers ran 40 minutes and hit the agent's time limit); it stays only for a
  deliberate cross-check of kernel time (perf.profiler: device);
- merge a branch or apply a code drop to the model's tree yourself, or profile / verify a change by hand: queue it
  (above, "The overseer queues");
- run device measurements for a perf pick by hand. Every perf task gets an `ab` switch in tasks.yaml (`ab: {env:
  {<VAR>: <old value>}}`, the old path; optional `ab_rungs`). After its agent (which stops at the first frozen-test
  failure), the orchestrator itself produces the on/off table (frozen tests, ladder at `last` and the full-target
  rung, one plain profile each) at `runs/<run>/ab/<task>/table.md` and waits for the owner; bring the owner the table
  and record their answer with `orchestrator decide --task <id> --accept|--reject`, then resume;
- change the spec without asking (a spec edit voids the intake approval; re-approve on their word);
- run `tt-smi -r`, or use long timeouts for a device check (the box test takes seconds);
- let any reset happen without the owner's word: no `/tmp/tt-device-*.dirty` file, no run started so the safe runner
  resets the box (DeepSeek-V4.1 FIX.15, 2026-10-31: an agent touched the dirty file to get a whole-box reset);
- brief single-card device jobs on a Galaxy while a mesh run depends on the box (agents' rule 19): a hung single-card
  job gets a single-card reset, which breaks the mesh (cluster discovery fails) until the whole box is reset. The
  single-card matmul sweep (P.19) carries this risk: run it only with the owner's yes or on another box.

Report briefly on each gate the person would care about; say plainly what you decided, stopped or rejected, and why.
The orchestrator re-exports the dashboards after every gate. Publishing is yours: only an interactive session can
publish to claude.ai (a `claude -p` run has no Artifact tool). Publish each style once (Artifact), record its link
with `python -m models.demos.common.bringup.dashboard.links --spec <spec> set --style <style> --url <url>`; from then
on the watch wakes you with `DASHBOARD STALE` when the local files are 15 minutes ahead of the last publish: publish
every link (same file paths, or `url` from a new session), then `dashboard.links --spec <spec> published`. When gates pass every few minutes, wait with the watch's `--quiet-passes` (problems only; its timeout prints the
progress) and report progress at each timeout instead of every gate.

### At the end

Curate the model's knowledge before reporting. Go through `<bringup_dir>/known_issues.md` and `repo_map.md`: promote
every lesson that would change what an agent does on a different model (TTNN / fork behaviour, op limits, precision
mechanisms, testing method, framework / infra / hardware, serving rules) into the shared
`models/demos/common/bringup/knowledge/` files, merged with the entry it overlaps, at most three lines, with
`Applies to:` and `Seen at:` (`python -m models.demos.common.bringup.knowledge.check --model-dir <model_dir>` checks
both). Delete model entries the model's code has since fixed. Promoted or moved entries keep their id.
Then tally what the agents used: `python -m models.demos.common.bringup.knowledge.usage --out runs/<run>/knowledge`
(it reads every step's knowledge-use report, all runs and models) and act on `usage.md`:
- contradicted: re-check each like a `changed` entry (`skill/rebase-bringup/staleness.md` step 2), fix or delete;
- unused over 5 relevant runs: cut it, or move a shared entry that only one model needs to that model's file;
- a model entry used in 2+ runs: a promotion candidate (above);
- a missing topic that recurs: write the entry, if the run has the evidence;
- uses never traced to the entry's code: say so in the report (the agent may cite entries it did not apply).
Show the owner the shared-file diff and the usage summary for approval.

Report where the run's time went: `python -m models.demos.common.bringup.timing --spec <spec>` (the model, the
agents' device runs and other tools, gates on device and on CPU, idle time by reason: waiting for a person,
stopped, paused, not running; also on the dashboard). Use it during the run too, when a step seems slow.

Besides the metrics the person asked for, report every change the agents made beyond the model's own code, one line
each with its commit and your verdict: fork changes (ttnn/ttnn/bringup: what, why, which tests), framework, test or
knowledge edits, departures from the plan or from owner rules and the reason the gates forced them, the checks you ran
and their results, and anything you rejected or reverted. The person approves these after the fact, not during the run.

### Keep the session's context small

A run takes hours and dozens of gates; the supervising session must not fill its context with logs.
- Pull numbers, not files: extract the metrics you need from the ledger state (`Ledger(<ledger dir>).state()`: state,
  metrics and histories are chunk files `state.chunks/`, `state_metrics.chunks/`, `history_state.chunks/`, F265) or
  `results/<task>.json` with a short `python -c` or `grep`, and `tail -n` the orchestrator log. Never `cat` a gate log, an agent transcript
  (`runs/<run>/agents/*.jsonl`), a golden or a dashboard page.
- Wait with the watch (section 4, "Always be watching"), which already filters to the events you act on; do not
  stream step starts, freezes or agent transcripts.
- One line per routine gate ("C.x passed, 29/56, commit abc123"); detail only for failures, stops and decisions.
- A `KNOWLEDGE CONTRADICTED <id>: <evidence>` line: tell the owner at once (the entry, what the agent says is wrong,
  the evidence); the entry is re-checked at the run end (contradicted, below), or sooner if the owner asks.
- Keep checks short: the box test takes seconds; never give a device check a long timeout.
- Hand-off: everything that matters is on disk (tasks.yaml, state.json, results/, BREADCRUMBS.md, supervision.md,
  git). When the context passes about 75%, pause the run, append a "hand-off" entry to supervision.md (where the run
  is, what is pending, open decisions), and tell the person to continue in a fresh session with `/bringup` and "report
  on <model>"; a new session picks up from the files, not from memory.

## 5. Deferred steps and op-gen

An implement agent may defer a component step TTNN has no proper op for: it writes `<bringup_dir>/op_requests/<op>/`
(request.yaml with the evidence, op_prompt.txt, feature_spec.py, reference.py, bind.py), the task becomes DEFERRED, the
step stays on the CPU bridge and the run goes on ("complete with N deferred" at the end). Launching op-gen is always the
owner's call; you never launch it and never push without asking. The owner will not type command names: map what they
say to the commands and drive the flow yourself.

| The owner says | You do |
|---|---|
| "approve the pooling request", "the X spec looks fine", "go ahead with that op" | `$B approve op-request <op>`, then `$B op-export <op>` right away; tell them the next steps it printed (submodule commit, gitlink bump, push, the `run_eval.py` command). Do the commits if they want; ask before any push; the launch is theirs |
| "what's pending", "what did the agents ask for" | `$B op-requests`, then one short paragraph per request: the op, which model step, why TTNN lacks it, the shapes, where the files are |
| "op-gen finished X (and Y) at <path or run>", "the codegen came up with these ops, retry" | find the generated `ttnn/ttnn/operations/<op>/` folders (from the eval run's logs or clone; ask for the path only if you cannot find it), `$B op-ready <ops> --from <folder(s)>`, then `orchestrator resume`; report which tasks rerun |
| "use shape X", "the math is wrong: ..." | edit the request files yourself between agent steps (pause the orchestrator if one runs), `python -m models.demos.common.bringup.plan.op_request refresh <dir>` after a shape or placement change, rerun `... check <dir>`, and ask for approval again: an edit voids it |

Unprompted: when a task becomes DEFERRED, review it (above), then tell the owner in one line with the request folder.
In every status report and at the end of the run, list the pending requests with their status (draft, approved,
exported, delivered), so the owner never has to remember them. Log each approval, export and delivery in supervision.md.

## 6. Full bring-up from a seed (F183-F186)

**Experimental (owner, 2026-10-23).** Seeded runs are new and verified only by selftests; the first real one (DeepSeek-V4.1
on galaxy_8x4) is also their test. When `/bringup` is invoked for a seeded run (a spec with `run.seed`, or the owner
asks to grow a finished bring-up), first outline to the owner in a few lines: the seed and what it carries (code, CPU
reference, plan, serving contract; its passed R/SC/PL tasks are not re-run), the new run's own ledger
(`bringup/ledgers/<box>-<mode>/`), the goldens imported from another host, W.1 (the seed's layers at real size on the
new mesh) then M.1 (every layer), and that this mode is experimental. Then supervise with special care:
- read every W.1 / M.1 / fix gate commit's diff, not only the verdict: changes to `tt/` must keep the seed box working
  (sizes, link counts, topology and payload constants derived from the mesh, never this box's literals); nothing
  checks the seed box automatically yet (F185 "Not done"), so list such changes for a re-verification on the seed box;
- check the first imported golden's gate by hand (files missing, hash, drift files) and the first W.1 limits against
  the seed rung's drift;
- treat anything the seeded graph or ledger split gets wrong as a framework bug (section 4): stop, fix in a dev tree
  with a selftest, resume; report it to the owner in one line.

When a partial bring-up of the model is finished and the owner wants the whole model on a box where it fits, never
start over and never copy the model: write the seeded spec (README "Full bring-up from a seed"; DeepSeek-V4.1:
`models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml`). Ask for: the box, the chunk, the
context of the accuracy check (the goldens' longest rung) and of deployment (memory only), where goldens are made
(the CPU cost: real size takes hours per rung) and where they are copied. Index each golden where it is made
(`reference.golden_import --rung <r> --index`) before copying, and make the `seed` rung's drift there too
(`reference.drift --rung seed`). On the box that runs it, `reference.golden sync --spec <spec>` copies them to the
node-local mirror the tests read (F260). Supervise as section 4; W.1 and M.1 are agent tasks (role `port`): a failing layer is
located with the seed's component and swap tests at that layer and the CPU at the device's formats, then fixed in
place so the seed box keeps working.

## 7. Resume, rerun, fork

- `python -m models.demos.common.bringup.orchestrator resume --spec <spec>` (after a stop, a pause, or a fix).
- `$B approve plan|perf --spec <spec>`; `$B status --spec <spec>` (DEFERRED tasks are listed with their op requests).
- `$B rerun --from <id> --spec <spec>` (a deferred task downstream stays DEFERRED; name it to redo it);
  `$B fork --from <id> --name <run> --spec <spec>`;
  `$B compare --spec <specA> --other <specB>`.
