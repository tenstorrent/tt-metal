# Rules for every agent on this bring-up (lead's standing instructions)

Model: mistralai/NemoChonk-Nano-95B-A7B-Preview on QB2 (4 Blackhole chips, 1x4 mesh, TP=4). Checkout
/home/ttuser/bringup-nemochonk-claude/tt-metal, branch `bringup`, model folder
models/autoports/mistralai_nemochonk_nano_95b_a7b_preview (= $M below). Goal: served tokens/s per user and TTFT
close to the hardware floors, accurate against fp32; the model must ship with every default set.

## Git
- Local commits only, never push. Repo-local identity (bringup / bringup@localhost) is already set.
- `git commit --no-verify` (pre-commit is broken). End every message with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Commit before each device job. Parse every edited Python file (ast) before committing.
- Leave alone processes, containers and files you did not create. Never loosen or delete a check to pass.
- If an action is denied, do not retry it another way: record it (your README) and move on.

## Defaults (HEAD must always run a device-verified path)
- Served and eval jobs snapshot HEAD. A new path lands opt-in (env flag, default off) and becomes the default only
  after its device check passes, in a separate commit that names the job.
- A structural change that cannot be flagged (e.g. a table format every program uses) gets a whole-step
  `tests/test_decode_step.py` run before anything else is committed on top.
- Before committing, construct the Python program objects on the host (CB ids, semaphores, L1 budget asserts) —
  a kernel that compiles is not enough (3da0edaeda7 broke every MQA build for 1.5 h).
- Accuracy out of bounds or garbled output is a defect: the fix is on by default. Gain bound |gain-1| < 1e-3 per
  sublayer vs fp32 torch; whole-step KL vs the prefill-path reference.

## Device jobs
- Only through `LANE=<all|a|b|card> bash $M/tools/snapjob.sh NAME TIMEOUT_S STALL_S -- cmd...` (snapshot of HEAD,
  or of `SNAP_REV=<commit>`; one job per lane; log line in runs/nemochonk-claude/devjobs.log; joblogs/ has output).
  Never import ttnn outside it (importing ttnn opens the boards).
- Use `card` lanes when two chips suffice; combine small runs into one job. The queue is shared by ~6 agents.
- In job commands use `set -o pipefail` and keep the PASS/FAIL lines (a `| tail` once hid a missing accuracy check).
- To stop a job: kill its job process group (`kill -KILL -- -<pgid of the setsid child>`), never the devjob.sh pid
  (that skips the board reset and the next job hangs).
- Your queued jobs are detached: you are not notified when they end. Keep a background wait running
  (`until grep -q "^NAME " runs/nemochonk-claude/devjobs.log; do sleep 30; done`, run_in_background) and act on it.

## L1 contract (doc/DESIGN.md)
Decode residents live in the top 320 KB of every core (tt/gdp/chunked.py reserve_decode_l1 / l1_cb_budget);
prefill static CBs stay below. Program landings are program CBs; one-core landings behind NCF_LOCAL_LANDINGS.

## Recording
- Before building a speed idea: its floor or a probe, expected gain. After: measured gain. Keep or drop by served
  speed and accuracy.
- Hours in your stage's HOURS.md: estimated and actual agent-hours per attempt.
- Measured facts and results in your stage README. Report to the lead with SendMessage (short, numbers first).
- Before committing any kernel change: `python3 tools/check_kernels.py tt/<dir>` (host-only; headers for
  DeviceZone*/DPRINT, balanced brackets, kernels named by the host exist). A sampler build break (e8ee3307138)
  reached every served commit for an hour.
- Never edit a job script while a job that runs it is queued: bash reads scripts lazily. Give each queued job its
  own frozen copy (or put the commands inline in the snapjob call).
- Report commit hashes only after reading them back (`git log --oneline -1`), never from memory or before the
  commit returns.
