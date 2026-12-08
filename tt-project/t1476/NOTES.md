# Task 1476: FastH3 push checks off blx04's CPUs (spill to a Beanfield host CPU)

Spill host: yyz2-d26u02 (coordinator updates 19:33, 19:45, 20:05 PST 12-07). Nothing of ours is on yyz2-d35u08.
Stage folder on the spill host: /mnt/raid/smarton/fasth3-checks.

## Step 1: how the gate and the spill work (cites relative to harness/, read 12-07 by one Explore subagent)

Start gate and load guard
- Start gate `start_hot`: 1-min loadavg + recent workers + this run's workers against factor x physical cores.
  No load pass lifts it (runtime/ttp/testslots.py:344-367; shown as the start gate in the urgent-wait report,
  runtime/ttp/checkcap.py:2945-3020).
- `checks.load_guard` is a second gate, on sustained runnable CPU demand and memory (testslots.py:303-320,
  checkcap.py:832-888). Only this one is lifted by load passes (testslots.py:436, 1465-1525).
- Load passes are lock files in the checks slot dir, granted by the queue by run class (LOAD_OWED, LOAD_URGENT,
  LOAD_PASS, LOAD_FLOOR; testslots.py:370-407, 453; checkcap.py:164). No manual grant exists.
- `checks.load_guard`, `load_cores`, `load_sustain_s` are account/host-wide (ACCOUNT_KEYS, project.py:3552,
  1071-1075, 3682, 3623-3640). `ttp config FastH3 checks.load_guard` answers unknown key.
- So an urgent or owed run clears load_guard but not start_hot: on blx04 (load 33-94 all day on 32 cores) it parks.

Spill
- Flow: pick, gate hosts, ssh probe, claim, run through remotecheck (checkspill.py:2036, 1962, 1174, 2286).
  Host gates: allowed, banned, excluded, paused, locks, device_busy, pre_check, quarantine, down, backoff
  (checkspill.py:1962).
- Host lists: `checks.spill_hosts` is the account pool (user-only; a run may only clear it; it reads ["blx06"]
  for FastH3 today). `checks.no_spill_hosts` bans hosts (a run may only add). Per project:
  `delivery.checks_spill_hosts`, `checks_spill_exclude`, `checks_spill_after_s`, `checks_spill_first`,
  `checks_remote_only` (project.py:916, 3559-3561, 3575, 3596).
- `delivery.checks_host`: the one fixed place a project's checks run, not part of the spill pool
  (project.py:913, push.py:435-443).
- Per check: a spilled check's host is pinned (push.py:445); `host: "local"` stays here unless the check sets
  `spill: true` (push.py:321-325); a check that needs a CLI, history, a host path or a device stays here
  (checkspill.py:949-1105). FastH3's push checks name blx04 paths, so the harness never spilled them.
- `checks.spill_wrap_cmd`: wrapper run on the spill host (a check's own value wins; push.py:311-318).
  `checks.spill_pre_cmd`: read-only hook run here with the host as last argument; 0 = go, PRE_SKIP_RC = not now,
  another exit or a timeout skips that host (checkspill.py:657-672).
- `--spill-probe ALIAS`: exit 0 once a quarantined host passed a known-good run (starts one if none runs).
  `--spill-back ALIAS`: ends the quarantine and its strikes (cli.py:17707-17712).
- Unreachable, busy or hook-refused host: skipped, never a failure. The run waits in the local queue within
  `checks_spill_after_s`, then falls back local (on a `remote_only` project only when every host is out of
  reach) (cli.py:6636-6887, checkspill.py:818). A host fault (exit 75) reruns the check elsewhere or here
  (remotecheck.py:1-60).

What a spill host needs
- ssh, a bare mirror under ${TTP_HOME:-$HOME/.tt-project}/check-mirrors, a fresh `ttp-check.*` temp dir with a
  copy of the commit per run (remotecheck.py:721-752, 605-616), the pinned Python env (built only if
  `checks.spill_install` is true; a host with no env is marked down: runnerenv.py:396-420, checkspill.py:773).
  `--no-prestage` and `--env-ok`: argparse at cli.py:17686, 17704 (not read further).

Push
- `ttp push` runs `spill_slot`, then `run_slot`; a spill that fails BUSY goes to `_run_or_here`/`_respill`:
  next host, then here (push.py:4464-4465, 4870-4871, 1174-1295). Push-batch checks use
  `checkspill.spill_run` (batch.py:2761-2778); landing checks use `spill_slot` too (land.py:176).
  So the spill covers push checks; a push picks its checks host the same way a `ttp checks` run does.
- Push-queue pass key: sha256([tree, cmd, env_id]), the tree of the head, env_id includes the tip
  (pushpass.py:259-262, 182-208, 381-400). env_id is computed before spilling, so a spilled batch pass counts
  (batch.py:2583-2588, 2694, 2638).
- `ttp checks` pass key: tree, commands hash, purpose, envs; stored in check_passes.json with `spilled_to` and
  `hosts` in checks.json (cli.py:4255-4283, 4399-4430, 5982-5983). OPEN (the subagent's inference, to prove in
  step 4): envs are computed after `_spill_to` and so keyed by host (cli.py:5293, 5388; pushpass.py:189-190);
  `ttp push --own` matches on envs (push.py:5484) and the carry compares env parts (pushpass.py:345-367), so a
  push may not take a spilled `ttp checks` pass and would run its own (spilled) checks.

Per-project keys: delivery.checks_host, delivery.checks_spill_*, checks_remote_only, checks.spill_wrap_cmd,
spill_pre_cmd, spill_install, spill_beside_device, spill_quarantine_after, spill_runs_per_host,
wrap_needs_device, push_load_wait_s (project.py:913-916, 1071-1075).
Account-wide: checks.spill_hosts, no_spill_hosts, spill_load_near, spill_hold_s, load_guard, load_cores,
load_sustain_s (project.py:3552-3561, 3596).

## Step 2 (run 5410, 20:13 PST): no control starts task 1463's parked run under load
The load passes never lift the start gate; blx04's load alone (65 at 20:07 PST, 84 at 20:16 PST) is over its
32 cores, so fewer workers cannot fit; checks.load_guard is account-wide. Run 5384 stays parked, untouched.
No other project's run is preempted or stopped.

## Step 3: what run 5410 built (harness commit b50c6c6f, 6 tests pass)
- bin/fasth3-checks-stage <alias> [--checks]: copies blx04's checks runtime (the CPython python_env is built on,
  python_env's site-packages, the ttnn package and its build's libraries, harness/checks, the wrapper) to
  /mnt/raid/smarton/fasth3-checks. Nothing installed, no token or key copied, each batch under the box's
  shared lock, at most 280 s, nice 19 on both ends. Ends with STAGE_OK.
- bin/fasth3-checks-wrap (checks.spill_wrap_cmd): runs a spilled check on the spill host at nice 19 on at most
  8 CPUs off the weka cores; refuses or leaves while a chip is open on the box.
- bin/fasth3-checks-spill-pre (checks.spill_pre_cmd): keeps runs off a host that Quad's box-status row or
  tt-buddy's file does not read as free, or whose stage is older than the local scripts.
- checks/h3-host-tests.sh, ltx-ref-tests.sh, ltx-unit-tests.sh take their python from FASTH3_CHECKS_PY
  (default unchanged).
- yyz2-d35u08: one read-only look of mine at 19:31:45 PST (nproc, loadavg, meminfo, lsblk, df, ls, ps, fuser
  on the device node: no chip opened, nothing written). Nothing placed there.
- Stage job: `ttp detach stage1476` of run 5410, started 20:13:21 PST (log
  tt-project/state/runs/5410/stage1476.log; /mnt/raid had 21T free of 21T).

## Next steps (in order)
1. Stage ends with STAGE_OK -> `ttp machines change add yyz2-d26u02 ...` (folder, undo rm -rf), du -sh, note to Quad.
2. Set per-project keys: delivery.checks_spill_hosts ["yyz2-d26u02"], checks.spill_wrap_cmd, checks.spill_pre_cmd,
   delivery.checks_spill_first (old values: all unset) -> `ttp checks --spill-probe yyz2-d26u02`.
3. One real run: `ttp checks --target origin/ltx-rt` on t1463-land's newest head, compared with the last blx04
   pass of the same checks (ids, pass count); then see whether `ttp push` takes that pass.
4. Note `CHECKS spill: <host>, <what moved>, <undo>`.
