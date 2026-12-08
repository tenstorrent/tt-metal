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

## Run 5432 (12-07, 20:20-20:50 PST): stage failed on the route, gate answer, what waits

### The start gate, from source (order of 20:34 PST; paths under harness/runtime/ttp)
- Formula: a checks run is held while 1-min load + workers of runs started in the last 60 s (LOAD_LAG_S, no key)
  + the run's own workers (default 8, checks.test_run_max) >= checks.load_guard (default 1.0) x physical cores
  (testslots.py:344-367, 323-341; checkcap.py:814-819; hostcpu.py:62-72). On blx04: 32 cores, so an 8-worker run
  starts under a load of 24.
- Keys: checks.load_guard and checks.load_cores are account-wide (project.py:3552; env TTP_CHECKS_LOAD_GUARD,
  TTP_CHECKS_LOAD_CORES; 0 turns the gate off). They are the gate itself and change it for every project: the
  user's call. checks.test_run_max is per project and can only lower (testslots.py:165-200); no `ttp checks`
  flag sets workers.
- No early start: the wait is unbounded (testslots.py:880-884, bounded=False); checks.push_load_wait_s bounds only
  load_guard (testslots.py:892-902). Urgent, owed and push runs wait too (testslots.py:349-351).
- Load pass: a lock file in ~/.tt-project/check-slots that the run takes itself at its gate (owed, urgent, shared,
  floor: testslots.py:370-403, 467, 887). No command or key gives one. It lifts only load_guard (sustained CPU
  demand or short memory), never start_hot (testslots.py:437-443).
- Retry: a parked run re-checks every 5 s; its ticket is in queue checks-parked under ~/.tt-project/check-slots
  (testslots.py:122, 926; checkcap.py:210, 2500). No signal or file makes it start; --preempt does not pass
  start_hot (checkcap.py:2228-2231); --light is only for lint-like commands (checklane.py:633-636).
- Fewer workers: a 1-worker run needs load < 31. Load at 20:38 PST 32.7, at 20:39 PST 42.3: no.
- Result: no lawful control starts task 1463's parked run (run 5425, pid 2775876, queued since about 20:14 PST)
  under load. Nothing was changed for it. It starts by itself when the load is under 24.
- blx06 (account pool checks.spill_hosts) is lent out by the user until 12-31: no spill there.

### Stage
- Job stage1476 (run 5410) failed, rc 1: try 1 rc 10 at 20:16:19 PST (rsync: write error: Broken pipe), tries
  2-12 rc 255 until 20:20:16 PST (ssh: connect to host 127.0.0.1 port 2254: Connection refused). All yyz2 forwards
  on blx04 lost their listeners at about 20:16:39 PST; still down at 20:39 PST. Whether our copy had a part is
  not known (the exabox tunnel port went too). Asked Quad (note b1b09664044de409).
- On yyz2-d26u02: /mnt/raid/smarton/fasth3-checks with empty folders and a partial py/ copy. Change #8147
  (undo: ssh yyz2-d26u02 rm -rf /mnt/raid/smarton/fasth3-checks; ends 12-21).
- Harness commits: 2ba9b04a (copy under --bwlimit), fc379747 (bin/fasth3-checks-seed: the box installs the same
  package versions itself with uv, as task 1452 did there; the site-packages copy then runs with --checksum and
  hides __pycache__, so only differing files cross; 8 tests pass in bin/tests/test_fasth3_checks_spill.py).
  Planned traffic: about 0.3 GB (py 97M, tree about 145M, the difference of site-packages) instead of 3.6 GB.
- Driver tt-project/t1476/stage-when-up.sh (root commit eba6a1a97c1e): waits on
  `ss -ltn | grep -Eq '127\.0\.0\.1:225[2-4] '` and one ssh, then runs fasth3-checks-stage at 2 MB/s, up to 6 tries.
  Running detached as stage1476b (pid 972610): tt-project/state/runs/5432/stage1476b.log and .rc.

### Next (one step per run)
1. `tail -c 2000 tt-project/state/runs/5432/stage1476b.log`: STAGE_OK and the du line -> post du -sh in a note.
   "seed try" lines say whether the box's own fetch worked. STAGE_GUARD (rc 75): a serving worker is on the box.
2. Step 4: set for the probe only what it needs, then `ttp checks --spill-probe yyz2-d26u02`; then one real
   `ttp checks --target origin/ltx-rt` on t1463-land's newest head there; compare with the last blx04 pass
   (test ids, pass count, time). Check that `ttp push` accepts the pass for that head.
3. Step 5: `ttp config FastH3 delivery.checks_spill_hosts '["yyz2-d26u02"]'`, checks.spill_wrap_cmd,
   checks.spill_pre_cmd (old values: all unset); record each undo; note `CHECKS spill: <host>, <what moved>, <undo>`.
   Open: whether the host must also be in the account pool checks.spill_hosts (user-only): if so, hand back.

## Run 5472 (21:45 PST 12-07, after blx04's reboot at 21:36 PST)
- stage1476b died with the reboot; it was not started again (coordinator's update: no detached job that only waits).
- The wait is now model-free, in stages (hand-off of run 5476; the daemon refused run 5472's on_pass_cmd because
  it wrote no hand-off and no `then` stage followed):
  1. retry_when: the probe below (forward 127.0.0.1:2254 listens and one ssh `true` works); on_pass_cmd:
     `tt-project/t1476/stage-when-up.sh yyz2-d26u02 once <marker>`: one stage try, cut at 540 s (the daemon gives
     an on_pass_cmd 600 s, waiting.on_pass_timeout_s), the try's exit code in the marker, its output in the log
     beside it, one `ttp note`. Exit 0 when staged or cut, else the try's code (the task wakes with the tail).
  2. then: the same probe and the same command (a second 540 s for a cut copy; a no-op once the marker reads 0).
  3. then: `test -s <marker>`: passes at once, the task wakes at standard tier for steps 4 and 5.
  marker: tt-project/state/runs/5476/stage1476-once.rc (0 = STAGE_OK, 124 = still cut after two tries);
  log: tt-project/state/runs/5476/stage1476-once.log
  probe: ss -ltn | grep -Eq '127\.0\.0\.1:2254 ' && timeout 25 tt-project/harness/bin/ssh -o BatchMode=yes
         -o ConnectTimeout=10 yyz2-d26u02 true </dev/null 2>/dev/null
- At 21:45 PST no yyz2 forward listens on blx04 (ss: none of 2252-2254): the Mac bridge has not come back after
  the reboot.
- Gate at 21:45 PST (`ttp checks --slot-status`, read only): task 1463's run 5469 (pid 420510) is parked: "the
  host's load of 40.0 plus this run's 8 workers is not under its 32 cores (checks.load_guard); no check starts here
  until it drops". Load 1/5/15 min 40.0/34.5/18.0; the host-wide queue has 5 runs of a cap of 4 (four sulphur runs,
  one ttproject push). So the reboot did not free the gate. Nothing granted or changed.

### Next (on the wake after the on_pass_cmd)
1. `tail -c 2000 tt-project/state/runs/5476/stage1476-once.log` and the marker: STAGE_OK -> post its du line.
   Marker 124: both tries were cut at 540 s; start the rest as
   `ttp detach stage1476c --idle-ok "copies to the spill host" -- tt-project/t1476/stage-when-up.sh yyz2-d26u02`.
   rc 75: STAGE_GUARD (a serving worker or a hold on the box): wait on the same probe.
2. Then steps 4 and 5 as listed above (spill probe, one real checks run of t1463-land's newest head, config keys).

## Run 5491 (12-07, 22:39-22:50 PST): what sets the checks worker count (order of 22:36 PST), read only

Paths under harness/runtime/ttp unless said. Nothing changed: no config, no checks run, no host-wide key.
- The count is the per-project key `checks.test_run_max`. FastH3 never set it (`ttp config FastH3 --why
  checks.test_run_max`: "set by default (never set)"), so the host default 8 applies (RUN_MAX, testslots.py:105;
  sizes(), testslots.py:185-201: a project's value can only lower the host's; per-project key list
  project.py:1074). The start gate reads the same count (_workers, testslots.py:870-873; start_hot,
  testslots.py:344-367): held while 1-min load + workers started in the last 60 s + this count >= 32.
- Our own check commands carry no worker flag: each is one pytest process without `-n`
  (harness/checks/ltx-unit-tests.sh:55, ltx-ref-tests.sh:21, h3-host-tests.sh:37; 0 xdist lines in the checks
  logs). The count reaches a check only as env PYTEST_XDIST_AUTO_NUM_WORKERS / TTP_TEST_SLOTS
  (testslots.py:714), which our scripts do not read. No CPU pin or quota follows the count. So 8 is only what
  the gate books; the tests run the same at any count.
- Setting: `ttp config FastH3 checks.test_run_max 1` (starts under load 31) or `... 2` (under load 30); today 8
  needs under 24. `ttp config --chat-settable checks.test_run_max 1` and `2`: "accepted" (a dry check, sets
  nothing). Undo: `ttp config FastH3 checks.test_run_max ''` (removes the key; default 8 again).
  checks.test_run_min follows it down (at most run_max, testslots.py:222-224).
- Time: unchanged at 1 or 2, about 1.5-2 min. Last complete run 5346 (16:00 PST 12-07, f5d08a9dfcb6, 5 slots
  granted): 0.6 + 24.3 + 46.0 + 21.6 s for the four checks + 13.4 s rerun of added tests = 106 s; same tests
  and pass counts (182 passed 2 skipped, 126 passed, 758 passed 3 skipped). Runs 5312 and 5284: 103 and 110 s.
- A parked run does not pick it up: the project config is read once when the run starts (cli.py:7219 passes it
  to acquire; Waiter.cfg, testslots.py:840); only env and account settings are re-read each 5 s. Its owner
  starts it again. Parked at 22:42 PST: run 5489 (task 1457) and run 5486 (task 1484).
- Load: 51.1 at 22:42 PST, 28.5 at 22:43 PST (5-min 33-37). At 28.5 a count of 1 or 2 starts, 8 does not.
- Honest count: h3-host-tests.sh pins OMP_NUM_THREADS=1; ltx-unit-tests.sh and ltx-ref-tests.sh do not, so
  torch may use several threads in large ops there for about 70 s of the run. 2 is the closer number; an
  OMP_NUM_THREADS=1 line in those two scripts would make 1 exact (not done: the order says change nothing).
- Not ours: env TTP_TEST_RUN_MAX is the account key's per-process form (testslots.py:178-181); `ttp checks` has
  no worker flag (cli.py:17655-17720).
- Route at 22:44 PST: no forward on 127.0.0.1:2252-2254; no stage try has run. The wait goes on, with its
  marker now tt-project/state/runs/5491/stage1476-once.rc (log beside it); "Next" above is unchanged otherwise.

## Run 5603 (05:23 PST 12-08)

Done:
- Route to yyz2-d26u02 is back. Stage finished: `STAGE_OK yyz2-d26u02:/mnt/raid/smarton/fasth3-checks 05:29:19 PST`,
  du 3.2G, df /mnt/raid 4% (log: state/runs/5603/stage1476d.log). The import check passed there
  (Python 3.10.19, torch 2.11.0+cpu, pytest 9.0.3, ttnn from the stage's tree, cores 4,5,36-41).
- Harness commit f3d92d4e19da is the coordinator's `checks.test_run_max 2`, not this task's edit.
- The project's own `delivery.checks_spill_hosts` comes before the account pool (checkspill.py:572): the account
  pool needs no entry. d26u02 is not in `checks.no_spill_hosts`.
- Coordinator update of 05:33 PST: (1) smallest key set that lets `ttp push` run the push checks off blx04 plus one
  dry run of the check commands on origin/ltx-rt (9ef37adb150f); (2) hand off `waiting` with the exact keys for the
  coordinator to apply. I edit no project.json. The load gate stays as it is.

What the source says (two Explore reads, cites are runtime/ttp files):
- The three pytest push checks name `/home/smarton/...` scripts: `host_path` keeps them here, and `spill: true`
  does not override it (checkspill.py:965-984, 1047-1081). The form
  `"${FASTH3_CHECKS:-/home/smarton/fasth3/tt-metal/tt-project/harness/checks}"/ltx-unit-tests.sh` is not a host
  path and spills; check 1 (push-branch-code-only.sh) then runs here beside them (`stays_here`, :1084-1107).
- The spill wrapper goes in front of `bash -e -o pipefail -c '<run>'`, cwd = the per-run checkout; a missing wrapper
  is a host fault (exit 96), a refusal (75 + $TTP_WRAP_REFUSED) sends the run elsewhere (remotecheck.py:498-564).
  Local runs never use it (push.py:321-331, 640-651).
- `delivery.checks_host` and a per-check `host` get no wrapper, no pre hook and no fall-back to blx04 (an
  unreachable host is an environment fault: the run waits and retries). An all-remote run skips the local start
  gate (cli.py:6685-6745). The spill route: tried first (`checks_spill_first` defaults true), and a run parked by
  the gate tries the pool again every 60 s (push.py:1213-1230, cli.py:6847-6886).
- Transport: a git bundle into a bare mirror `${TTP_HOME:-$HOME/.tt-project}/check-mirrors/<16hex>.git` on the
  host; the first run sends the WHOLE history in steps of 500 first-parent commits, no rate cap, 540 s per attempt
  (remotecheck.py:906-974). `delivery.checks_seed` = {host: clone path there} fetches from a clone on the host
  first (:844-866). `TTP_REMOTE_TREE_COPY=1` sends `git archive | tar` instead (:977-1000).
- Per-run checkout: full tree at `${TMPDIR:-/tmp}/ttp-check.*`, scratch `/tmp/ttp-rc-<id>`, deleted after the run
  (:611-616, 774-781). Only the host's login TTP_HOME/TMPDIR or a symlinked `~/.tt-project` moves them; no key does.
- Python env: always needed, built on the host at `$TTP_HOME/checks-env/<key>` by venv + pip from the bundled
  lock (pytest, pytest-xdist); `checks.spill_install` false and no ready env takes the host off our pool for 1800 s
  (runnerenv.py:54-82, 319-418; remotecheck.py:1155-1160).
- `ttp checks --spill-probe` on a host that is not quarantined only prints "not quarantined", exit 0. No flag
  forces a host or overrides config for one run.
- A pass of a spilled `ttp checks` run is keyed by host; `ttp push --own` does not reuse it and runs its own
  checks (which spill the same way) (pushpass.py:189-190, 342; push.py:4342, 5520).
- ttproject and sulphur already spill to yyz2-d26u02 with `spill_install: true` and wrappers under
  `$HOME/.tt-project` there.

Open (next step): read on d26u02 where `~/.tt-project` and /tmp live and whether a tt-metal clone exists to seed
from; then the dry run of the three check scripts on origin/ltx-rt under the wrapper; then the key list.

### Run 5603, reads of 05:4x PST (after 4 compactions)
- Route decided: the spill route (`delivery.checks_spill_hosts` + `checks.spill_wrap_cmd` + `checks.spill_pre_cmd`), not
  `delivery.checks_host`/per-check `host` (those have no wrapper, no pre hook, no fall-back to blx04).
- On yyz2-d26u02: `~/.tt-project/check-mirrors` and `~/.tt-project/checks-env` are symlinks into
  `/mnt/raid/smarton/ttproject-cache/`; login shell `TMPDIR=/mnt/raid/smarton/tmp`, `TTP_HOME` empty. So the harness's
  mirror and per-run checkout land under /mnt/raid/smarton; only the scratch `/tmp/ttp-rc-<id>` (small) is outside.
- Checks env there: key 0c594e2e7d0528a0, lock sha256 33c62f6c...dae381 = FastH3's bundled `checks-python.lock`, python
  /usr/bin/python3.10 3.10.12. Expected: FastH3's key is the same, env ready, `checks.spill_install` stays unset.
- Seed: the only tt-metal clone there (`/mnt/raid/smarton/fasth3-dev1452/tt-metal-74d30a3909cd`, task 1452's) is shallow
  with no refs, 229 MiB: a poor `delivery.checks_seed`. Without a full seed the first spilled run sends the whole
  history (6.5 GiB pack, 30041 first-parent commits) with no rate cap. OPEN: a full clone of our own under
  /mnt/raid/smarton/fasth3-checks (from public GitHub, on the host) to name in `delivery.checks_seed`.
  `_seed_script` (remotecheck.py:856) fetches `refs/heads/*` and `refs/remotes/*` of the seed, then looks for one of
  every 25th first-parent commit of our head (first 2000) in the mirror.
- origin/ltx-rt reads 15bb9b9ec960 at 05:47 PST (74d30a3909cd is an ancestor, 2 commits behind at the time of read).
- Next: (a) seed clone on the host (detached); (b) dry run of the three check scripts on origin/ltx-rt under the
  wrapper (detached, `tt-project/t1476/dry-run.sh`); (c) key list + probe; hand off `waiting`.

### Run 5603, 05:50-06:00 PST: dry run PASSED, key list, probe (order (1) of the 05:33 PST update done)

- Seed: `/mnt/raid/smarton/fasth3-checks/seed.git` on yyz2-d26u02, a full single-branch bare clone of ltx-rt from
  public GitHub made on the host in about 22 s (no token, nothing through the relay), 729M, not shallow.
- Dry run (`tt-project/t1476/dry-run.sh`, log `state/runs/5603/dry1476.log`, rc 0) of the three push test scripts on
  origin/ltx-rt 15bb9b9ec960 under our wrapper, on yyz2-d26u02:
  ltx-unit-tests 182 passed, 2 skipped (16 s); ltx-ref-tests 126 passed (18 s); h3-host-tests 752 passed, 3 skipped
  (13 s). Same counts as blx04's own push of that head (`state/pushes/t1487-20261208-132259-2317947.log`), which
  waited 973 s at the gate. Folder after it: 4.0G; /mnt/raid 21T, 4% used. Ledger entry 8147 covers the folder.
- Checks env on the host: FastH3's key is 0c594e2e7d0528a0, the env already there. `checks.spill_install` stays unset.
- Why FastH3 does not spill today: `delivery.checks_spill_hosts` is `[]` (an empty project list turns spill off), and
  all four push checks start with a path of blx04 (`checkspill.host_path` keeps such a check local).
- Keys for the coordinator to set (I do not edit project.json; checked with `push.check_list` and
  `checkspill.spillable`: checks 2-4 spill, check 1 stays on blx04):
  1. `ttp config FastH3 delivery.push_checks '["/home/smarton/fasth3/tt-metal/tt-project/harness/checks/push-branch-code-only.sh", {"pytest": true, "run": "\"${FASTH3_CHECKS:-/home/smarton/fasth3/tt-metal/tt-project/harness/checks}\"/ltx-unit-tests.sh"}, {"pytest": true, "run": "\"${FASTH3_CHECKS:-/home/smarton/fasth3/tt-metal/tt-project/harness/checks}\"/ltx-ref-tests.sh"}, {"if_exists": "models/tt_dit/tests/models/minimax_h3/test_lowres_steps_minimax_h3.py", "pytest": true, "run": "\"${FASTH3_CHECKS:-/home/smarton/fasth3/tt-metal/tt-project/harness/checks}\"/h3-host-tests.sh"}]'`
  2. `ttp config FastH3 checks.spill_wrap_cmd /mnt/raid/smarton/fasth3-checks/bin/fasth3-checks-wrap`
  3. `ttp config FastH3 checks.spill_pre_cmd /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-checks-spill-pre`
  4. `ttp config FastH3 delivery.checks_seed '{"yyz2-d26u02": "/mnt/raid/smarton/fasth3-checks/seed.git"}'`
  5. `ttp config FastH3 delivery.checks_spill_hosts '["yyz2-d26u02"]'` (last: it is the switch)
  6. optional: `ttp config FastH3 delivery.checks_spill_exclude '["blx06"]'` (the account pool's only host; the
     account's `checks.no_spill_hosts` bans it already).
- Undo: `ttp config FastH3 delivery.checks_spill_hosts '[]'` turns the spill off. Full undo: push_checks back to
  the absolute paths, `ttp config FastH3 <key> ''` for keys 2-4 and 6, then ledger 8147's undo for the folder.
- Probe: `tt-project/harness/bin/fasth3-checks-spill-ready` (harness commit 7fc0e6aa, test in
  `bin/tests/test_fasth3_checks_spill.py`, 9 passed): exit 0 once keys 1, 2, 3 and 5 are set, else 1.
- Code read (subagent, cites in the run's hand-off): a spilled pytest check gets no plugin and no report file; the
  verdict is the exit code. The checks env's bin is first on PATH there but the scripts call their own python by
  absolute path. With spill tried first (default) the run's claim is a bare slot with no test workers and no load
  gate, so check 1 does not wait at blx04's gate. Not proven by a run yet.
- NEXT (after the probe passes): spec steps 4-5. `ttp checks --spill-probe yyz2-d26u02`; one real
  `ttp checks --target origin/ltx-rt` on `t1463-land` (ddc859a8060c at the last read; re-read it) and compare test
  ids and pass counts with its last blx04 pass; a second run started while blx04's load is over 32 must start
  within 5 minutes; then the note `CHECKS spill: <host>, <what moved>, <undo>` and the note to Quad if not sent.

## Run 5630 (12-08, 09:06-09:45 EST = 06:06-06:45 PST): keys set, seeding without a key, the prover

Order asked by the coordinator: keys and values, the undo for each, waiting pushes, the probe.

1. Keys as set by the coordinator at 09:13 EST (`keys.json` has them as JSON):
   - `delivery.push_checks`: check 1 `harness/checks/push-branch-code-only.sh` by absolute path (stays on blx04, 0.1 s), then
     three `{"pytest": true, "run": "\"${FASTH3_CHECKS:-<root>/tt-project/harness/checks}\"/<name>.sh"}` for ltx-unit-tests,
     ltx-ref-tests and h3-host-tests (the last with its `if_exists`). These three may spill.
   - `checks.spill_wrap_cmd` = `/mnt/raid/smarton/fasth3-checks/bin/fasth3-checks-wrap` (on the host: nice 19, cores 4,5,36-41,
     8 workers, sets FASTH3_CHECKS to the staged checks and the staged python env).
   - `checks.spill_pre_cmd` = `<root>/tt-project/harness/bin/fasth3-checks-spill-pre` (30 s, read-only; 0 go, 75 not now:
     Quad's row free, tt-buddy, the stage record, and since this run the mirror's base on record).
   - `delivery.checks_spill_hosts` = `["yyz2-d26u02"]` (the switch).
   - `delivery.checks_seed` could NOT be set: `ttp config` refuses it as unknown (remotecheck.py:848 reads it, project.py:907-931
     does not list it). Instead: `harness/bin/fasth3-checks-seed-mirror <alias>` (harness commit c7a8d1c8, 11 tests pass) links
     the seed clone's packs into ttp's check mirror on the host and sets `refs/heads/base/<ltx-rt tip>`; the pre command returns
     75 until that is on record (`state/fasth3-checks-stage/d26u02.mirror`). Done at about 09:40 EST by the prover:
     `MIRROR_OK linked /home/smarton/.tt-project/check-mirrors/ca47aa50289a6761.git 15bb9b9ec960...`, ledger #8192.
2. Undo for each: `ttp config FastH3 delivery.checks_spill_hosts '[]'` alone turns the spill off. Then, if wanted:
   `ttp config FastH3 checks.spill_pre_cmd ''`, `ttp config FastH3 checks.spill_wrap_cmd ''`, push_checks back to four absolute
   paths (not needed: the `${FASTH3_CHECKS:-...}` form runs the same files on blx04). Files on the host: ledger #8147
   (`rm -rf /mnt/raid/smarton/fasth3-checks`) and ledger #8192 (`rm -rf` of the mirror dir above).
3. Waiting pushes: a push or checks run started BEFORE the keys were set never spills by itself (it keeps the check list and
   `spill_ok` it read at its start: push.py:5551; cli.py:4796, 4814, 4853, 5236): end it and run it again. One started AFTER
   the keys were set and parked at the gate tries the spill pool again every 60 s and goes to the host by itself once the host
   answers, is out of quarantine (spill probe passed) and the pre command passes.
4. Probe that a check ran on the host: `tt-project/harness/bin/fasth3-checks-spill-ran [--since EPOCH] [LOG...]` (harness
   commit 89417aa9; exit 0 with one line per log holding `ttp remote check: checking <head> on yyz2-d26u02`), and
   `ttp checks --slot-status`. In a run's checks.json: `"spilled_to"`.

Reference (blx04): run 5506, head 297e7379abb5, passed in 198.1 s: ltx-unit-tests 182 passed 2 skipped, ltx-ref-tests 126
passed, h3-host-tests 750 passed 3 skipped; 1058 unique passed ids
(`grep -ohE 'PASSED [^[:cntrl:]]+' | sed 's/[[:space:]]*$//' | sort -u`).

Route: the bridge to yyz2-d26u02 (blx04 127.0.0.1:2254, Quad's) dropped at about 09:18 EST, the spill probe failed and ttp put
the host in quarantine; a SPILL OFF notify and a note to Quad (c1c049a042abb298) went out. The port listens again since
09:33 EST; at 09:41 EST `fasth3-checks-spill-pre --box` is 0 again.

The prover: `tt-project/t1476/prove.sh`, detached as `prove1476` at 09:38 EST (log and rc: `state/runs/5630/prove1476.log`,
`.rc`; results `/home/smarton/fasth3/data/t1476/prove/`: `result.txt`, `done` = "<rc> <why>", rc 0 proved, 1 failed with a
SPILL OFF notify, 3 not run). Steps: A box up (done), B mirror base and ledger (done), C `ttp checks --spill-probe` until it
passes, D and E two real `ttp checks --fresh --target origin/ltx-rt --worktree /home/smarton/fasth3/data/t1476/wt` of
297e7379abb5 started while blx04's load is 32 or more (each must reach the host within 300 s, pass, and pass run 5506's 1058
ids), F the proof file `/home/smarton/fasth3/data/t1476/spill-proved` and the notes `KEYS: spill proved` and `CHECKS spill:`.
The proof file no longer gates pushes (coordinator, 09:36 EST); the prover still makes it and the notes.

Findings sent as notes at 09:40 EST:
- task 1457's push died at 09:10 EST with `TypeError: for_command() takes 2 positional arguments but 3 were given`: the harness
  runtime's workercpu.py and detach.py changed at 09:01:34 EST under the push that had waited since 08:25 EST. Not a path
  every push takes; a fresh push does not hit it (detach.py:527 passes the 2 arguments workercpu.py:206 takes).
- blx04's load: pid 3572178 `fullrun.sh full1` is project ttproject's task 11182 (gsplat bench), run 24729, nice 10, 157
  processes. One note to ttproject (b5c8b7a1a1a4b59f) with the user's words of message id 3897. Nothing of theirs touched.

Next step for the wake: read `/home/smarton/fasth3/data/t1476/prove/done` and `result.txt`. rc 0: copy `result.txt`, `D.json`,
`E.json`, `D.ids` count and `probe.out` tail into `tt-project/t1476/prove/`, tp-commit, tell Quad the box now takes FastH3's
checks (one note), write the conclusion (what runs where, seconds on the host against 198 s, the undo, what waits), hand off
done. rc 3: start the prover again the same way (`ttp detach prove1476 --idle-ok "..." -- bash tt-project/t1476/prove.sh`)
or wait on the route. rc 1: check the SPILL OFF notify went out, name the failing step, hand off with the fix as a follow-up.

## Run 5656 (12-08, 09:50-10:35 EST = 06:50-07:35 PST): the spill is proved; why a check still parks; the rule; what waits

Result (files in `tt-project/t1476/prove/`: `result.txt`, `D.json`, `E.json`, `ids.txt`, `probe.out`, `ledger.out`, `seed.out`):
- Run E: `ttp checks --target origin/ltx-rt` on head 297e7379abb5, started at blx04 load 81.73, was on yyz2-d26u02 20 s after
  its start and passed in 205 s (ttp's record: 202.5 s wall, `spilled_to` yyz2-d26u02). The same checks on blx04: 198.1 s
  (run 5506). 1058 unique passed test ids, none differing from run 5506's.
- Run D: passed on the host, 1058 ids, none differing; on the host 30 s after its start (load 39.33). 1446 s in all, because
  the route to the host dropped twice (09:18 and 09:44 EST) and each drop sent the run back to blx04's gate; its last try took
  166.6 s.
- The prover's proof file: `/home/smarton/fasth3/data/t1476/spill-proved` (10:09 EST).

What runs where now: check 1 (`push-branch-code-only.sh`, under a second) on blx04; the three pytest checks
(`ltx-unit-tests.sh`, `ltx-ref-tests.sh`, `h3-host-tests.sh`) on yyz2-d26u02's host CPUs at nice 19 on cores 4,5,36-41 with 2
workers, through `checks.spill_wrap_cmd`, only while Quad's row and tt-buddy read the box free (`checks.spill_pre_cmd`).
Undo: `ttp config FastH3 delivery.checks_spill_hosts '[]'` (checks then run on blx04 as before); the host's files: ledger
8147 (`rm -rf /mnt/raid/smarton/fasth3-checks`) and 8192 (the check mirror).

Why a check still parks (coordinator's orders of 09:57 and 10:08 EST):
- A dropped route (the loopback forward 127.0.0.1:2254 through the owner's Mac flapped at 09:18, 09:44-09:49 and about 10:03
  EST) ends the remote check with exit 75; ttp runs all checks again, on blx04 if the host is out, and `checks.load_guard`
  parks them there.
- The host stays out through (1) ttp's probe back-off after failed ssh probes, 60 s doubling to 900 s, hard-coded, no key, no
  clear command (`runtime/ttp/checkspill.py:179`, `:1692`); (2) our pre command's veto while tt-buddy's row reads
  'unreachable', up to tt-buddy's next 10-min poll (`bin/fasth3-checks-spill-pre`, `buddy()`). Not changed: Quad's go is
  'only while Quad's row and tt-buddy read it free'. Asked Quad (note 9a335dd98666f9f9) whether a fresh read of the box
  (`fasth3-checks-wrap --guard`) may stand in for an 'unreachable' row.
- A plain `ttp checks` run tries the spill pool again every 60 s and leaves for the host by itself (run D did at 10:00:40 EST).
  A `ttp push` does not: its sent-back check runs on blx04 once (`runtime/ttp/push.py:1240` `_run_or_here`, message at :1270,
  call sites :4515 and :4922) and waits at the gate (task 1457's push: 19 min). No key changes that; no ttp command starts a
  push's checks straight on the spill host. Upstream follow-up in the hand-off.
- Until that is fixed: one bullet in `prompts/worker.md` under 'Landing on ltx-rt' (harness commit 5ed5a831; undo
  `git revert 5ed5a831`): a push or checks run of yours that fell back and waits over 3 min at the gate is stopped and
  started again once `ssh -o BatchMode=yes -o ConnectTimeout=10 yyz2-d26u02 true &&
  tt-project/harness/bin/fasth3-checks-spill-pre yyz2-d26u02` passes and any `next try at` time is over.

blx04's load, read 10:03-10:20 EST (load 59.6-94.6 on a gate of 32): CPU by unit over 15 s (cgroup cpu.stat, about 30 cores
busy): ttproject's service 4.9 cores (2.2 in another sample), FastH3's own workers about 7 (task 1517's CPU reference render
3.8, task 1482's land checks 1.8, task 1511 1.4), sulphur's workers 6.7 and its service 1.2, Quad 1.2, device job 142 2.3.
Host forks 400-2,200 a second, not split by project. So ttproject's t11182 run is the largest single unit, not the main part.
Note to ttproject with these facts and the question (job count down, or a Beanfield host): 514cbe2c4b2ebf64.

Left: the upstream fix (a push's sent-back check waits for or returns to its spill host); Quad's answer on the fresh read;
the route itself (the Mac bridge) is the weak part: every flap costs a rerun of all checks.
