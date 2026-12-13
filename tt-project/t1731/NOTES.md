# t1731: yyz2-d35u02 as a FastH3 dev device box (order o674, owner's word msg 5098)

Lane folder on the box: /mnt/raid/smarton/fasth3-d35u02 (nothing of ours elsewhere). Results on blx04:
/home/smarton/fasth3/data/t1731/. Scripts here are t1588's (yyz2-d30u08) with the names changed.

## State (run 6792, 21:30 PST 12-12)
- Reach: ssh works (bh-glx-803-d35u02, 64 CPUs, 566 G RAM, /mnt/raid 812 G free, 32 chips listed). The route is a
  loopback forward from blx04. The source boxes (yyz2-c21u08, yyz2-d30u08) do not reach it (publickey refused), and
  neither has a build of the tip: the build goes from blx04 (rsync -z, 4 MB/s cap, nice 19; 2-3 G, more than
  rule 6's 200 MB: a context gap), every weight file comes from public Hugging Face on the box with no token.
- Tip: ltx-rt a03c58046a9251c7cee886445dae86053f7c009f, build key 7521c0d87053
  (/home/smarton/fasth3/data/builds/7521c0d87053 on blx04).
- Machine change recorded: #9791 (undo: ssh -o BatchMode=yes yyz2-d35u02 rm -rf /mnt/raid/smarton/fasth3-d35u02; 14d).
- Set-up chain: `setup1731` detached at 21:25 PST (log state/runs/6792/setup1731.log, rc file .../setup1731.rc;
  check: harness/bin/ttp detach --check <rc file>). 21:27 PST: small files and venv done (torch 2.11.0+cpu), build
  rsync and the Flash + base fetches running. It writes /home/smarton/fasth3/data/t1731/PROOF_READY once tree, env,
  build, Flash and base parts are on the box and the import check passed, then fetches the transformer, LightX2V,
  v1t, the upscaler, HyperFlow 8-step and Mystic (markers DONE-* in the box folder; a rerun resumes by them).
  Its box steps hold back while /home/smarton/fasth3/data/t1731/chain/device-wants exists (rule 4).
- Quad on the box: soak Quad task 15777 held the chips at 21:23 PST (row: busy until 21:33 PST); it yields on a
  note (asked 21:10 PST for 21:45 PST, note 854020dca4372eff queued). Quad's box-status row still carries the
  SysEng-loan text in column 6 (others_device_ok): stale against the owner's word of 20:45 PST (msg 5098) and Quad's
  own tests there since 18:03 PST; the gate does not read that column. Name it in the hand-off.
- FastH3's `ttp lock --probe yyz2-d35u02` says free while Quad holds its own lock of that name (missing-entry note
  sent): gate1731.sh also reads `ttp machines activity`, Quad's box-status row (column 2) and the box's holders.
- Twin: /home/smarton/fasth3/data/t1526/out/flashon-b1574/flashon-b1574-ex4s-n243-f6-e-s44.json (blx04 job 343, tree
  14036f3c9c2f): latent 9e4ba95f7a2ecf18, frames 0b9816e082610250, audio b0a8bb3af139fae6. Records of 18 later trees
  carry the same latent hash.
- v1tm (ErosMax + Mystic merged, 40 G) is a built file with no copy on blx04: not on the box.

## State at 21:38 PST 12-12 (run 6792, after the coordinator's update of 21:35 PST)
- Coordinator update (binding): no device job, chip read or device open on the box while Quad's soak (Quad task
  15777) runs, whatever our lock says. Before a job two things: Quad's note that the soak has stopped and the device
  is free, and our own read-only look that no process holds a chip. gate1731.sh now needs the file
  /home/smarton/fasth3/data/t1731/QUAD_FREE (a model run that read Quad's note writes the note id and time into it;
  a busy row of Quad's voids it) beside its other reads. If Quad keeps the soak: a ROWS note saying so, hand off.
- Notes to Quad, all replies to e8df681425023603, all still queued at 21:36 PST behind the 10-an-hour limit:
  854020dca4372eff (please stop the soak, 21:10 PST), 18d6cdd6f7f8265b (rule 8: what runs), 46d72fda78c058d6 (lock
  shared by all projects + we wait for your note). Check: `harness/bin/ttp note --status <id>` (exit 0 delivered).
- Quad's row at 21:35 PST: `busy | #15777 run.sh | 20:43 PST 12-12 | next check 00:52 PST 12-13`. The holders look
  read `holders: none` at 21:34 PST (the soak holds no chip open between its steps), activity still `holds`.
- Set-up chain `setup1731` (detached, log state/runs/6792/setup1731.log): at 21:34:57 PST PROOF_READY (tree
  a03c58046a92, venv, build 7521c0d87053, Flash 26 G sha OK, base parts sha OK, import check OK). It goes on with the
  transformer, LightX2V, v1t, the upscaler, HyperFlow 8-step and Mystic at nice 19, idle io class, CPUs 60-63.
- Lane chain `lane1731`: stopped by me at 21:36 PST (pid 3009618) so nothing of ours polls the box while Quad soaks.
  No device job of ours has run on the box.
- tp-commit refuses a run without a worktree (as task 1730, upstream note eebe7be430bfc39a): the t1731 files are
  on disk in tt-project/t1731/, not committed. The harness repo (tt-project/harness, its own git repo) takes plain
  commits of single paths (tasks 1730 and 1732 did so for bin/fasth3-lanes.txt).
- ready1731.sh (show|put) writes USABLE and READY once PROOF.txt has BYTES_EQUAL and REPEAT_EQUAL.

## State at hand-off (run 6792, 21:44 PST 12-12): waiting, light tier, on t1731/probe1731.sh
- Quad's row at 21:39 PST: `busy | #15777 run.sh | 20:43 PST 12-12 | until unknown`. Our three notes to Quad were
  still in the outbox at 21:39 PST (the hourly limit); Quad has not answered. No device job of ours has run.
- `t1731/probe1731.sh` (model-free, no ssh, no chip read; last reads in /home/smarton/fasth3/data/t1731/probe.last)
  passes when Quad replied to 854020dca4372eff or 46d72fda78c058d6 (`ttp ack-wait probe --from Quad --hash <id>`),
  or Quad's row is no longer busy, or the set-up chain failed, or it is past 01:05 PST 12-13.
- The wake: `harness/bin/ttp steer` and `harness/bin/ttp ack-wait probe --from Quad --hash 854020dca4372eff` show
  Quad's reply. Quad says stopped and free: step 0 below. Quad keeps the soak, or no answer and the row still busy
  past 01:05 PST: one `ttp note "ROWS yyz2-d35u02 not usable yet: Quad keeps its soak ..."` and hand off (coordinator
  update point 6: no retry loop). The set-up chain's end: last line of state/runs/6792/setup1731.log
  (`SETUP_END markers: ...`; a `SETUP_NO:` line names a failed step; a rerun of setup1731.sh resumes by the markers).
- 21:46 PST: the set-up chain ended rc 0 (`SETUP_END`, every marker): the transformer, LightX2V, v1t (40.2 G), the
  upscaler, HyperFlow 8-step and Mystic are on the box, each sha256 equal (GET_OK / UPS_OK / SHA_OK lines in
  state/runs/6792/setup1731.log); /mnt/raid 604 G free. Left: the warm caches and the proof (device jobs).
- Quad's row at 21:44 PST: `busy | #15777 reliability soak | until 09:39 PST 12-13`. The probe's time bound is now
  09:50 PST 12-13 (it still passes at once on Quad's reply or a row that is no longer busy). Read "01:05 PST" in the
  lines above as 09:50 PST 12-13. A ROWS note at 21:48 PST says the box is not usable yet and why.
- The hand-off asks for a light wake (coordinator update point 5). A light wake that finds Quad's note unclear, or
  that must judge the proof rows, hands back `waiting` with `wake_tier` standard and `retry_after_s` 0.
- Obligation o674: progress recorded 21:44 PST; the receipt (`ttp obligation receipt o674 "<evidence>"`) only once
  the box is usable and checked.
- Step 3 (health check) is handed on as a follow-up task; Quad's box-status row covers the box until it lands.

## Next steps
0. After Quad's note (soak stopped, device free): write QUAD_FREE (note id, time), run t1731/gate1731.sh once.
1. Lane: `harness/bin/ttp detach lane1731 --idle-ok "waits on the yyz2-d35u02 lock and Quad's yield" --
   /home/smarton/fasth3/tt-metal/tt-project/t1731/lane1731.sh all` (waits for PROOF_READY, then the gate, at most
   two build jobs for label flashon-d35c, then the proof clip twice: flashon-d35p and flashon-d35q; rows and the
   lines BYTES_EQUAL|BYTES_DIFFER and REPEAT_EQUAL|REPEAT_DIFFER in /home/smarton/fasth3/data/t1731/PROOF.txt).
   At its start: the rule-8 reply to Quad (`ttp note --reply e8df681425023603 ...`).
2. BYTES_EQUAL and REPEAT_EQUAL: USABLE + READY in the box folder (evidence + the rules), the row
   `yyz2-d35u02 yyz2-d35u02 /mnt/raid/smarton/fasth3-d35u02` with rule comments in harness/bin/fasth3-lanes.txt,
   `ttp note "ROWS yyz2-d35u02 usable: ..."`. BYTES_DIFFER with REPEAT_EQUAL: one blx04 job for a twin at the tip
   (own copy of harness/templates/blx04-submit.sh, FASTH3_BLX04_REASON). Else NOT-USABLE with the evidence, one
   line to Quad, a ROWS line saying not usable, no lanes row.
3. Health check for the box in the harness schedules (read-only: ssh reach and chip count), committed.
4. Hand-off: no_push (box set-up and harness notes only), cells d35u02-reach/tree/weights/proof.

## State of run 6802 (22:05 PST 12-12): the lane runs, hand-off waits on it
- Coordinator update 21:52 PST (binding): Quad opened the box for FastH3 (its note 2587f8f7815d7fb1, 21:40 PST: the
  soak is being stopped, one lock `ttp lock yyz2-d35u02`, the soak yields within 10 minutes to a waiting job, it
  restarts only when our queue is empty). Queue the proof job under the lock; the job's first step is the look on the
  box that no process of anyone holds a chip (job1731.sh holders; exit 75 and nothing opened if one does). If soak
  processes run while our lock is granted: no device open, release the lock, ONE urgent note to Quad that the lock is
  not shared, wait for its second note. After a hung or killed job: stop, ONE urgent note to Quad, nothing more there
  until Quad's word (no reset by us, msg 5098 wins over Quad's ask).
- Our one answer to Quad went as urgent note 46f61e8d1ef1ec9c (delivered). The machine entry is shared by all
  projects since about 21:56 PST (`ttp machines list` shows `(shared by all projects: yyz2-d35u02)`).
- Scripts changed this run (all in tt-project/t1731/, uncommitted on disk: tp-commit refuses a run with no worktree):
  gate1731.sh (shared lock: only occupancy and ssh reach; `gate1731.sh quad` = another project other than soak 15777
  holds or waits), lane1731.sh (queues on the lock, six waits of 600 s; exit codes below), job1731.sh (on the box as
  sha256 db669957d13e85ef), finish1731.sh (new: the model-free end step), ready1731.sh.
- Lane: `lane1731` detached 22:01:42 PST (pid 2123652), log tt-project/state/runs/6802/lane1731.log, rc file
  tt-project/state/runs/6802/lane1731.rc; check `harness/bin/ttp detach --check <rc file>`. Job logs
  /home/smarton/fasth3/data/t1731/chain/<tag>.log. 22:01:47 PST: the lock was granted at once, the on-box look
  passed, build job c1-060143 (label flashon-d35c, 537 s) started with box load 2.24. Then at most one more build
  job, then the proof clip twice (flashon-d35p, flashon-d35q, 300 s each), rows in
  /home/smarton/fasth3/data/t1731/PROOF.txt, then finish1731.sh.
- Lane exit codes: 0 rows written (read PROOF.txt); 10 the lock was not granted in six waits; 11 fewer than 32
  chips; 12 a job failed; 13 no DiT cache after two build jobs; 14 no PROOF_READY; 15 another project's process on
  the box under our lock (nothing opened); 16 another project's test holds or wants the box (we left); 17 a job hung
  past budget + 150 s (no kill, no reset; its lock hold stays). For 15 and 17 the one line for Quad is in
  /home/smarton/fasth3/data/t1731/chain/QUAD_LINE.txt: send it as ONE `ttp note --to Quad --urgent`, then wait.
- finish1731.sh (safe to run twice; markers READY_PUT, LANES_DONE, ROWS_SENT in /home/smarton/fasth3/data/t1731/):
  only with BYTES_EQUAL and REPEAT_EQUAL it puts USABLE + READY on the box (ready1731.sh put), adds the box's row
  with its rules to harness/bin/fasth3-lanes.txt (one commit of that path in the harness repo), sends the ROWS note.
  Exit 0 `FINISH_OK`; 4 rows not equal; 5, 6, 7 = step 1, 2, 3 failed (rerun it).
- The wake (standard tier, it judges): last lines of the lane log; rc 0 and `FINISH_OK` (or the three markers):
  check the lanes row and USABLE on the box, `ttp obligation receipt o674 "<evidence>"`, hand off done with the
  health-check follow-up. BYTES_DIFFER with REPEAT_EQUAL: one blx04 twin job at the tip. Other: NOT-USABLE file, one
  line to Quad, ROWS note not usable, no lanes row, no retry loop.

## State of run 6804 (22:20 PST 12-12): end step extended, health check in, the lane is in the proof jobs
- Update of 22:09 PST acted on (ack note sent): finish1731.sh now (a) tries once, before READY, to fetch the LightX2V
  ref2va adapter onto the box from Hugging Face with no token (box1731.sh get, 280 s cap; the result line is
  /home/smarton/fasth3/data/t1731/REF_LINE, the output ref-get.out), (b) names the reference-route files in the ROWS
  note (LightX2V ref2va adapter; ErosMax -r2v as served = v1t, on the box; the card's ref2va_orthfix file, 40 G,
  public, not on the box; merged ErosMax+Mystic v1tm, a built file, not on the box and not fetchable; Flash
  ref2va_bf16 not on the box), (c) sends Quad the one line as `ttp note --reply f2de711c1d41031e` (marker QUAD_TOLD;
  best effort: no marker = the reply is still owed, send it once by hand).
- Step 5 done: harness commit f06611a2 (bin/fasth3-lane-health + its 5 stub tests) and fa7ab65c (schedule
  fasth3-health-yyz2-d35u02 in schedules.json, committed by the daemon): one ssh and `ls /dev/tenstorrent`, 32 chips,
  no fix, escalate coordinator, every 10 min (30 min once healthy 3 runs). `ttp heal test` healthy at 22:18 PST.
- Lane (pid 2123652, log tt-project/state/runs/6802/lane1731.log): build job 1 508 s (stopped on time), build job 2
  375 s, CACHE_OK at 22:16:47 PST; proof job p started 22:16:48 PST, then q, then finish1731.sh.
- Next: when `ttp detach --check tt-project/state/runs/6802/lane1731.rc` passes, read the log tail and PROOF.txt;
  FINISH_OK: check the markers, the lanes row and USABLE, give `ttp obligation receipt o674`, hand off done.

## State of run 6804 (22:22 PST 12-12): both proof jobs ended, the rows step runs; model-free ending written

- The task's scripts and notes are committed in the root: aef0e2416256 (tp-commit took them from a run with no worktree;
  upstream note eebe7be430bfc39a is fixed in 0.2.2236 and acked).
- Lane (pid 2123652, log tt-project/state/runs/6802/lane1731.log): cache built in 2 jobs (508 s and 375 s),
  proof job p1-061648 112 s rc 0, proof job q1-061856 108 s rc 0 (ended 22:20:48 PST). Next in the lane: the rows
  to /home/smarton/fasth3/data/t1731/PROOF.txt, then finish1731.sh (reference adapter fetch of up to 280 s, USABLE
  and READY, lanes row, ROWS note, Quad reply).
- `end1731.sh` (new): the on_pass_cmd of a waiting hand-off. After the lane's rc file says exit 0 it checks
  BYTES_EQUAL and REPEAT_EQUAL, the markers READY_PUT, LANES_DONE, ROWS_SENT, the lanes row (committed), USABLE and
  READY on the box, gives the receipt of o674 and writes the done hand-off to $TTP_RESULT. Any miss: exit 1, a model
  run judges.
- Exact next step: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/6802/lane1731.rc` (0 ended well,
  4 ended failed, 1 running). Ended with FINISH_OK: check the markers in /home/smarton/fasth3/data/t1731/, the row in
  harness/bin/fasth3-lanes.txt, then `ttp obligation receipt o674 "<evidence>"` and the done hand-off (cells
  d35u02-reach, d35u02-tree, d35u02-weights, d35u02-proof; no_push). Rows differ: NOT-USABLE on the box, one line to
  Quad, a ROWS note that says not usable, no lanes row, no retry loop. Lane exit 15 or 17: chain/QUAD_LINE.txt as one
  urgent note to Quad, then wait for its word.

## Result of the proof (run 6804, 22:22 PST 12-12): repeat-equal, differs from blx04 job 343, equal to the tip-era twins

- The lane ended 22:22:10 PST: `finish1731 rc 4`, `LANE_END rc 0`. Rows: `/home/smarton/fasth3/data/t1731/PROOF.txt`.
  `BYTES_DIFFER` against blx04 job 343 (task 1526, tree 14036f3c9c2f), `REPEAT_EQUAL` (jobs p1-061648 112 s and
  q1-061856 108 s, rc 0, render call 14.9 s each; the clip of cache job c2-061016 has the same hashes: three equal renders).
- Noise equal in all rows (video 66c38c4a09d8, audio 71125d391cae). Job 343: latent 9e4ba95f7a2ecf18, frames
  0b9816e082610250, sound b0a8bb3af139fae6. The box, three times: latent 4f8fb198efee2097, frames 1130b80fcce284ad,
  sound e72f3fe53ece761c.
- Cause: ltx-rt commit a3bcb6465a02 ("minimax_h3 Flash: the 10 s first + last request at 1344x768 runs the BALANCED
  all-gather matmul pins", landed 12-09 about 15:00 PST) lies between job 343's tree and the tip and changes this cell's
  bytes. Task 1634's A/B at one tree (941295c29c7f) shows it: arm base gives latent 9e4ba95f7a2ecf18, arm bal gives
  4f8fb198efee2097 with frames 1130b80fcce284ad and sound e72f3fe53ece761c.
- Every blx04 record of this clip (jobs 993, 343, 348, 366, 371, 373) is from before that commit: no blx04 twin of a
  tip-era tree exists.
- Records of the same clip from the same noise at trees that hold the commit, all three hashes equal to the box's:
  `data/t1633/out/fl1633p` (tree a3bcb6465a02, job p48-153040-1, lane yyz2-d30u08), `data/t1633/out/fl1633l` (tree
  4b4bad81c4ce, lane yyz2-c21u08), `data/t1633/out/fl1633e`, `data/t1652/lane-yyz2-d30u08/out/ss1652f0` and `ss1652y0`
  (tree 00cabdd538c1), `data/t1661/out/fl1661w5` (tree 29a433ebbce3, an ancestor of the tip), `data/t1656/out/fl1656c-base`.
  Both lanes were themselves proven by bytes against blx04 before the commit.
- Decision: the box is usable. The spec's twin does not fit (older tree); a blx04 twin at the tip would take blx04's one
  FastH3 turn that orders o671, o672 and o675 wait for, and the two proven lanes give the same proof. Every text says
  it as it is: differs from job 343, equal to the lanes' tip-era records, repeat-equal.
- Next step: `tiptwin1731.sh` appends the checked `BYTES_EQUAL_TIP` rows to PROOF.txt; the texts of ready1731.sh,
  finish1731.sh and end1731.sh are corrected; then `finish1731.sh` once (USABLE and READY on the box, lanes row, ROWS
  note, reply to Quad), `ttp obligation receipt o674`, hand-off done. end1731.sh was written as the model-free ending
  of the lane wait and was not used (the lane ended inside this run).

## End step finished (run 6804, 22:33 PST 12-12)

- `finish1731.sh` ran detached, rc 0 (`state/runs/6804/finish1731.log`, line FINISH_OK). Markers in
  `/home/smarton/fasth3/data/t1731/`: REF_LINE, READY_PUT, LANES_DONE, ROWS_SENT, QUAD_TOLD.
- USABLE and READY put on the box at 22:33 PST (READY.txt sha256 starts 03a5b1b91a5b; `ready.out` has the
  READY_PUT line, written only after both copies to the box went through).
- Lanes row: `tt-project/harness/bin/fasth3-lanes.txt` line 39, harness commit ae149ea0.
- ROWS note sent 22:33 PST (rc 0); Quad told by the reply to f2de711c1d41031e, filed as e12e42c9dd1a7640.
- LightX2V ref2v adapter fetched onto the box with no token (sha256 equal to blx04's copy).
- Proof rows: `/home/smarton/fasth3/data/t1731/PROOF.txt` (REPEAT_EQUAL, 4 BYTES_EQUAL_TIP rows from the lanes
  yyz2-d30u08 and yyz2-c21u08, BYTES_DIFFER against blx04 job 343 of tree 14036f3c9c2f, from before ltx-rt
  commit a3bcb6465a02). No blx04 job was sent.
- Open at 22:41 PST: the read-back ssh to the box was refused (loopback forward on port 2252 down). One
  re-check is allowed, no tunnel or retry loop of our own; schedule `fasth3-health-yyz2-d35u02` watches the box.
- Left: the o674 receipt, `tp-commit --check`, result.json.
