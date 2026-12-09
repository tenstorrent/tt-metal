# t1594: FastH3 device lane on yyz2-d26u08 (host bh-glx-803-d26u08)

Lane folder on the box: `/home/smarton/fasth3-d26u08` (the box has no /mnt/raid; root disk, cap near 270 G).
READY marker (not written yet): `/home/smarton/fasth3-d26u08/READY`.
Lock for every device command: `ttp lock yyz2-d26u08 -- <cmd>` (shared with Quad; Quad note 492f901c49c11f4c).
Machine ledger: #8475 (lane folder, undo `rm -rf /home/smarton/fasth3-d26u08`).
Scripts: commit 75ed4db4370b (box1594.sh, job1594.sh, stage1594.sh, chain1594.sh, drive_flash1594.py).

## Done (00:56 EST 12-09, run 6024)
- State read, `FIRST:` note. Chip reads (read only, nothing opened): 31 at 00:42 EST (08:00.0 and
  /dev/tenstorrent/7 absent during Quad's tray-test reset stage), 32 at 00:47 EST (the note to Quad also names 00:58 EST: wrong, no such read).
- Small stage sent (`SMALL_OK 14 files`, DONE-small).
- Box set-up running detached on the box: `box1594.sh all`
  (log `/home/smarton/fasth3-d26u08/detach/box1594.log`, rc `.../detach/box1594.rc`).
  At 00:55 EST: VENV_OK (torch 2.11.0+cpu), SRC_OK ba296b215de6 (863 M), Flash 26 G fetched from
  Hugging Face, `SHA_OK flash: 9 files equal blx04's list`; build running (build.log), base fetch running.
- Adapters copy from blx04 running detached here: `adapters1594` (rc in run 6024's folder).
- Chain started detached here: `chain1594` (rc `tt-project/state/runs/6024/chain1594.rc`, data in
  `/home/smarton/fasth3/data/t1594/`): waits for the 7 markers, chip count under the lock, up to 14
  cache-build jobs (label flashon-d26b), up to 3 proof jobs (label flashon-d26), then `ROWS.txt`.

## Next step
1. Markers on the box: `ssh yyz2-d26u08 ls /home/smarton/fasth3-d26u08 | grep DONE`.
   A failed build: `tail /home/smarton/fasth3-d26u08/tmp/build.log`; fallback is blx04's build
   `/home/smarton/fasth3/data/builds/f1d42f712847` by rsync (then B != W in box1594.sh and job1594.sh).
   Once DONE-build and DONE-venv exist, `box1594.sh check` may be run by hand (CPU only) so the chain
   need not wait for the transformer fetch.
2. Chain end: read `/home/smarton/fasth3/data/t1594/ROWS.txt` (BYTES_EQUAL or BYTES_DIFFER against the
   blx04 twin `/home/smarton/fasth3/data/t1526/out/flashon-b1574/flashon-b1574-ex4s-n243-f6-e-s44.json`,
   blx04 job 343, tree 14036f3c9c2f; `call_s` beside blx04's, with the LOAD lines; retake at load > 16).
   Differ: PSNR and first stage that differs (noise, latent, frames, audio). Post `ROWS`.
   `CPU_ONLY` in ROWS.txt (chips under 32): no device job, one note to Quad with the read, `ROWS` says CPU only.
3. Write `/home/smarton/fasth3-d26u08/READY` (commit, weights table, command line
   `ttp lock yyz2-d26u08 -- ssh -o BatchMode=yes yyz2-d26u08 /home/smarton/fasth3-d26u08/bin/job1594.sh flash <tag> <budget 150..570> <label> <plan> [tasks file]`),
   post `READY: yyz2-d26u08` with the lane folder and the marker's full path, then
   `ttp obligation receipt o634 "<evidence>"`.

## State at 01:03 EST 12-09 (run 6024, after its 3rd compaction)

- Box: `DONE-small DONE-venv DONE-src DONE-flash DONE-base`; Flash 9 files and base H3 45 files equal blx04's sha256 lists;
  transformer fetch (62 G) running; build at [1301/1687]; 377 G free; box load 39 while the build runs.
- Detached jobs of this run (folder `tt-project/state/runs/6024`):
  - `box1594` on the box (`box1594.sh all`): rc `/home/smarton/fasth3-d26u08/detach/box1594.rc`, log beside it.
  - `adapters1594` (blx04 → box rsync of the two adapters, then sha): `adapters1594.rc`.
  - `chain1594c` (the chain; `chain1594` and `chain1594b` were my own earlier starts, stopped by me for script edits):
    waits for the set-up markers, reads the chip count under the lock, builds the Flash cache leaves (jobs b*, label
    `flashon-d26b`), renders the proof clip (jobs p*, label `flashon-d26`), writes `/home/smarton/fasth3/data/t1594/ROWS.txt`
    (rows, BYTES_EQUAL or BYTES_DIFFER, LOAD lines, PSNR_FRAMES over the lossless frames when bytes differ), ends `CHAIN_DONE`.
- Lane scripts since the first notes: `job1594.sh` takes `T1594_TREE=tree-<12 hex>` from its tasks/ file (another commit's
  Python tree on the tip's build); `stage1594.sh tree <commit>` sends such a tree (refused when ttnn or tt_metal differ from
  the tip), `stage1594.sh task <file>` sends a job's KEY=VALUE file into tasks/.
- Twin: blx04 job 343's clip `/home/smarton/fasth3/data/t1526/out/flashon-b1574/flashon-b1574-ex4s-n243-f6-e-s44.json`, tree
  14036f3c9c2f (two commits before the tip; no blx04 Flash clip of the tip itself is on record). Its call_s 42.66 s is a
  first-of-kind clip under blx04 load 62: compare the forwards (about 2.22 s each on blx04), and say so.
- Chip reads so far: 31 at 00:42 EST (one PCI function absent while Quad's tray test reset), 32 at 00:47 EST. The note to
  Quad (492f901c49c11f4c) wrongly says "00:47 and 00:58 EST": say so in the hand-off, send no second note.

Next step, in order:
1. `ttp detach --check tt-project/state/runs/6024/chain1594c.rc` (and the box job's rc: not 0 means a failed build or
   fetch: read `$T/tmp/build.log`, `$T/detach/box1594.log`; fallback for a failed build: rsync blx04's build
   `/home/smarton/fasth3/data/builds/f1d42f712847`, whose ttnn and tt_metal equal the tip's).
2. Read `ROWS.txt`; post `ttp note "ROWS: ..."` (bytes, PSNR, first stage that differs by `equal_to_twin`, warm seconds and
   forwards beside blx04's, the box's load; take the row again when the load was over 16). `CPU_ONLY`: one note to Quad.
3. Write `/home/smarton/fasth3-d26u08/READY` and `tt-project/t1594/READY` (same text), post `READY: yyz2-d26u08` naming the
   lane folder and the marker's full path, then `ttp obligation receipt o634 "<evidence>"`.

## State at 01:14 EST 12-09 (run 6024, after its 5th compaction)

- CPU-side set-up on yyz2-d26u08 is done except the adapters copy (detached `adapters1594`, 1.4 G of 4 G):
  DONE-small, -venv, -src, -build, -check, -flash, -base, -transformer; `box1594` rc 0. ltx-rt ba296b215de6 built
  on the box (1687 steps, `BUILD_OK 1 _ttnn, 40 libs, 7.3G`), `IMPORT_OK torch 2.11.0+cpu`, `SHA_OK flash: 9 files`,
  `SHA_OK base: 45 files`. 348 G free in the lane's disk.
- chain1594c: rc 4, job b1-060659 rc 2 (the chain did not pass the plan; fixed in d6210d04294d).
- chain1594d: rc 4. Job b1-060759 (leaf build, label flashon-d26b) ended rc 6 at 01:08:11 EST after 0.43 s. First
  error line of `/home/smarton/fasth3-d26u08/jobs/b1-060759/flash.log`:
  `E       RuntimeError: Query mappings failed on device 0 (0000:01:00.0): No such device`
  (tt-umd src/pcie/pci_device.cpp:482, from `GetNumPCIeDevices()` at fixture set-up). Nothing was opened or written.
- Cause, by read-only reads at 01:09-01:13 EST: the chips are on PCI (32 of 32, driver bound, D0, AER counters 0,
  32 device nodes, re-created 00:43:53 EST), but their firmware does not answer: `tt_heartbeat`,
  `tt_fw_bundle_ver`, `tt_aiclk`, `tt_card_type` of chip 0 read "No data available"; the heartbeat reads on 1 of 32
  chips. On yyz2-d30u08 (same tt-kmd 2.11.0) `tt_fw_bundle_ver` reads 19.17.1.0. Task 1585 saw the same open error
  on exabox nodes whose chips did not answer. So it is the box's state after Quad's run, not our tree.
- Coordinator update of 01:10 EST: Quad's run ended 00:44 EST, chip 08:00.0 dropped off PCIe mid-run, the in-run
  glx_reset failed, tt-smi -f could not read the chips at 00:46 EST. The coordinator asked Quad to run the
  glx_reset and to say when tt-smi reads 32 chips. For this task: a read-only chip read under the lock first; if
  the chips do not read, open no device, a ROWS line with the read, wait for Quad's word, one reminder after
  30 minutes. READY only after 32 chips read and the proof clip ran. First job after READY: task 1561's checks.
- The second order text of 01:10 EST (user msg #4386, ltxserver on f201) does not touch this task.

Next steps:
1. `job1594.sh chips` also counts the chips whose firmware answers (sysfs `tt_fw_bundle_ver`); the chain waits
   until 32 answer (read under the lock, once every 2 minutes), then builds the leaves and renders the proof clip.
2. Start it as `chain1594e` (probe1594.sh names it), post the ROWS line (CPU only so far), hand off `waiting`.
3. On the wake: read `/home/smarton/fasth3/data/t1594/ROWS.txt`, judge, write PROOF.txt, `ready1594.sh put`,
   post `READY: yyz2-d26u08`, `ttp obligation receipt o634`.

## Hand-off of run 6024 at 01:20 EST 12-09: waiting

- Detached `chain1594e` (run folder tt-project/state/runs/6024; started with T1594_REMIND_AT=1796798700, 01:45 EST):
  reads the chips under the lock every 2 minutes (`job1594.sh chips` now counts the chips whose firmware answers;
  01:17 EST: PCI 32, device nodes 32, firmware answers on 1), sends Quad the text of
  /home/smarton/fasth3/data/t1594/REMIND.txt once after 01:45 EST (log chain/remind.log there), gives up after 5 h
  (exit 6), and once 32 answer builds the Flash leaves (exit 4 on failure) and renders the proof clip (exit 5).
- Wait probe: tt-project/t1594/probe1594.sh (the chain's end, or a reminder that was not sent).
- Last 20 log lines of the failed job b1-060759: tt-project/t1594/b1-060759-tail.txt.
- Still open at the wake: `adapters1594.rc` and DONE-adapters; ROWS, PROOF.txt, `ready1594.sh put`, the READY
  post, `ttp obligation receipt o634`. First job after READY: task 1561's checks (coordinator, 01:10 EST).

## Run 6071, state at 02:13 EST 12-09 (woken by the update "qwait-1594-own")

- `chain1594e` (rc file tt-project/state/runs/6024/chain1594e.rc) was still running at the wake: chips 32 of 32 since
  01:55 EST; leaf-build job b1-065526 stopped on time at 02:04 EST (rc 7, as designed), job b2-070437 ended rc 0 at
  02:12 EST (label flashon-d26b: the leaves are built); the proof job (label flashon-d26) runs next, then the chain
  writes /home/smarton/fasth3/data/t1594/ROWS.txt and ends.
- Follower, detached in run 6071 as `finish1594` (pid 446361; log and rc: tt-project/state/runs/6071/finish1594.log
  and .rc): `finish1594.sh <chain rc file>`. No device job, no model run. On a clean chain with `BYTES_EQUAL` in
  ROWS.txt it writes PROOF.txt (`finish1594.py proof`), posts the ROWS note, runs `ready1594.sh put` (READY on the
  box), posts the READY note, commits tt-project/t1594/READY, records `ttp obligation receipt o634` and writes the
  `done` hand-off to /home/smarton/fasth3/data/t1594/RESULT.json (`finish1594.py result`).
  Its exits: 0 done; 3 no chain rc after 3 h; 4 the chain failed (first error line and last 20 log lines are in its
  log); 5 bytes differ or no row; 6 proof or hand-off text failed; 7 READY not written; 8 READY written, the seconds
  row is to be taken again (1-minute host load over 16).
- The wait: `retry_when` = `ttp detach --check tt-project/state/runs/6071/finish1594.rc`, `on_pass_cmd` =
  tt-project/t1594/pass1594.sh (hands RESULT.json over as the task's result when the follower's log has FINISH_OK;
  else prints the follower's log tail and wakes a worker).
- Quad was told a third time at 02:12 EST (note 4c959d09eefb09c3): all 32 chips answer since 01:55 EST, the reset
  ask of 01:45 EST is dropped, FastH3 jobs run under the lock yyz2-d26u08, at most 600 s each.
- Next step by the follower's exit:
  - 0: nothing; pass1594.sh ends the task.
  - 4: read the first error line in finish1594.log, fix, restage once (`chain1594.sh` again, detached). A chip that
    does not answer: one note to Quad with the count, then stop; no reset from our side.
  - 5: report PSNR (the `PSNR_FRAMES` line of ROWS.txt) and the first stage that differs (noise, latent, frames,
    audio, in that order, from the rows' `equal_to_twin`); READY is then a judgment for the worker.
  - 8: take the seconds row again under a new label:
    `ttp occupancy yyz2-d26u08 --step test && ttp lock --timeout 1500 yyz2-d26u08 -- tt-project/t1594/chain1594.sh _job p2 570 flashon-d26r`,
    copy its record as the chain does, then `finish1594.py proof` with that record, `ready1594.sh put`,
    `finish1594.py result`, and hand off done.

## Run 6082 (02:20-02:45 EST 12-09): the proof clip does not match, the box is not repeatable

- The follower ended rc 5: ROWS.txt has `BYTES_DIFFER`. Proof job p1-071202 (label flashon-d26, tree ba296b215de6):
  call_s 15.078 at host load 12.2, 2.16 s a forward; noise sha equal to the twin; latent 90791a7cbb14a25e, frames
  e228d21ca36dd9e8, audio 836411cbc88fa5cc all differ from blx04's (latent 9e4ba95f7a2ecf18, frames 0b9816e082610250).
  PSNR of the frames: luma 26.94 dB, all planes 28.65 dB, first frame 47.51 dB, lowest 23.32 dB at frame 142.
- Not our tree or weights: blx04 job 366 (/home/smarton/fasth3/data/t1526/out/flashon-b21574) ran this request at the
  same commit ba296b215de6 and equals the twin; blx04 gives these bytes in 7+ jobs (231, 236, 264, 343, 348, 366,
  371, 373), warm-up clip and row clip alike (t1561/out/head10).
- The box is not repeatable: its four renders of this one request (jobs b2-070437 and p1-071202, warm-up and row
  clip each) have four different frame hashes (3a28bf1f, ca39b45d, d5918c63, e228d21c).
- Latent rows against blx04's (job 366's rows.npy; /tmp/t1594-lat.py through fasth3-cpu): correlation 0.988, rms of
  the difference 0.16 against 1.03; near zero in the first 3 and last 2 latent frames (the anchored ends), largest
  where the hedgehog moves (columns 22-31, frames 30-68). So: small numeric differences that the 6 forwards amplify,
  not gross corruption. The clip looks like a clip.
- Posted: the `ROWS:` note (02:33 EST), `ttp obligation progress o634`, and one note to Quad (queued as number 11 in
  the outbox; id d9a4e3759e3db017 when filed): the evidence above, no reset or repair from us, and the correction
  that note 492f901c49c11f4c's "00:58 EST" chip read did not happen.
- Diagnostic job (commit bb2238ca3ced: driver switch `T1594_DIAG=1`, task file diag.env): before the load, the same
  matmul+tanh chain on all 32 chips from one replicated input, 3 passes (a chip that computes wrong stands out);
  per clip, an 8-hex sha of every chip's copy of the prompt rows, the keyframe rows' sha, and every chip's shard of
  the video and audio rows after each forward. All in the clip's json as `diag`.
  Started detached in run 6082 as `diag1594` (tag in /home/smarton/fasth3/data/t1594/diag.tag, label flashon-d26x,
  budget 400 s, under `--lock yyz2-d26u08`); at 02:38 EST it still waits in the lock's queue behind ttproject's spilled
  post-landing checks (shared hold since 02:21 EST) and Quad task 15473.
  Read it with `tt-project/t1594/diag1594.py flashon-d26x` (plain ssh, no device): it prints the self-test's odd
  chips and `FIRST_DIFF:` (the first stage where the two clips of the job disagree, and on which chips).
- READY: not written. The box's build is at ba296b215de6. The coordinator's update of 02:18 EST asks for a rebuild at
  the ltx-rt tip a29b7b89691c (C++ change in the ring joint SDPA op) only after the proof clip is matched: it is
  not matched, so the rebuild is a follow-up. A Flash 15 s first+last job on this older build would set
  MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES=0.
- Next step: `ttp detach --check tt-project/state/runs/6082/diag1594.rc`; rc 0: run diag1594.py, add its lines to
  the hand-off and, if it names a chip, send Quad one note with the chip; rc 75 (lock busy or paused) or 7: send
  the job again once. Then hand off: not READY for picture comparisons, with the rows above.

### State at 02:40 EST 12-09 (run 6082, after its 3rd compaction): hand-off `waiting` on the diagnostic job

- Facts for the chat answer, all checked this run:
  - Weights on the box, sha256 equal to blx04's lists: Flash 9 files, 26 G, from Hugging Face (`SHA_OK flash: 9
    files`); base H3 45 files, 135 G, with the 62 G transformer (`SHA_OK base: 45 files`); adapters 2 files, 4 G,
    from blx04 (`minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors`,
    `minimax_h3_hyperflow_8step_v1.0.safetensors`; `SHA_OK adapters: 2 files equal blx04's list`).
  - Lane folder /home/smarton/fasth3-d26u08: about 271 G (models 164 G, caches 93 G, tree and build 8 G, uv cache
    4 G); 289 G free on the box's root disk at 02:32 EST. Build `BUILD_OK 1 _ttnn, 40 libs, 7.3G` at ba296b215de6.
  - Warm seconds: yyz2-d26u08 15.08 s a call at host load 12.2 (encoder 0.41, start-picture encode 0.16, denoise
    13.03 = 2.16 s a forward, decode 1.35); job b2's row clip 14.95 s at load 5.4. blx04: 15.42-15.43 s (jobs 348
    and 373, load 63-70), 17.0-17.2 s (jobs 366 and 371, load 40-45), 2.22 s a forward.
  - Latent compare, exact: correlation 0.988033, rms difference 0.1595 against rms 1.0326, max 5.75, 13% of the
    values exactly equal; 0 of 243 frames equal.
- The diagnostic job has not run yet: `diag1594` waits on the lock (held shared by ttproject's spilled checks, pid
  1222780 on blx04, since 02:21 EST; Quad task 15473 ahead of it).
- The hand-off text is in `tt-project/t1594/handoff1594.py` (`waiting` wrote run 6082's result.json; the wake runs
  `handoff1594.py done <reading file>` with its reading of the diagnostic lines). The wake first runs
  `tt-project/t1594/diagread1594.sh`: it writes the job's rc and diag1594.py's lines to
  /home/smarton/fasth3/data/t1594/DIAG.txt and prints them. The wait has no on_pass_cmd: run 6082's hand-off was
  sent back because diagpass1594.sh wrote no hand-off (an on_pass_cmd must record done itself); the lines need a
  worker's judgement, so run 6099 wrote the waiting hand-off again without one.
- The job was started as `ttp detach diag1594 --lock yyz2-d26u08 --idle-ok "waits on the yyz2-d26u08 lock" --
  tt-project/t1594/chain1594.sh _job x1-073331 400 flashon-d26x diag.env` (`--step` cannot go with `--lock`).
  To send it again: `tt-project/t1594/stage1594.sh small` and `stage1594.sh task tt-project/t1594/diag.env` are
  done already; use a new tag (x2-<HHMMSS>).
- Next step on the wake: `ttp detach --check tt-project/state/runs/6082/diag1594.rc` has passed, so read
  `tt-project/state/runs/6082/diag1594.rc`. 0: `python_env/bin/python tt-project/t1594/diag1594.py flashon-d26x`,
  write the reading to a file, one note to Quad only if a chip is named, final hand-off `done` (not
  READY). 75 or 7: send the job again once (same `ttp detach` line as in this run, a new tag) and wait again. 6:
  quote the first error line and the last 20 lines of the job's flash.log.

## Run 6119 (03:08 EST 12-09): the diagnostic job is read; the box is not READY; the wait for Quad's chip work

- Diagnostic job x1-073331 (03:04-03:07 EST, 133 s, rc 0, host load 8.1), read by `tt-project/t1594/diagread1594.sh`
  into /home/smarton/fasth3/data/t1594/DIAG.txt: two renders of one request in one process get the same noise, prompt
  rows and keyframe rows on all 32 chips, and the 32-chip self-test gives one sum in 3 passes. The first difference is
  in the video and audio rows after forward 1, on all 32 chips (the rows are copies of each other across the chips, so
  our diagnostic can name no chip). Frames, latent and audio of the two renders differ.
- Every render of ours on this box (b-jobs 01:55-02:12, proof job p1-071202 02:14-02:16, diagnostic 03:04-03:07 EST)
  ran after Quad's own glx_reset of 01:54 EST (Quad task 15476; coordinator update of 03:14 EST: no reset ask, no
  further question to Quad, queue on the lock). No re-render is owed for the before/after question.
- Other boxes: yyz2-d35u08 (task 1467) and yyz2-c21u08 (task 1593, job p1-072602, tree ba296b215de6) give the bytes
  of blx04 job 366; blx04 repeats its bytes in 8 jobs. So the tree and the request are fine; this box is the odd one.
- Build: this box's tree was compiled on the box (clang++-20 20.1.8, Release), blx04's build f1d42f712847 with the same
  compiler version, flags, OS (Ubuntu 22.04.5, glibc 2.35) and sfpi 7.95.0. A copied-build arm was not run (it needs
  a cold JIT compile of 10+ min under the lock and the facts above make the build an unlikely cause).
- The likely cause is on Quad's record: `ttp task Quad show 15473` names "bh-glx-803-d26u08 05:00.0 (tray 1 ASIC 5,
  NOC data fault)" and runs tray-test `run.sh --auto-workaround` (a vdd_min step for that chip) since 03:07 EST under
  the lock (detached job d26aw6, run 44864; ledger #8501, its vdd_min/Gen4 changes go in through bin/aw-ledger).
  Quad also formatted the spare NVMe and mounted it at /mnt/raid (ledger #8499, #8500); our lane stays on the root disk.
- Decision: no READY marker of any kind (tasks pick a lane by the file alone). No device job in this run: a render
  before Quad's workaround is in would repeat the six that differ.
- Hand-off: `waiting`. `retry_when` `tt-project/t1594/gate1594.sh` (read-only: passes once Quad task 15473 has ended
  or the ledger shows a vdd_min/Gen4 entry above #8501, and the lock is free). `on_pass_cmd`
  `tt-project/t1594/reproof1594.sh`: two plain proof jobs under one lock hold (labels flashon-d26r, flashon-d26s),
  each row clip set beside blx04 job 366. Both byte-equal: PROOF.txt, the READY marker (ready1594.sh put), the ROWS
  and READY notes, the receipt of o634, the done hand-off at $TTP_RESULT, exit 0. Anything else: exit non-zero, which
  wakes a worker with the rows in $D/REPROOF.txt to judge.
- After READY (coordinator's order): rebuild the box's tree at ltx-rt tip a29b7b89691c at nice 19 with a low job
  count (task 1588's tipstage1588.sh and tip1588.sh do this on yyz2-d30u08), then name the new build in READY.

## Run 6119, the wait (03:45 EST 12-09; this section wins over the wait text above)

State: set-up done, no READY. The proof clip's bytes differ from blx04's and six renders of the one request gave six
clips (all after Quad's own reset of 01:54 EST). Diagnostic job x1-073331 (`/home/smarton/fasth3/data/t1594/DIAG.txt`):
inputs and self-test equal, first difference in the video rows after forward 1 on 32 of 32 chips, no chip can be named.
Quad's task 15473 holds lock yyz2-d26u08 since 03:07 EST (chip 05:00.0, tray 1 ASIC 5, NOC data fault, tray test with
the automatic workaround). Coordinator, 03:14 EST: do not ask Quad again.

The hand-off is `waiting` with two model-free stages (D = /home/smarton/fasth3/data/t1594):
1. `retry_when` `tt-project/t1594/gate1594.sh`: exit 0 once the lock is free, occupancy allows a test and Quad's task
   15473 has ended or a ledger entry above 8501 names vdd_min or Gen4; after 09:32 EST 12-09 it passes anyway
   (`T1594_GATE_DEADLINE`). Its reads are in `D/gate.log`.
   `on_pass_cmd` `tt-project/t1594/reproof1594.sh jobs`: two proof jobs under one hold of the lock (labels flashon-d26r,
   flashon-d26s; a done label is skipped), rows in `D/REPROOF.txt`. Exit 10 box or lock busy, 11 under 32 chips,
   12 a job failed or did not fit the step's 600 s.
2. `retry_when` `tt-project/t1594/reproof1594.sh rows`, `on_pass_cmd` `tt-project/t1594/reproof1594.sh finish`: on
   `BYTES_EQUAL` it writes PROOF.txt, puts READY on the box (ready1594.sh put), commits `tt-project/t1594/READY`, posts
   the ROWS and READY notes, records o634's receipt and o639's progress, and writes the done hand-off
   (`handoff1594.py ready`). Exit 5 bytes differ, 6 a text failed, 7 the marker or its commit failed.

A woken worker reads the stage's `REPROOF_NO` line first:
- 10: hand off `waiting` again with the same stages (`handoff1594.py wait`).
- 11: one note to Quad with the chip count, then stop; no reset from our side.
- 12: read `D/chain/<tag>.log`; `ttp lock yyz2-d26u08 -- tt-project/t1594/reproof1594.sh _jobs $(date +%s)` runs what
  is left, then `reproof1594.sh jobs` writes the rows (done labels are skipped).
- 5: no READY. Report the rows. If Quad's task had not ended (the gate passed on its deadline), wait again: a later
  `DEADLINE` in gate1594.sh, new labels in `LABELS` of reproof1594.sh (done ones are skipped), `rm D/REPROOF.txt`.
- 6 or 7: the finish steps repeat safely: fix the cause, then `TTP_RESULT=<file> reproof1594.sh finish`.

After READY: rebuild the lane's tree at ltx-rt tip a29b7b89691c at nice 19 (follow-up in the done hand-off), then the
proof clip and a seconds row again. The finish texts were dry-run on fake equal rows (blx04's own records) in /tmp.

## Run 6153 (04:05-04:30 EST 12-09): proof again after Quad's 760 mV change, still wrong; wait on Quad

Done:
- The old gate passed about 04:05 EST (Quad's task 15473 done; change-ledger entry 8532: chip 05:00.0 stored vdd_min
  700 -> 760 mV at 03:07 EST, NOC data errors still there in Quad's same run).
- Proof clip twice under the lock (jobs r1-090707 04:07 EST and s1-090858 04:09 EST, 109 s each, lock released
  04:11 EST): frames 279226fdbc8171ba and f341ea00bbcfb34c, blx04's twin is 0b9816e082610250. BYTES_DIFFER, also
  between the two. 15.441 s at load 11.46 and 15.445 s at load 11.56 (record only). Rows: `D/REPROOF-0407.txt`
  (renamed from REPROOF.txt so the `rows` stage waits for a new file). Ten renders in five jobs so far (warm-up
  clips counted), ten different clips.
- Posted: the `FIRST: yyz2-d26u08 proof differs: ...` line; replies to Quad's notes dead56ae4a4aacaa (no record of
  ours names a chip) and c5e4cc9951efabe3 (still wrong after 760 mV; we hold no lock and start no job). Both queued
  behind the hourly limit (6637b2c4e826f0e0, 53f6efcc0bf7594b); they go out by themselves.
- No READY marker. No picture row and no seconds row of FastH3 from this box (coordinator updates 04:13 and
  04:15 EST; Quad's note: outputs unreliable until the chip work is done).

Changed tools:
- `gate1594.sh`: passes on a change-ledger entry for yyz2-d26u08 above the id in `D/gate.ledger` (8532 when the
  file is absent) that names the chip work, or at 09:32 EST 12-09 (epoch 1796826730, `T1594_GATE_DEADLINE`).
  `gate1594.sh free`: passes when the lock is free and no stream holds the box.
- `reproof1594.sh`: labels now flashon-d26t and flashon-d26u (`T1594_LABELS`).
- `wait1594.py wait | reproof | done` writes the hand-off (`handoff1594.py wait|done` now call it):
  - `wait`: waiting on `gate1594.sh`, light wake, no job starts by itself.
  - `reproof`: waiting on `gate1594.sh free`, then `reproof1594.sh jobs`, `rows`, `finish` (READY only when both
    row clips equal blx04's bytes).
  - `done`: lane set up and not READY, `cells_unrunnable` for ready, one `continue:` follow-up.

Exact next step (a light wake, the gate passed):
1. `tt-project/harness/bin/ttp machines change list --all yyz2-d26u08 | tail -n 6`, and any update in the prompt.
2. (a) Quad says its NOC tests pass on 05:00.0 (or the board is swapped and they pass):
   `python3 tt-project/t1594/wait1594.py reproof`.
   (b) Not that, before 09:32 EST: write the newest entry's id into `D/gate.ledger`, then
   `python3 tt-project/t1594/wait1594.py wait`.
   (c) After 09:32 EST with no pass: `python3 tt-project/t1594/wait1594.py done`.
3. Start no device job by hand, send Quad nothing, no per-chip job, no reset.
After READY only: rebuild the lane's tree at the ltx-rt tip (2b2e9aef9905 on 12-09 04:20 EST) at nice 19, low job
count; until then a Flash 15 s first+last job on the older build sets `MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES=0`.

## Run 6177 (04:43-04:50 EST 12-09): light wake, ledger entry 8544 is no pass; waiting again

- The gate passed on change-ledger entry 8544: Quad's run dir for its task 15490 (up to 4 `run.sh --auto-workaround`
  runs for chip 05:00.0). It names no result and does not say the NOC tests pass. No update in the prompt said so either.
- So case (b): `D/gate.ledger` now holds 8544 (the gate reads `waiting` again, exit 1), hand-off by
  `wait1594.py wait` with a short chat message (the long one went out at 04:30 EST). No device job, no note to Quad,
  no lock held.
- Exact next step: unchanged (section 'Run 6153', steps 1-3); the ledger id to read above is 8544.

## Run 6271 (12-09, 08:20-08:45 EST): DiT cache removed for task 1495's render, gate narrowed, deadline end made model-free

Woken by the coordinator's updates of 05:22, 08:20 and 08:32 EST.

- **Cache removed** (08:31 EST): `/home/smarton/fasth3-d26u08/cache/dit/minimax-h3` (90 G, six leaf folders) with
  `nice -n 19 ionice -c3 rm -rf`, FastH3's own files, no sudo; no FastH3 process on the box and nothing had it open.
  Root disk: 289 G free before, 378 G after. Machine change-ledger entry 8670 (undo: none, the next lane job rebuilds
  the cache). Why: task 1495's CPU render needs 300 G free. Quad's newest entry then was 8634 (auto-workaround kept:
  0000:c6:00.0 PCIe capped at Gen4): no pass for 05:00.0. Kept: `cache/jit` (4 G), models (164 G), tree, out/.
  At 08:38 EST `cpu1495/` already held 93 G and the disk had 285 G free.
- **Quad's state** (coordinator, 05:22 EST): chip 05:00.0 is not fixed. Quad's `run.sh --auto-workaround` series
  runs since 04:58 EST and takes the lock per run; it may raise vdd_min to 780 or 800 mV or go back to 700 mV and
  flag the chip for repair. A byte match of the proof clip during that series does not make the box READY. READY
  only after Quad's settled-state note or ledger entry says the chip passes, and then on a fresh proof clip matched
  twice against its twin. No job of ours while the series runs.
- **Gate** (`gate1594.sh`): passes only on an entry by Quad above the id in `D/gate.ledger` (8544) that names the chip
  work (05:00.0, vdd_min, NOC, tray 1, DIIM-915) and a result word (pass, fail, kept, roll, flag, repair, swap,
  replac, settled, error, clean), or at the deadline 1796826730 (09:32 EST 12-09). `gate1594.sh ids` prints the ids.
  Checked against the ledger: with last=8500 it finds 8532 (Quad's 760 mV entry), with 8532 or 8544 nothing
  (8634 names another chip).
- **Deadline end** (`end1594.sh`, the wait's `on_pass_cmd`): a result entry of Quad's: exit 3, the light wake reads it
  (next_step of the hand-off). Deadline over with none: `wait1594.py done $TTP_RESULT` and exit 0, so the task ends
  with the lane set up, not READY, and the `continue:` follow-up, with no model run. Tried with a temp result file:
  rc 4 before the deadline, rc 0 and a `done` hand-off with T1594_GATE_DEADLINE=1.
- **Cache rebuild** (`reproof1594.sh cache`, not run on the device yet): df rule first (free minus what the 90 G
  cache still needs must be 160 G or more, else `REPROOF_NO` and exit 13, no job), then build jobs of at most 570 s
  each under the lock, label `flashon-d26c` (`flashon-d26b` is done on the box and would be skipped), until
  `out/flashon-d26c/done`. `T1594_DRY=1` prints the df line only: 08:37 EST `288 G free, 1 G of cache there, about
  199 G free after the rebuild`. `reproof1594.sh jobs` now refuses (exit 13) while the cache is absent.
- `wait1594.py`: texts follow the above; new mode `escalate` (light wake to standard worker), optional second
  argument (the result file).

### Exact next step
- Wait: `gate1594.sh` (light), `on_pass_cmd` `end1594.sh`.
- Woken with end1594.sh rc 3 (a result entry of Quad's): read the entry.
  (a) Quad's settled state says chip 05:00.0 passes: `python3 tt-project/t1594/wait1594.py escalate`.
  (b) not that, before 09:32 EST: write the newest entry's id into `D/gate.ledger`, `wait1594.py wait`.
  (c) after 09:32 EST, no pass: `wait1594.py done`.
- After Quad's pass (standard worker, or the follow-up):
  1. `T1594_DRY=1 tt-project/t1594/reproof1594.sh cache`: the df rule. Exit 13: say so in the hand-off, start no job.
  2. `ttp detach cache1594 --idle-ok "waits on the yyz2-d26u08 lock" -- tt-project/t1594/reproof1594.sh cache`;
     hand off `waiting` on its rc file. First error line and the last 20 log lines are printed on a failure
     (`D/chain/c<i>-*.log`).
  3. `CACHE_OK`: `python3 tt-project/t1594/wait1594.py reproof` (two proof jobs, rows, READY only on two byte-equal
     clips: `reproof1594.sh finish`).

## Run 6279 (12-09, 08:48-09:00 EST): Quad's result read, task ended, follow-up waits on the repair
- Quad's change-ledger entry 8687 (its task 15490, read 08:50 EST): the automatic series stored vdd_min 760 -> 780 ->
  800 mV on chip 05:00.0 (tray 1 ASIC 5) in runs 1-3; none clean; Quad's state: rollback + REPAIR; 800 mV still stored
  at 08:45 EST. So the chip is not fixed and no voltage step is left; the fix is the repair of ticket DIIM-915.
- The lock yyz2-d26u08 read free at 08:51 EST; no job of ours ran or is queued; no ssh to the box in this run.
- `D/gate.ledger` is 8687. New mode `gate1594.sh fixed`: passes only on an entry of Quad's above that id that says
  the chip passes or its board was swapped (not on 'none clean' or a fail); no deadline. Tested: rc 1 now and with
  T1594_GATE_LEDGER=8544 (entry 8687 is no pass).
- Hand-off `done`, lane set up and not READY, cell `ready` unrunnable until the repair; the follow-up waits on
  `gate1594.sh fixed`, then steps 1-3 of 'Exact next step' above (df rule 160 G, cache rebuild, two proof clips).
