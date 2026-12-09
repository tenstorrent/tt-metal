# t1588: device lane on yyz2-d30u08 (bh-glx-803-d30u08)

Rules of this box (borrowed, Quad's): no reset, no power-cycle, no chip write, no sudo; only
/mnt/raid/smarton/fasth3-d30u08; device jobs only as `ttp lock yyz2-d30u08 -- <cmd>` (one lock for
Quad and us), 600 s at most each; builds and copies at nice 19; a chip that does not read: stop, note to Quad.

## Done
- 00:14 EST 12-09 state read: 32 chips on PCI, no holder of /dev/tenstorrent, 566 G RAM, /mnt/raid 21T free,
  lock free, occupancy free. Tools on the box: /usr/local/bin/uv, python3.10, rsync, git.
- Folder /mnt/raid/smarton/fasth3-d30u08 made (in bin models cache/{jit,dit/minimax-h3} tmp home out jobs),
  change ledger entry 8450 (its undo removes that folder; ends 2026-12-15). Never run that undo from a task:
  the hook treats it as the user's.

## Plan (step 2)
- No build on the box: copy blx04's build /home/smarton/fasth3/data/builds/f1d42f712847 (its ttnn and
  tt_metal equal the tip ba296b215de6: `git -C $B0 diff --quiet ba296b215de6 -- ttnn tt_metal`), without
  .git .cpmcache models tests docs tech_reports tt-train, build_Release only lib -> $T/build-f1d42f712847.
- Python tree of the tip: git archive ba296b215de6 models tests tt_py_test_utils_common conftest.py pytest.ini
  -> $T/tree-ba296b215de6 (+ COMMIT).
- venv on the box: uv venv --python /usr/bin/python3.10; uv pip install --no-deps -r t1452/req1452.txt
  (CPU torch index); import check t1452/imp1452.py with TT_VISIBLE_DEVICES= expecting IMPORT_OK.
- Weights from blx04 (sha256 lists there): flash/fl2va_bf16 26 G (SHA256SUMS.fl2va_bf16), then
  ~/models/minimax-h3 {text_encoder 63 G, vae 9.8 G, audio_vae, processor, tokenizer, schedulers, index files,
  transformer 62 G}, ~/models/lightx2v-h3-turbo/{minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16 1.3 G,
  minimax_h3_hyperflow_8step_v1.0 2.7 G}.
- dit cache leaves from /home/smarton/fasth3/data/t1444/dit_cache/minimax-h3 (rsync -L, three are symlinks to
  sulphur's): flash leaf 36 G, text_encoder 47 G, vae_decoder 4.6 G, audio_decoder 0.5 G, vae_encoder 0.2 G,
  then hyperflow 63 G and lightx2v 63 G leaves.
- Proof clip: driver t1526/drive_flash1526.py, cases t1526/cases1526.json, frames t1444/frames/ex4-{first,last}.png,
  env of t1574/run1574.sh label flashon*, plan wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44.
- blx04 twin: /home/smarton/fasth3/data/t1526/out/flashon-b1574/flashon-b1574-ex4s-n243-f6-e-s44.json
  (job 343, tree 14036f3c9c2f): latent_sha256 9e4ba95f7a2ecf18..., frames_sha256 0b9816e082610250...,
  noise video 66c38c4a09d8..., audio 71125d391cae.... No blx04 Flash clip on ba296b215de6 itself.

## State (00:55 EST 12-09) — replaces the earlier "Results so far" and "Next step"
Scripts (all committed; last a0d7111efb44), the only box-specific values in them are the box name, the folder
and the hostname guard, so tasks 1593 (yyz2-c21u08) and 1594 (yyz2-d26u08) copy them and change those three:
- stage1588.sh (blx04 side) `small | build | tree <commit> | weights | more`
- box1588.sh (box side, CPU only) `venv | check | fetch flash|base|transformer | sha <list> <folder> <marker> [base|transformer|regex]`
- job1588.sh (box side) one device job as a direct run, 150..570 s; the caller holds `ttp lock yyz2-d30u08`
- drive_flash1588.py = t1526's driver + the resumable leaf writer (switch T1588_BUILD=1, from tasks/build.env)
- chain1588.sh (blx04 side, detached) markers -> import check -> build jobs (label flashon-d30b) -> proof job
  (label flashon-d30) -> /home/smarton/fasth3/data/t1588/ROWS.txt
- LIST.txt: what is staged, from where, checked how.

What was learned:
- blx04 -> box by rsync: 3.8 MB/s. Hugging Face -> box: 26 G in under 30 s, 73 G in about 2 min. So weights are
  fetched on the box from public Hugging Face with no token and checked against blx04's sha256 lists.
- `hf download` on the box ends a complete download with rc 1 ("click.exceptions.Exit: 0"): its exit code is not
  the judge, the sha256 check is.
- A regex with brackets does not survive the ssh command line: `sha` takes the list part by name (base, transformer).
- chain bug fixed in a0d7111efb44: the env file landed in the plan's place for build jobs.
- The cache leaves are not copied (88 G at 3.8 MB/s): built on the box inside the <=570 s jobs (exit 7 = stopped on
  time, the chain sends the job again, at most 14).

On the box at 00:55 EST: DONE-small DONE-venv DONE-flash (SHA_OK flash: 9 files equal blx04's list) DONE-build
(2.8 G, 10,984 files); models/minimax-h3 73 G fetched, its sha check runs in detached `weights1588c`
(then the base transformer 62 G from Hugging Face and the two adapters 4 G from blx04, about 18 min).
Ledger entry 8450 covers the folder until 2026-12-15.

Coordinator updates (they win over the spec):
- 00:37 EST: READY marker is the file /mnt/raid/smarton/fasth3-d30u08/READY (commit, weights list, exact command
  line); post `READY: yyz2-d30u08` with the same text. After the proof clip: `WEIGHTS: hyperflow-8step, lightx2v on
  yyz2-d30u08` once the transformer and adapters are checked; READY does not wait for it. ROWS says whether the
  bytes match blx04's. No blx04 twin job unless no clip on record serves.
- 00:47 EST: no CPU reference render on this box; the 1-minute host load beside every seconds row, the row taken
  again if the load was over 16; scripts stay committed for tasks 1593 and 1594.

Detached jobs of run 6014: `chain1588` (rc file tt-project/state/runs/6014/chain1588.rc, log chain1588.log, per-job
logs /home/smarton/fasth3/data/t1588/chain/*.log), `weights1588c` (rc file weights1588c.rc).
Obligation o634: progress recorded 00:47 EST; the chain reports each job (`ttp progress report result --key d30-<tag>`).

## State (01:00 EST 12-09)
- 00:58 EST: set-up markers 6 of 6 (import check of the copied build passed on the box: DONE-check; SHA_OK base:
  45 files equal blx04's list). Sizes read on the box: tree 256 M, venv 3.0 G, build 2.7 G, models/flash 26 G,
  models/minimax-h3 base parts 73 G.
- 00:58 EST: first device job on the box, b1-055813 (label flashon-d30b, leaf build), under the shared lock; it was
  converting weights to the device at 00:59 EST. The lock is shared with Quad's and ttproject's short runs: jobs wait
  their turn (the chain retries a 75 every 5 min).
- Twin: blx04 has the clip ex4s-n243-f6-e-s44 as Flash as served on four trees (f2edeb8e48a6 job 236, 4c8f8bd1563f
  job 231, f56c19aae289 job 264, 14036f3c9c2f job 343), all with latent_sha256 9e4ba95f7a2ecf18 and frames_sha256
  0b9816e08261...; none on ba296b215de6. The chain compares against job 343. No blx04 twin job is planned.
- The Flash rule (picture rows when bytes differ): tt-project/t1584/NOTES.md line 52 on, correction at line 143; rows
  by adapting tt-project/t1526/qual1526.sh, through fasth3-cpu (never on the box: it takes no CPU reference work).
- Detached follower `ready1588` (tt-project/t1588/ready1588.sh, rc file tt-project/state/runs/6014/ready1588.rc): waits
  for chain1588.rc. Chain rc 0 and ROWS.txt ending BYTES_EQUAL: it fills READY.tmpl with the proof row (seconds only
  when the record's host.load1 is 16 or under), writes /home/smarton/fasth3/data/t1588/READY and
  /mnt/raid/smarton/fasth3-d30u08/READY and posts the READY note; prints READY_OK. Anything else: READY_NO and a
  non-zero rc (4 chain failed, 5 bytes differ, 7 the file did not reach the box) for a worker to judge.

- 01:00 EST: job b1 built the Flash transformer leaf (36 G) in 122 s and went on to the text encoder (50.3 GB cold
  load); the transformer fetch ended (135 G in models/minimax-h3), its sha check and the adapters copy follow in
  `weights1588c`.
- The draft of the chat answer is the `message` of tt-project/state/runs/6014/result.json (read it, write the new one
  in the new run's folder): bring its lines on the proof clip, READY, the transformer and adapters and the cache jobs
  up to date.
- 01:04 EST: `SHA_OK transformer: 16 files equal blx04's list` (weights1588c.log); the two adapters (4 G from blx04,
  about 18 min) are copying. An rc file of `ttp detach` holds the bare exit code (build1588.rc reads `2`), as the
  follower expects. Job b1 ends by itself by 01:07 EST; the chain sends b2 and so on.

## State (01:15 EST 12-09, run 6038)
- The chain of run 6014 ended rc=4: job b1-055813 (label flashon-d30b, 493 s) built all six Flash leaves
  (transformer 36 G, text encoder 47 G, VAE decoder 4.6 G, vision tower 1.3 G, audio decoder 0.5 G, VAE encoder 0.2 G;
  "loaded in 288.871 s") and failed at warm-up. First error line of /home/smarton/fasth3/data/t1588/chain/b1-055813.log:
  `TT_THROW: Kernel file models/tt_dit/layers/kernels/aa_snake_reader.cpp doesn't exist in any of the searched paths!`
  Cause: the build copy on the box has no models/, and the job's cwd is $T/out.
- Fix: `TT_METAL_KERNEL_PATH=$W` in job1588.sh's env (commit 9a8345eecfd5), staged with `stage1588.sh small`.
  job1593.sh and job1594.sh (other tasks' copies) need the same line: told by note at 01:12 EST, not edited by this task.
- Chain and follower restarted in run 6038: rc files tt-project/state/runs/6038/chain1588.rc and ready1588.rc, logs beside
  them. Job b1-061004 started 01:10:38 EST (label flashon-d30b, leaves on disk, warm + clip); the proof job p1 follows.
- weights1588c (the two adapters, 4 G by rsync) still runs in run 6014: tt-project/state/runs/6014/weights1588c.rc.
- Coordinator 01:10 EST: READY text names the lane's first job (task 1574's Flash 10 s lengths): line added to READY.tmpl.
- Order o634 addition of 01:10 EST (user msg #4386, f201 and ltxserver): does not touch this lane; nothing changed for it.

## State (03:20 EST 12-09, run 6118) — replaces the earlier "Next step"
- READY is written (03:14 EST): /mnt/raid/smarton/fasth3-d30u08/READY on the box = /home/smarton/fasth3/data/t1588/READY
  = tt-project/t1588/READY (sha256 6a87a611d0cda320...). Notes READY, ROWS, WEIGHTS and the update ack posted 03:15 EST;
  o634 receipt filed.
- Proof: the build-label job b1-061004 (01:10-01:13 EST, rc 0, every leaf read from disk) rendered the proof request;
  its clip is byte-equal to blx04's twin (job 343, tree 14036f3c9c2f) in noise, latent, frames and audio. Rows:
  /home/smarton/fasth3/data/t1588/ROWS-b1.txt (call_s 15.251 at load1 10.27: this box's own row, never beside blx04's).
- Why the chain's own proof job p1-061357 (label flashon-d30, no leaf-writer switch) has not run: the chain (alive,
  pid 3333868) waits since 01:13:57 EST at lock yyz2-d30u08, held since 01:13 EST by Quad task #15399 (run 44802,
  detached job b2chain7, one long `yyz2-landing-smoke --run d30u08 ... offline`). One note to Quad asks when it yields
  (0bbb812f656b3535). Nothing preempted, nothing gone around.
- When p1 ends, the follower `ready1588` (run 6038; gives up 4 h after its start, about 05:13 EST, rc 3) writes READY
  again from READY.tmpl with p1's row and posts the READY note again.
- Tip (ltx-rt b3c81d4fdda5, build key a29b7b89691c, C++ change in the ring joint SDPA op): `tipstage1588`
  (run 6118, detached) copies blx04's finished build /home/smarton/fasth3/data/builds/a29b7b89691c (read only) to
  build-a29b7b89691c on the box, the tree to tree-b3c81d4fdda5 (its BUILD file names the key), runs the CPU import check
  (DONE-check-a29b7b89691c) and writes tasks/tip-a29b7b89691c.env. job1588.sh, box1588.sh and stage1588.sh know a tree's
  own build since this run (a tree with a BUILD file uses build-<key> and needs DONE-check-<key>).
- `tip1588` (run 6118, detached): waits for tipstage rc 0 and for the chain's rc file, then sends the proof request with
  tasks/tip-a29b7b89691c.env (label flashon-d30t, tags t<i>-<hhmmss>, at most 8 jobs of 570 s, each its own lock) and
  writes /home/smarton/fasth3/data/t1588/ROWS-tip.txt. Last log line: `TIP: BYTES_EQUAL ...` (rc 0) or `TIP_NO: ...`
  (rc 3 staging, 4 chain not ended after 8 h, 5 a job failed, 6 no record, 7 bytes differ, 90 occupancy check).
- Write area of this task: tt-project/t1588, /home/smarton/fasth3/data/t1588, /mnt/raid/smarton/fasth3-d30u08 on the
  box, /tmp/t1588-*, the run folders. Nothing under /home/smarton/fasth3/data/builds/ was changed (rsync source and
  `git diff --quiet` only).

## State (04:05 EST 12-09, run 6148): finished
- Chain of run 6038 ended rc 0 at 03:46 EST: proof job p1-061357 (label flashon-d30, no leaf-writer switch) is
  byte-equal to blx04 job 343, as b1-061004 was. Follower ready1588 rc 0 (READY rewritten 03:46 EST).
- Tip: tipstage1588 rc 0 (03:30 EST), tip1588 rc 0 (03:58 EST): job t1-084652 on tree-b3c81d4fdda5 with
  build-a29b7b89691c is byte-equal to blx04 job 343. ltx-rt tip at 03:59 EST is 2b2e9aef9905, build key still
  a29b7b89691c (`fasth3-build --key`), so the box's build covers it; a task stages its head with
  `stage1588.sh tree <commit> a29b7b89691c`.
- Seconds from the jobs' own logs (no speed measurement): b1 15.251 s a call at load1 10.3 (the one valid row);
  p1 15.296 s at 22.5 and t1 15.505 s at 24.8 are over 16, so no seconds rows. Not taken again: the lane was busy
  with tasks 1620, 1612 and 1592 and the host load was 20 at 04:00 EST. A seconds row on the tip build at a load of
  16 or less is not known.
- READY final: sha256 52dd4c3d14c4c13f, the same file on the box, in /home/smarton/fasth3/data/t1588/READY and in
  tt-project/t1588/READY; READY.tmpl has the same tip paragraph. Notes ROWS, TIP and READY posted 04:02 EST.
- The lane is in use: out/fl1620f0, out/t1612-flash, out/dec1592 on the box; job1620.sh ran there at 03:58 EST.
- Ledger: change #8450 (folder, undo `ssh yyz2-d30u08 rm -rf /mnt/raid/smarton/fasth3-d30u08`, ends 2026-12-15).
- Nothing of this task runs any more (every rc file of runs 6014, 6038, 6118 is written).

## Run 6151 (2026-12-09 from 04:05 EST): device check of ltx-rt 2b2e9aef9905 (coordinator's updates of 04:03 and 04:15 EST)

- Asked: in one job under the lane lock, at most 600 s: (a) the proof request (Flash 10 s first + last, seed 44) on the
  tip tree, bytes against blx04 job 343, and which decoder path it takes; (b) the Flash 10 s text clip 1344x768, seed
  44, as served, twice warm, with the split (forwards, decode, rest) and the host load; the text row set beside task
  1612's rows on tree a29b7b89691c on this box (14.16 / 14.26 s, decode 1.75 s; fidelity off 13.69 / 13.84 s, 1.27 s).
- No new build: `fasth3-build --key 2b2e9aef9905` is a29b7b89691c, already on the box. Staged tree-2b2e9aef9905 with
  `stage1588.sh tree 2b2e9aef9905 a29b7b89691c`, `box1588.sh check` gave IMPORT_OK, env file tasks/tip-2b2e9aef9905.env
  (T1588_BUILD=1, T1588_TREE=tree-2b2e9aef9905).
- Driver (drive_flash1588.py, in/drive_flash.py on the box, sha256 0925f99a5fef802f): a token may end `-r2`..`-r9` (the
  same request again under its own name) and each record has `decoder_fidelity` (null: each op's own, the first +
  last path; `attn`: HiFi4 on the decoder's attention only). No earlier token's clip changes.
- By the code at the tip (`MiniMaxH3Pipeline._decoder_fidelity`): with H3_VAE_DECODER_MM_FIDELITY unset a first + last
  request keeps each op's own fidelity (so its bytes should not move); every other request decodes at `attn`.
- Chain: `tt-project/t1588/tip2b1588.sh 2b2e9aef9905`, detached in run 6151 as tip2b1588 (pid 1857349), log and rc
  `tt-project/state/runs/6151/tip2b1588.{log,rc}`; label flashon-d30v, plan
  `wex4s-n243-f6-e-s44,ex4s-n243-f6-e-s44,wmos-n243-f6-t-s44,mos-n243-f6-t-s44,mos-n243-f6-t-s44-r2`. Rows:
  `/home/smarton/fasth3/data/t1588/ROWS-tip2b.txt` (rows2b1588.py; last line `ROWS tip 2b2e9aef9905: ...`). Text rows at
  a load over 16 are taken again in a new job, at most two more times. rc 0: bytes equal and two text rows count;
  7: bytes differ; 9: no two rows at a load of 16 or less; 5, 6, 8, 90: a `FIRST: tip 2b2e9aef9905 fails:` line.
- Next step once the rc file exists: read the log's last lines and ROWS-tip2b.txt, write the reconcile line (per-step
  x 6 + stages = whole call, residue named) and the gap line (13.54 s for Flash 10 s text, 8.0 s for the 10 s stream
  clip; open cuts from /home/smarton/fasth3/private/flash-cuts/FLASH-CUTS-1606.txt; this box's seconds are never set
  beside blx04's), bring READY's tip paragraph (all three copies) up to date, tp-commit, hand off done.

## Run 6162 (2026-12-09 04:22 EST): tip 2b2e9aef9905 device check ended, finished
- Chain tip2b1588 rc 0 (04:21 EST), one job v1-091632 (04:16-04:21 EST) on tree-2b2e9aef9905 with build-a29b7b89691c.
  Rows: /home/smarton/fasth3/data/t1588/ROWS-tip2b.txt; records /home/smarton/fasth3/data/t1588/out/flashon-d30v/.
- (a) Proof request (Flash 10 s first + last, seed 44): noise, latent 9e4ba95f7a2ecf18, frames 0b9816e082610250 and audio
  b0a8bb3af139fae6 equal to blx04 job 343. Decoder path: each op's own (`decoder_fidelity` null), as the code says.
  Call 15.494 = 6 x 2.239 + decode 1.284 + rest 0.776 (encode 0.397, set-up 0.080, audio 0.058, other 0.241), load 8.9.
- (b) Flash 10 s text 1344x768 seed 44, as served, warm, twice (decoder path `attn`, rung 73728):
  14.275 = 6 x 2.062 + decode 1.401 + rest 0.503 (encode 0.194, set-up 0.164, audio 0.057, other 0.088), load 6.7;
  14.019 = 6 x 2.060 + decode 1.389 + rest 0.271 (encode 0.003, set-up 0.138, audio 0.057, other 0.073), load 6.3.
  Both clips have the same latent (73e4c51f503360d3) and frames (c126f1c4565da800). Reconcile residue: under 0.001 s
  (rest is the call minus forwards and decode; `other` 0.07-0.09 s is the part with no name).
- Beside task 1612's row on tree a29b7b89691c on this box (job 1612f1-083830, load 14-28): 14.21 = 6 x 2.04 + decode 1.75
  + rest 0.22. Decode 1.75 -> 1.40 s (-0.35 s; fidelity off 1.27 s). The call moved only 14.21 -> 14.15 (mean) / 14.02
  (encode reused): this job's forwards read 0.02 s each higher (+0.12 s) and its first call paid a 0.19 s encode. Two
  jobs, not one A/B job: the decode difference is the finding, the call difference is inside job-to-job spread.
- Gap: 10 s text 14.15 s against 13.54 s = +0.61 s (+0.48 s with the encode reused); 10 s first + last 15.49 s against
  8.0 s = +7.5 s. Open cuts: FLASH-CUTS-1606.txt rows 2, 3, 4, 10, 11, 12, 14 (row 8 is this landing, row 9 landed).
- READY: tip sentence added in all three copies (box, data/t1588, tt-project/t1588), sha256 a05b63db7e7b6aee;
  READY.tmpl has it too. Box at 04:30 EST: load 4.65, 20 T free under /mnt/raid, no job of this task running.
- Nothing left to do in this task. Nothing under /home/smarton/fasth3/data/builds/ was changed.
