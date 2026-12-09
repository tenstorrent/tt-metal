# Task 1626 notes (attention-only HiFi4 on a first + last stream clip)

All times EST (America/Toronto). Task 1592's notes follow below, unchanged.

## Results (04:33 12-09, after the 5th compaction): steps 1 and 2 done, rows hold, step 3 ready to push

Device job a1-091904 on yyz2-d30u08 (one send, rc=0, ended 04:24:32), tree 2b2e9aef9905, task 1066's stream latent
`fl4-ctl-10s-c4-s42.lat.npy` (Mystic, case 4, seed 42, 10 s 1344x768, 243 frames), `H3_VAE_TILE_OVERLAP=32`.
Records: `/home/smarton/fasth3/data/t1626/d30u08/out/dec1626/` (`st-*.json`, `m10-*.json`, `arms.jsonl`).

- Fidelities of block 0: off = every op HiFi2 (its own); attn = sdpa, to_qkv, to_out HiFi4, ff1 and ff2 HiFi2.
- Bytes: stream off crc32 64f714c2 on all 9 decodes, attn 21f5892f on all 9 (repeats equal, the arms differ).
  Text clip (m10) off d85c31bf, attn 6d1f16c8. No program added in any block decode.
- Seconds per decode (wall, block of 4, first dropped, mean of 3; 1-minute host load):

  | block | s | load |
  |---|---|---|
  | st-off-a | 1.096 | 9.5 |
  | st-attn-a | 1.194 | 14.2-16.0 |
  | st-attn-b | 1.191 | 15.2-16.0 |
  | st-off-b | 1.097 | 15.2-17.0 |
  | m10-off-x | 1.100 | 15.9-17.0 |
  | m10-attn-x | 1.200 | 15.9-18.3 |

  Stream decode: off 1.097 s, attn 1.192 s, **+0.096 s** (pair a +0.098, pair b +0.093): inside the 0.15 s limit.
  Text clip pair +0.100 s: agrees with task 1592's +0.09-0.10 s. In the record's split `device` moves 0.519 to 0.527 s and
  `readback_join` 0.449 to 0.536 s (the readback waits on the device's queued work, so the add shows there).
- Rows (`rows1626.py`, frames 24-242; `/home/smarton/fasth3/private/mystic-ref/decode-1626/d30u08/rows/stream-clip.json`),
  off / attn:
  flicker fur 5.3934 / 5.3738, hose 5.7075 / 5.6903, leaves 2.9422 / 2.9312, bg 5.0963 / 5.0833 (all x 0.996-0.998);
  sharpness fur 218.29 / 215.80 (x 0.989), hose 126.32 / 125.89 (x 0.997); luma 99.763 / 99.723;
  last frame against the last picture: mean abs 9.172 / 9.194 (x 1.0024), PSNR 27.15 / 27.14 dB;
  step into the last frame 1.955 / 1.966 (the body's mean step 2.70 / 2.69: no jump at the join in either arm);
  first frame against the start picture: mean abs 10.34 / 10.28. attn against off: PSNR 41.8 dB mean, 41.2 min.
  Verdict: fine_fur, fine_hose, back_leaves, back_bg, luma, last_frame all true: **holds**.
  Stack video: `.../decode-1626/d30u08/diff/t1626-st-attn-stack.mp4` (98 MB), clips `.../clips/t1626-st-{off,attn}.mp4`.
- Land branch `ttp/t1626-land` (worktree `tt-project/worktrees/t1626-land`), base 2b2e9aef9905, head
  e6b750851e27 (a13bd8d408b1 the change, e6b750851e27 the reviewer's empty-switch test case). The changed test fails on
  the base (`assert [(None, False)] == [('attn', False)]`). `ttp checks --target origin/ltx-rt`: 4 checks passed on
  e6b750851e27. Opus review: pass on e6b750851e27, no finding left (`runs/6152/ponytail.json`).
- Next: `ttp push --detach` from the land worktree, `ttp note "landed: ..."`, `fasth3-gap-row vae-decode`, one note to
  sulphur, `ttp obligation receipt o569`, hand-off with `no_push` (the task branch holds notes and drivers only).

## State (04:17 12-09)
- Drivers in `tt-project/t1626/` (copies of task 1592's, changed): `drive_t1626.py` (condition rows, keyframe anchors
  and forwards per latent, so the stream latent decodes as its job does: full rows with 2016 condition rows,
  `_set_decode_tile_overlap(None, ("first","last"), 72, 48, 84, 4)`, fidelity through `_decoder_fidelity(anchors)`
  under `H3_VAE_DECODER_MM_FIDELITY=off|attn`), `job1626.sh` (honours the tree's BUILD file), `chain1626.sh <lane>`
  (occupancy check, `ttp lock yyz2-<lane>`, job of at most 570 s, resend on exit 7, copy of records and of
  `st-off.yuv`/`st-attn.yuv` with a crc32 check, then `rows1626.py`), `rows1626.py` (stream-clip rows and stack video).
  A stable copy runs from `/home/smarton/fasth3/data/t1626/drivers/`.
- Lane: yyz2-d30u08 (`/mnt/raid/smarton/fasth3-d30u08`), which already has `tree-2b2e9aef9905` (BUILD a29b7b89691c)
  and `in/t1592/m10.npy`. Staged by this task: `in/t1626/{drive_t1626.py,job1626.sh,st.npy}`, `tasks/t1626.env`.
- Latent: `/home/smarton/fasth3/data/t1066/out/8f79ff9811f4-b/fl4-ctl-10s-c4-s42.lat.npy` (sha256 ccac0a414b923dd6...,
  (74592, 96) float16 = 2016 condition rows + 72 x 1008; Mystic first + last, case 4, seed 42, 10 s, 4 forwards).
- Plan of the one job: `st:off:1,st:attn:1,st:off:4:a,st:attn:4:a,st:attn:4:b,st:off:4:b,m10:off:4:x,m10:attn:4:x`
  (untagged arms keep the yuv; blocks a and b give the seconds, first decode of each block dropped; the m10 pair is
  the same-job cross-check against task 1592's +0.09-0.10 s).

## State (04:24 12-09, after the 4th compaction)
- Chain `chain1626` (detached, pid 2147295; log and rc file `tt-project/state/runs/6152/chain1626.{log,rc}`) waits on
  the `yyz2-d30u08` lock (FastH3 task 1612 held it from 04:12). No device result yet.
- Step 3 is prepared, uncommitted at first, in the land worktree `tt-project/worktrees/t1626-land` (branch
  `ttp/t1626-land` from origin/ltx-rt 2b2e9aef9905): `policy.vae_decoder_own_fidelity` and its test deleted,
  `_decoder_fidelity()` takes no anchors (unset, empty or `attn` -> attention-only HiFi4; `off` -> each op's own; a
  fidelity name -> every matmul), `_warm_decode(latents)` decodes once, and
  `test_a_listed_job_asked_as_grid_points_decodes_at_32` expects `ATTENTION_HIFI4` for the first + last jobs.
  It is pushed only if the stream rows hold and attn adds at most 0.15 s to the stream decode; else it is deleted.
- Next: tests on the land branch (the changed test fails on base), code commit there; then read the chain's records
  (`/home/smarton/fasth3/data/t1626/d30u08/out/dec1626/*.json`, `chain/rows.log`,
  `/home/smarton/fasth3/private/mystic-ref/decode-1626/d30u08/rows/stream-clip.json`).

## Rows design, fixed before any measure was read
- Scene (gridded keyframes in `/home/smarton/fasth3/data/t1626/look/`): plant shelves left, hedgehog, hose reel,
  rabbit, window top right; no sign text. Windows (x0, y0, size): fur (336, 384, 192), hose (672, 384, 192),
  leaves (96, 384, 192), bg (816, 96, 192). Fine detail = fur, hose; background = leaves, bg.
- Verdict: fine-detail flicker attn <= off; background flicker attn <= off x 1.005; |luma difference| <= 0.5;
  last frame's mean abs difference to the last picture attn <= off x 1.005. Sharpness, frames 0/8/24/120/242 and the
  241-to-242 step are reported, not judged.
- Step 3 only if the verdict holds and attn adds at most 0.15 s to the stream decode.

## Next step
- Chain: `ttp detach chain1626 ... chain1626.sh d30u08`; results in `/home/smarton/fasth3/data/t1626/d30u08/out/dec1626/`
  (`*.json`, `chain/rows.log`), rows in `/home/smarton/fasth3/private/mystic-ref/decode-1626/d30u08/rows/stream-clip.json`,
  stack video `.../diff/t1626-st-attn-stack.mp4`.
- Then: read bytes, rows, seconds (with load); if they hold, land branch from origin/ltx-rt: `policy.vae_decoder_own_fidelity`
  (only `off` keeps each op's own), tests, `ttp checks --target origin/ltx-rt`, ponytail review, `ttp push`, landed note,
  `fasth3-gap-row vae-decode`, note to sulphur, `ttp obligation receipt o569`.

---

# Task 1592 notes (H3 VAE decoder: HiFi4 on the attention only)

All times EST (America/Toronto).

## Done
- 01:00 12-09: Update 1 (follow-up 16559): policy test checks `_warm_decode` directly. Landed on ltx-rt as 6277c21c0798.
- 01:20 12-09: Update 2 (follow-up 16599): one assert each for unset, off, one named fidelity, set-but-empty; the
  seconds out of policy.py's docstring. Landed on ltx-rt as c86b8d40dded (`ttp checks` 4 of 4, `ttp push`).
- 01:25 12-09: step 1, the opt-in value `H3_VAE_DECODER_MM_FIDELITY=attn` (HiFi4 on to_qkv, to_out and the SDPA; ff1
  and ff2 at their own): code commit 4d95a9387816 on the task branch, NOT landed (lands only with the rows, step 4).
  Tests: `bash tmp/pt.sh models/tt_dit/tests/models/minimax_h3/test_policy_minimax_h3.py` 182 passed;
  `bash tmp/ptb.sh models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py` 17 passed (ptb.sh = pt.sh against build
  /home/smarton/fasth3/data/builds/f1d42f712847; python_env's own _ttnn.so is older and fails 9 of that file on base
  too). On base code: the policy test fails at collection (ImportError ATTENTION_HIFI4), the block test with
  AttributeError ATTENTION_HIFI4 at test_minimax_h3_mm_fidelity.py:206.
- Commits need `SKIP=check-models-do-not-import-tests` (the hook trips on an LTX file this task must not touch).

## Order o634 (user msgs 4379, 4386) and the device route
- FastH3 device jobs go to the other boxes first; blx04 only when a job can run nowhere else and no user job waits.
- Read at 01:12 12-09: exabox bh_wan_machines has no usable node (all drained or allocated, 10 jobs pending); no yyz2
  lane has its READY marker yet (d30u08: task 1588 still builds leaves; c21u08: task 1593; d26u08: task 1594).
- So the decode job waits for `/mnt/raid/smarton/fasth3-d30u08/READY`. No blx04 job was submitted.

## Device job plan (step 2)
- Driver: `tt-project/t1592/drive_t1592.py` (from task 1549's drive_t1549b.py, branch
  ttp/t1549-land-hifi4-as-the-default-math-fidelity-, copies in tmp/ref1549/). Modes off / hifi4 / attn through the env
  key and `pipeline._decoder_fidelity`. NAMING: task 1549's mode `attn` was to_qkv + to_out only; here it is renamed
  `qkvout`, and `attn` = SDPA + to_qkv + to_out.
- Box-side job script: `tt-project/t1592/job1592.sh` (from tt-project/t1588/job1588.sh: same job.lock flock, same
  holders check, same env base, no chip write or reset), run as
  `ttp lock yyz2-d30u08 -- ssh -o BatchMode=yes yyz2-d30u08 /mnt/raid/smarton/fasth3-d30u08/bin/job1592.sh ...`,
  budget at most 570 s, never 1200.
- Latents to copy to the lane folder (in/t1592/): rule clip /home/smarton/fasth3/data/t1437/ref/mystic-s44/p2-latent-video.npy
  (32 latent frames), 10 s clip /home/smarton/fasth3/data/t1125/out/m025/m025-ex4i-10-f8-t-s44.lat.npy (72 frames).
  Task 1549 saved no first + last stream latent (st-s44.rows.npy is a start-picture clip).
- Rows: partialclip1549.py / post1549.py conventions (tt-project/t1546/post1546.py measures), through fasth3-cpu.
  Rule: text <= 0.4038, leaves <= 0.2568, sharp >= 162.69, luma >= 118.34; wall patch (480,256,192) <= served x 1.005;
  luma within 0.5. Task 1549's rows (blx04 job 341): served text 0.4205 wall 0.2422; all-HiFi4 0.3990 / 0.2487 (x1.0266);
  to_qkv+to_out 0.3999 / 0.2482 (x1.0247); SDPA 0.4071 / 0.2431 (x1.0038). The wall row already fails for all-HiFi4.
- yyz2 seconds are never set beside blx04's; record the 1-minute host load with each row (retake above 16).

## Next step
See the end of this file ("State now").

## State now (01:21 EST 12-09, after the 5th compaction)

- Landed on ltx-rt: 6277c21c0798 (follow-up 16559), c86b8d40dded (follow-up 16599).
- On the task branch, not landed: 4d95a9387816 (`attn` value, opt-in). It lands only with step 4.
- yyz2-d30u08 lane: no READY marker at 01:20 EST (DONE-base/build/check/flash/small/transformer/venv exist). exabox had
  no usable bh_wan_machines node at 01:12 EST. blx04: last resort only (order o634).
- Not written yet: `tt-project/t1592/drive_t1592.py` (from `tmp/ref1549/drive_t1549b.py`, decode only, modes off / hifi4 /
  attn through the env key, pipeline built as the lane's Flash driver does) and `tt-project/t1592/job1592.sh` (from
  `tt-project/t1588/job1588.sh`, same job.lock and holders check, plus `H3_VAE_TILE_OVERLAP=32`).
- Next step: write both, compile-check, commit as notes; when READY exists: read it, `ttp occupancy yyz2-d30u08 --step
  test`, stage tree 4d95a9387816 (`stage1588.sh tree`), driver, job script and the two latents under in/t1592/, run one
  job of at most 570 s under `ttp lock yyz2-d30u08 -- ssh ...` (detached), then rows with partialclip1549's measures.

## State now (01:30 EST 12-09, after the 6th compaction)
- Landed on origin/ltx-rt: 6277c21c0798, c86b8d40dded (the two test follow-ups). On the task branch, not landed: code
  4d95a9387816 (`H3_VAE_DECODER_MM_FIDELITY=attn`, opt-in), lands only with step 4 if the rule holds.
- Notes commit c6b3f2c7b9d2: `tt-project/t1592/drive_t1592.py` (decode-only driver; plan tokens `warmvae` or
  `latent:mode:n[:tag]`, modes off / hifi4 / attn by the key, qkvout / sdpa / ff hand-set) and
  `tt-project/t1592/job1592.sh` (box side, after job1588.sh; `run <tag> <budget 150..570> <label> <tasks file>`; needs
  the lane's READY, `in/t1592/{drive_t1592.py,ref.npy,m10.npy}`, a `tasks/<file>` with `T1592_PLAN=` and
  `T1592_TREE=tree-4d95a9387816`; exit 0 done, 7 send again (resumes), 75 busy, 6 failed).
- Lane yyz2-d30u08: no READY marker at 01:25 EST; task 1588's proof job ended rc 0 at 01:13 EST, its ready script
  (run 6038, ready1588) writes the marker once its chain's compare ends.
- Order o634 (user msg 4379): the decode job goes to the yyz2 lane, no blx04 job was submitted.
- Next: stage (no device): `tt-project/t1588/stage1588.sh tree 4d95a9387816`; rsync driver, job script and the two
  latents (t1437 `p2-latent-video.npy` -> `in/t1592/ref.npy`, t1125 `m025-ex4i-10-f8-t-s44.lat.npy` -> `in/t1592/m10.npy`)
  and `tasks/t1592.env`. When READY exists: `ttp occupancy yyz2-d30u08 --step test`, then
  `ttp detach dec1592 --idle-ok "waits on the yyz2-d30u08 lock" -- ttp lock yyz2-d30u08 -- ssh -o BatchMode=yes
  yyz2-d30u08 /mnt/raid/smarton/fasth3-d30u08/in/t1592/job1592.sh run <tag> 570 dec1592 t1592.env`.
  Plan: `warmvae,ref:off:1,ref:hifi4:1,ref:attn:1,m10:off:4:a,m10:hifi4:4:a,m10:attn:4:a,m10:attn:4:b,m10:hifi4:4:b,m10:off:4:b`.
  Then copy `out/dec1592/ref-*.yuv` and the json files back, rows by partialclip1549's conventions through fasth3-cpu.

## State now (01:37 EST 12-09, after the 7th compaction)
- Staged on yyz2-d30u08 (both detached jobs rc 0, remote sha256 prefixes equal the local ones): tree-4d95a9387816,
  in/t1592/{drive_t1592.py, job1592.sh, ref.npy, m10.npy}, tasks/t1592.env.
- tt-project/t1592/rows1592.py: rows + stack videos by task 1549's conventions, from a folder with ref-off.yuv,
  ref-hifi4.yuv, ref-attn.yuv. Not yet run on real arms.
- Next: when /mnt/raid/smarton/fasth3-d30u08/READY exists: `ttp occupancy yyz2-d30u08 --step test`, then
  `ttp detach dec1592 --idle-ok "waits on the yyz2-d30u08 lock" -- ttp lock yyz2-d30u08 -- ssh -o BatchMode=yes
  yyz2-d30u08 /mnt/raid/smarton/fasth3-d30u08/in/t1592/job1592.sh run a1 570 dec1592 t1592.env`
  (exit 7: send again with tag a2, a3...; exit 0: copy out/dec1592 back, run rows1592.py).

## State now (01:50 EST 12-09, after the 8th compaction): handed off `waiting` on the chain
- Detached chain `chain1592b` runs `tt-project/t1592/chain1592.sh` (head 147a4dbb9f69 has the version with the per-job
  progress reports; the first start `chain1592` was stopped by me while it only waited, its rc file reads 137).
  Log `tt-project/state/runs/6032/chain1592b.log`, rc file `.../runs/6032/chain1592b.rc`.
- What it does: waits for `yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/READY` (task 1588 writes it), sends the decode
  job (at most 570 s a send, up to 6 sends, under `ttp lock yyz2-d30u08`), copies the records and the rule clip's frames
  to `/home/smarton/fasth3/data/t1592/out/dec1592/`, runs rows1592.py into
  `/home/smarton/fasth3/private/mystic-ref/decode-1592/` (log `/home/smarton/fasth3/data/t1592/chain/rows.log`).
  Ends `CHAIN_DONE` (rc 0) or `CHAIN_FAIL`/`CHAIN_END with a failure` (rc 3, 5, 6, 7).
- Routes checked at 01:40 EST for order o634: no other yyz2 lane READY; exabox bh_wan_machines 6 of 8 nodes drained,
  2 allocated with others' jobs pending; no blx04 job submitted.
- Next step on the wake (the chain's rc file exists): read the chain log, the per-job logs in
  `/home/smarton/fasth3/data/t1592/chain/`, the arm jsons and rows.log. A failed job: quote its last 20 lines and first
  error line. Then the seconds table (three warm 10 s decodes per arm per block, the block's first dropped, host load
  beside each row, retake over 16; lane seconds never beside blx04's), crc32 against blx04's (ref served 02a7562c,
  all-HiFi4 d1e73dfa; m10 served d85c31bf, all-HiFi4 34c70de1), the gap / reconcile / ab-check lines, and step 4 only
  if the rule holds with the wall patch line and the 10 s decode adds at most 0.25 s. Else report the rows, change
  nothing (4d95a9387816 stays on the branch), `ttp obligation receipt o569`.

## State now (03:00 EST 12-09, run 6112): the three-arm job goes to yyz2-c21u08
- Spec updates of 02:36 and 02:50 EST: all three arms (attn, hifi4, off) in one job on the first READY lane, which is
  yyz2-c21u08 (READY since 02:38 EST, task 1593). Host load there was 42.6 at 02:57 EST and 31.8 at 03:00 EST (task 1542's CPU render), so
  its seconds rows are first reads: take them again on a lane at load <= 16 before a default lands. Picture rows
  (bytes) do not depend on load. d30u08 had no READY at 02:58 EST (load 5.9); d26u08 takes no rows.
- The old chain `chain1592b` (run 6032, d30u08 only) was stopped by me while it only waited (rc file 137).
- `tt-project/t1592/job1592.sh` and `chain1592.sh` now take the lane (commit 36538185b570):
  `chain1592.sh c21u08|d30u08`; data under `/home/smarton/fasth3/data/t1592/<lane>/{chain,out/dec1592}`, rows under
  `/home/smarton/fasth3/private/mystic-ref/decode-1592/<lane>/`.
- Staging on c21u08: `tmp/stage-c21.sh` (tree-4d95a9387816 by `tt-project/t1593/stage1593.sh tree`, in/t1592/,
  tasks/t1592.env), detached as `stage1592c` in run 6112.
- Chains (run 6112): `chain1592-c21u08` (rc `tt-project/state/runs/6112/chain1592-c21u08.rc`), and
  `chain1592-d30u08` for the retake at low load (waits for that lane's READY, up to 6 h).
- On the wake: as in the 01:50 section, per lane. Judge by the 02:36 update: the variant that keeps the HiFi4 landing's
  picture rows at the lowest seconds lands as one small commit with an off value (rule of message id 3135: a small
  first-pass miss does not hold the landing; numbers told, off key named). Task 1612 has the plain on/off pair.
- 03:00 EST: staged on c21u08 (stage1592c rc 0; sha256 prefixes ref 4a13ecb0e821, m10 b02876cda1aa equal local), all 15
  required paths present. Both chains started in run 6112; c21u08's read READY and waits on `ttp lock yyz2-c21u08`
  (held by task 1616, 4 waiting). d30u08's waits for READY. No decode job has run yet: no rows, no seconds.

## State at 03:40 EST 12-09 (run 6130): the c21u08 three-arm job is read (first read, load 39-47)

Job a1-080022 on yyz2-c21u08, tree 4d95a9387816, 03:24-03:27 EST, 177 s, rc 0. Records:
`/home/smarton/fasth3/data/t1592/c21u08/out/dec1592/`, rows `/home/smarton/fasth3/private/mystic-ref/decode-1592/c21u08/`.

10 s 1344x768 decode (m10), wall seconds, two blocks of 4 per arm, each block's first dropped, 0 programs added:

| arm | block a | block b | mean | over off | crc32 |
|---|---|---|---|---|---|
| off | 1.127 1.137 1.146 | 1.159 1.153 1.131 | 1.142 | - | d85c31bf (= blx04 served) |
| hifi4 | 1.553 1.547 1.549 | 1.542 1.552 1.546 | 1.548 | +0.41 | 34c70de1 (= blx04 all-HiFi4) |
| attn | 1.235 1.229 1.271 | 1.244 1.238 1.236 | 1.242 | +0.10 | 6d1f16c8 |

The added time sits in readback_join (the wait on the device; device not synced): off 0.55+0.40, hifi4 0.57+0.77,
attn 0.59+0.47 (device + readback_join). Host parts unchanged.

Rule clip (ref, 4 s), rows1592.py:

| arm | text | leaves | sharp | luma | wall | wall / served |
|---|---|---|---|---|---|---|
| off | 0.4205 | 0.2555 | 169.80 | 118.84 | 0.2422 | 1 |
| hifi4 | 0.3990 | 0.2515 | 167.23 | 118.65 | 0.2487 | 1.0266 |
| attn | 0.3924 | 0.2500 | 165.68 | 118.71 | 0.2496 | 1.0305 |

Task 1546's four rows hold for attn and hifi4, not for off. The wall patch is over served x 1.005 for both (hifi4
landed with it in task 1549); attn is 1.0036 x hifi4 there. ref crcs: off 02a7562c, hifi4 d1e73dfa (both = blx04),
attn d5e8b1e8.

Open: the retake at load <= 16 (chain1592-d30u08, pid 1098506, run 6112's folder; waits on `ttp lock yyz2-d30u08`,
held by Quad task 15399 since 01:13 EST). A default lands only after it (update of 02:50 EST).
Stream clip: task 1549 saved none; task 1066 has first + last Mystic 10 s latents
(`/home/smarton/fasth3/data/t1066/out/8f79ff9811f4-b/fl4-ctl-10s-c4-s42.lat.npy`, (74592, 96): 2016 condition rows first).

## State at 03:45 EST 12-09 (run 6130, after the 3rd compaction)

Land head prepared, not pushed: worktree `/home/smarton/fasth3/data/t1592/land`, branch `ttp/t1592-land`,
head c99085082f52 on origin/ltx-rt 77a54c85f2b5 (one commit, 7 files, +50/-28).
- `attn` value of H3_VAE_DECODER_MM_FIDELITY (to_qkv, to_out, SDPA at HiFi4; ff1/ff2 own).
- Unset key: the jobs that ran HiFi4 (all but first+last stream jobs) now run `attn`
  (`_decoder_fidelity` in pipeline_minimax_h3.py); `hifi4` and `off` kept.
- Fix of my own 4d95a9387816: the block no longer hands its build-time fidelity to the attention's
  constructor (the string `attn` raised TypeError in init_device_compute_kernel_config).
- CPU tests: 29 passed against build a29b7b89691c (unit mm_fidelity file, decode-order file, policy file);
  both new cases fail on the pre-fix / pre-default code. Log: state/runs/6130/out/clip-1.log.
- Commit made with SKIP=check-models-do-not-import-tests (models/tt_dit/tools/diffvae_bench.py:756, a line
  of 978935ae2fce, not mine). Any amend needs the same SKIP.
- Device proof so far is of tree 4d95a9387816 with the mode set after construction; building at `attn`
  is proved only on CPU.

Still to do on the land head: `ttp slop --diff`, `ttp checks --target origin/ltx-rt`, the independent
review (opus, tt-ponytail-review skill) on the exact head.

Quiet-lane retake (load <= 16, needed before the default lands): chain `chain1592-d30u08` (pid 1098506,
run 6112) waits in `ttp lock yyz2-d30u08` (Quad task 15399 holds it since 01:13 EST). rc file:
tt-project/state/runs/6112/chain1592-d30u08.rc. Expected attn crcs: m10 6d1f16c8, ref d5e8b1e8.
When in and it confirms (attn <= off + 0.25 s, below hifi4, rule rows hold): `ttp push --detach` from the
land worktree, `ttp note "landed: ..."`, `bin/fasth3-gap-row`, note to sulphur, `ttp obligation receipt o569`.

Stream clip: task 1549 saved no first+last latent. Task 1066's are at
/home/smarton/fasth3/data/t1066/out/8f79ff9811f4-b/fl4-ctl-10s-c4-s42.lat.npy ((74592, 96): 2016 condition
rows + 72x1008); the driver would need a per-latent condition-row count. First+last stream jobs stay `off`.

## State at 03:52 EST 12-09 (run 6130)

Coordinator update 03:45 EST: the retake at load <= 16 is no condition for the landing any more.
Retake on yyz2-d30u08 came in anyway (job a1-081550, tree 4d95a9387816, 03:48 EST, load 16-29), bytes and
rule rows identical to c21u08:
- 10 s decode (two blocks of 4, first dropped): off 1.100 s, hifi4 1.488 (+0.389), attn 1.188 (+0.088).
  readback_join (the wait on the device) 0.435 / 0.822 / 0.526; device 0.529 / 0.534 / 0.529; host parts same.
- 4 s rule clip single decodes: off 0.517 (20 programs compiled), hifi4 0.686, attn 0.551.
Land head now 2b2e9aef9905 (reviewer's three small points applied: the attention's constructor takes no
fidelity, the VAE comment names `attn`, the policy test asserts explicit `attn` for a stream job).
Review: opus, tt-ponytail-review, PASS on 2b2e9aef9905 (state/runs/6130/ponytail.json). CPU tests 210 passed.
Checks on 2b2e9aef9905 running (state/runs/6130/checks.out). Next: `ttp push --detach` from the land worktree,
`landed:` note, `fasth3-gap-row vae-decode 0.30 <sha> 1592`, note to sulphur, obligation receipt o569.

## Landed, 04:00 EST 12-09 (run 6130): the task is finished

- Landed on ltx-rt by `ttp push`: 2b2e9aef9905 (https://github.com/tenstorrent/tt-metal/commit/2b2e9aef9905), base 77a54c85f2b5.
  4 checks passed, independent review pass (state/runs/6130/ponytail.json), `landed:` note posted.
- Gap row `vae-decode` set to 0.07 s: task 1327's 0.18 s saved, less all-HiFi4's 0.41 s (task 1549, never entered),
  plus the 0.30 s that attention-only gives back.
- Note to sulphur queued (outbox number 12, id 5a1bd29144eb7da4). Obligation o569: receipt sent.
- Drivers copied to /home/smarton/fasth3/data/t1592/drivers/ for the follow-up.
- Left for a follow-up (`continue:` in result.json): rows and seconds on a first + last stream latent
  (/home/smarton/fasth3/data/t1066/out/8f79ff9811f4-b/fl4-ctl-10s-c4-s42.lat.npy, (74592, 96) float16 = 2016 condition
  rows + 72 x 1008; drive_t1592.py `rows_of` assumes 1008 condition rows), then the stream default if they hold.
- Nothing of mine runs on a lane; both chains ended (CHAIN_DONE 03:49:54 EST).
- 04:10 EST: hand-off check sent back the de-slop scan of the drivers; ddd82d15d53a renames `_np` and `say` and rewords
  five comment lines; the rest (magic numbers, two globals, one long function, all in tt-project/t1592) is answered in the
  hand-off. Coordinator update of 04:03 EST: no further note to sulphur; the device check of the landed head is the
  yyz2-d30u08 lane task's, so the follow-up holds only the stream clip.

## Landing route (04:45 EST 12-09, after the 6th compaction)

- Land head: `ttp/t1626-land` e6b750851e27 (base ltx-rt 2b2e9aef9905, 2 code commits, +21 lines). `ttp checks --target
  origin/ltx-rt`: 4 of 4 passed on it (run 6152 `checks.out`). Independent review: pass, no finding left (`ponytail.json`).
- `ttp push --detach` from the land worktree was refused: "task #1626's spec does not ask it to land on origin/ltx-rt"
  (the spec names `ttp push` mid-sentence; the guard reads only a line that starts with it, a `pr_branch:ltx-rt` label
  or an Update line). `ttp push --land --detach` was refused: "`--land` needs a passed review of this exact commit ...
  Commit, run `ttp checks` and hand off; the review lands the change". Nothing was pushed.
- 04:43 EST: `ttp note "missing-entry: task #1626 landing step ..."` sent (it wakes the coordinator). If an update
  allows the landing in this run: `ttp push --detach` from the worktree that has `ttp/t1626-land`, then the landed
  note, `bin/fasth3-gap-row` (the stream decode gains about 0.10 s, so the saved seconds are negative; check the row
  name first), one note to sulphur, `ttp obligation receipt o569`.
- Else (the harness's own route): `git worktree remove` of `worktrees/t1626-land`, check out `ttp/t1626-land` in
  `worktrees/t1626` (daemon.py `_external_change`: the worktree's `ttp/t1626-*` branch is the change the review
  takes), hand off `done` without `no_push`; the review lands e6b750851e27; the post-landing steps go in a follow-up.
  The notes stay on branch `ttp/t1626-continue-h3-vae-decoder-attention-only-h` (and a copy of NOTES.md in
  `/home/smarton/fasth3/data/t1626/NOTES.md`).

## Landed (04:45 EST 12-09)

- (Times in the section above run about 3 min fast: the missing-entry note went out at about 04:41 EST.)
- The coordinator's update of 04:42 EST allowed the landing. `ttp push --detach` from `ttp/t1626-land`: its 4 checks
  passed on yyz2-c31u02, pushed 2b2e9aef9905..e6b750851e27 to ltx-rt (marker
  `tt-project/state/pushes/t1626-20261209-094228-819589.json`). `git ls-remote origin ltx-rt` = e6b750851e27156b6c89be39e656ac9ce9fbc54c.
- Done after it: the `landed:` note; gap row `fasth3-gap-row vae-decode 0.07 e6b750851e27 1626` (root commit
  784cc5afb5f8; the table's clip is a start-picture clip that this landing does not change, so the row keeps task
  1592's 0.07 s; stream jobs go from 0.18 s to about 0.08 s saved); the note to sulphur (queued, id 50f6a577d820b3a3);
  `ttp obligation receipt o569`.
- Nothing is left. The land worktree `worktrees/t1626-land` is removed; this branch holds notes and drivers only
  (hand-off with `no_push`).

## The hand-off check's de-slop findings (04:55 EST 12-09): all stay, with the reason

The scan counted the drivers of `tt-project/t1626/` against task 1592's in `tt-project/t1592/` (both only on this
branch, which does not reach ltx-rt; the landed change is 21 lines in `models/` with none of these findings).
- `drive_t1626.py` is a copy of `drive_t1592.py` with the latent table changed (condition rows and keyframe anchors per
  latent). That is where the duplicate bodies and names, the magic numbers, the 4 globals and the 217-line test
  function come from. It stays as it is: it is the file the device job ran (same bytes as
  `/home/smarton/fasth3/data/t1626/drivers/`, one commit, made before the job), and the rows and seconds of this task
  come from it. A rewrite now would put a driver on record that never ran, and only another device job could prove it.
- It could not import task 1592's driver: that one reads `T1592_*` settings at import, and `set_fidelity`, `warmvae`
  and `warm` are closures inside its test function. Sharing them would have meant rewriting task 1592's record too.
- `crc`, `job`, `errs`, `holders` (shell) and `dt` (rows script) are local names in per-task scripts.
- The better build would have been one decode-job driver that takes its latent table from a file. I did not build it.
  The next decode job needs no new copy: `drive_t1626.py` takes any token-row latent by `T1626_STLAT` /
  `T1626_M10LAT` (file, frames, condition rows, anchors, forwards in `LATENTS`), task 1592's `m10` among them.
- No follow-up filed for the clean-up: it is no landing work.
