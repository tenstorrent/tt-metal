# Task 1812: H3 decode and host bundle, byte-equal

Run 7133 started 18:22 PST 12-13. Branch ttp/t1812-..., base origin/ltx-rt e0173af8d3b3.

## Records read (step 1 done)
- New, never built: frame skip (6 of 28 frames a chunk: [0:3] and [20:23]) before colour conversion and read-back;
  keyframe-encode keep for a repeated picture; prompt encode beside the picture encode (no design on record:
  estimate 0.385 new against 0.021 cached).
- Already on ltx-rt: host tail (task 903 buffer reuse, landed via 957).
- Kernel work not built by 913: head split folded into q/k/v matmul, LayerNorm on the full grid (C++ + tree build).
- Closed, not redone: matmul blocking, overlap 32, LoFi, other stitch modes, audio beside video, 2/4 units a chip,
  traced decode, distilled decoder.
- Notes sent: FIRST decode bundle, DUE decode bundle 20:30 PST.

## Design
a. Keyframe keep: pipeline `__call__` around `rows = self._encode_keyframes(self._vae, keyframes + small)`;
   key = sha256 of each fitted picture (as prompt_reuse_key); bounded dict like `_prompt_reuse`.
b. Frame skip: `_read_canvas_yuv(rows_partitioned=True)`: keep frames [3:20] + [23:28] on device; host split
   `split_clip(clip, chunk_num_frames - frame_pre_padding, 0, token_drop)`.
c. Fold: drop the outer float32 `ttnn.clamp` (fast_device_to_host_yuv clips again on bf16).
d. Prompt overlap: both encoders are device jobs on the same chips; only host work can overlap. Time first.

## Device kit
- Box yyz2-c21u08, lane folder /mnt/raid/smarton/fasth3-c21u08; task 1801 kit copied to scratch/kit1801/
  (job1801.sh, drive1801.py, cases1801.json, env file: T1593_TREE=tree-e0173af8d3b3, T1700_BUILD=a29b7b89691c).
- My box folder: /mnt/raid/smarton/fasth3-c21u08/t1812/ (not made yet).
- Job: `ttp lock yyz2-c21u08 -- ssh ... job1812.sh ...`, detached, at most 600 s (body 570).

## Next step
Code a, then b+c with CPU tests that fail on base; write driver (before arm = base vae module swapped in) and job
script in tt-project/t1812/; stage tree; one device job; push what passes.

## State 18:43 PST 12-13 (after 4 compactions)

Done: records read (FIRST note), DUE note (20:30 PST), order 5555 acked (changes nothing for 1812), kit of task 1801
copied read-only to scratch/kit1801/ (job1801.sh, drive1801.py, cases1801.json, served env file).

Decisions:
- Keyframe keep: pipeline `_keyframe_reuse` dict beside `_prompt_reuse` (line ~1094), `_encode_request_keyframes`
  keyed on `prompt_reuse_key("", "", keyframes)[2:]` (ordered per-picture sha256), kept 4, off key
  `MINIMAX_H3_KEYFRAME_REUSE=0` (prompt reuse's convention). Call site line ~2988 (`keyframes + small`).
  `scale_noise` and `hold_first_keyframe` are not in-place, so kept rows are safe.
- Frame skip: keyword plumbed `_decode` -> `_decode_clips_device_stitched` -> strip path -> `readback` ->
  `_read_canvas_yuv` (rows_partitioned branch): slices [3:20] and [23:28] on dim 2 + concat; host split
  `split_clip(clip, chunk_num_frames - frame_pre_padding, 0, token_drop)`. Default keeps all 28 frames (device tests
  call `_decode_clips_device_stitched` directly). No env key (the VAE file reads none).
- Clamp fold: drop the float32 `ttnn.clamp` before the typecast in the rows_partitioned branch;
  `fast_device_to_host_yuv` clips again on bf16 (yuv_d2h.py:106). Prove by sha256 on device.
- Prompt overlap (row 10): prompt encode and keyframe encode are both device waves on the same chips; no byte-equal
  overlap to build. Measure the dispatch/wait split in the job and report.
- Kernel-level fold (head split into q/k/v matmul): C++ kernel + tree build, not in this run: `continue:` follow-up.
- Device A/B: one process, same latents, "before" = base vae_minimax_h3.py of tree-e0173af8d3b3 loaded under another
  module name and `vae.__class__` swapped; arms as blocks, first two decodes dropped; sha256 of frames and mp4.

Next: code (a) keyframe keep + test, (b) frame skip + clamp fold + test; then tt-project/t1812/drive1812.py and
job1812.sh from the 1801 recipe; box folder /mnt/raid/smarton/fasth3-c21u08/t1812/; one detached job under
`ttp lock yyz2-c21u08`.

## State 18:51 PST (after compaction 5)

- Done: keyframe keep, commit 6730cea887d1 (pipeline_minimax_h3.py `_encode_request_keyframes`, off key
  `MINIMAX_H3_KEYFRAME_REUSE=0`, reuses `prompt_reuse_key`). Tests: test_prompt_reuse 13 passed; on the base
  pipeline file `test_a_repeated_set_of_keyframes_runs_one_encode` fails with AttributeError
  `_KEYFRAME_REUSE_ENV` (reproduce-first evidence); test_lowres_steps + test_decode_order + test_conditioning
  205 passed, 2 skipped.
- CPU tests: `timeout 280 ttp clip -- scratch/cpu.sh <ids>` (build /home/smarton/fasth3/data/builds/a29b7b89691c).
- Code commits touching models/: `SKIP=check-models-do-not-import-tests git commit ...` (the hook fails on an
  untouched LTX file, diffvae_bench.py:756, pre-existing on ltx-rt); check `git log --oneline -1` after.
- Next: frame skip + clamp fold in vae_minimax_h3.py (design above), CPU test, commit; then drive1812.py and
  job1812.sh in tt-project/t1812/, box folder /mnt/raid/smarton/fasth3-c21u08/t1812/, one detached job under
  `ttp lock yyz2-c21u08`; then slop, ponytail, checks, -land branch, push, notes, result.json.

## State 18:58 PST (after compaction 6)

- Done: frame skip + clamp fold, commit 32cb25fc76a2 (temporal_minimax_h3.py `kept_frame_ranges`;
  vae_minimax_h3.py `_decode` stream path asks the strips for the kept frames only, `_read_canvas_yuv` slices
  after to_layout and drops the float32 clamp). No key (the VAE file reads no environment).
  Tests: `scratch/cpu.sh test_vae_decode_stream_minimax_h3.py test_temporal_stream_minimax_h3.py
  test_decode_order_minimax_h3.py` 71 passed; on the base model files
  `test_the_strips_are_asked_for_only_the_frames_the_assembly_keeps` fails with
  `TypeError: 'NoneType' object is not iterable` (reproduce-first evidence).
- Code commits: `SKIP=check-models-do-not-import-tests,prefer-expect-error git commit ...` (both hooks fail on
  lines that are not mine).
- Fold-only measure: head `_decode` sets pre_padding 0 when the strips serve, so a fold-only arm is
  `vae._decode_clips_device_stitched(chunk_latents, "yuv420")` (no kept_frames) on head class vs base class.
- Code commits to land: 6730cea887d1, 32cb25fc76a2 (cherry-pick onto a -land branch from origin/ltx-rt).
- Next: tt-project/t1812/drive1812.py + job1812.sh (from scratch/kit1801 recipe), box folder
  /mnt/raid/smarton/fasth3-c21u08/t1812/ (staged head tree, rsync --link-dest against tree-e0173af8d3b3),
  one detached job `ttp detach dec1812 --lock yyz2-c21u08 -- ssh ... job1812.sh`, budget <= 570 s.
  Then slop, ponytail (opus), `ttp checks --target origin/ltx-rt`, -land branch, `ttp push --detach`, notes
  (landed, SENT, ROWS), sulphur note, result.json.

## State 19:06 PST (after compaction 7)
- Box change: yyz2-c21u08 route down since about 19:00 PST (`ssh: connect to host 127.0.0.1 port 2244: Connection refused`,
  task 1811's ssh got rc 255 too). yyz2-d30u08 held by task 1809. The device check goes to READY lane **yyz2-d35u02**
  (host bh-glx-803-d35u02, folder /mnt/raid/smarton/fasth3-d35u02, lock `yyz2-d35u02`, free, load 3): it has
  build-7521c0d87053 (no build-input diff to my head), venv, cache/, models/flash, models/minimax-h3,
  models/lightx2v-h3-turbo, in/frames/ex4-first.png + ex4-last.png, tree-b81e9c0ca24f to link against.
  The spec's box rules are kept there too. My files only under /mnt/raid/smarton/fasth3-d35u02/t1812/.
- Device check design (driver only): one pytest process per model. Capture the latents of a clip by wrapping
  `pipeline._vae._decode` on the instance; then decode the same latents with (A) base class (file of e0173af8d3b3
  loaded beside), (B) fold only (driver subclass: kept_frames=None, host keeps the frames), (C) head. First decode of
  each arm dropped, 3 timed; sha256 of frames, `vae.last_decode_profile`, wall, load1. Keyframe keep: first+last clip
  with MINIMAX_H3_KEYFRAME_REUSE=0 (fresh) against the same clip with the key unset (hit): `vae_encode` section seconds,
  frames sha equal. Prompt: `encoder` section on a new prompt against a cached one (row 10: reported, not built).
  Export: mp4 from base frames and head frames, sha256 of files.
- Next step: land branch (cherry-picks of 6730cea887d1 + 32cb25fc76a2 on origin/ltx-rt), tt-project/t1812/drive1812.py
  + job1812.sh (env line of tt-project/t1735/job1735d.sh), stage tree on the box (rsync -c --link-dest), then
  `ttp detach dec1812 --lock yyz2-d35u02 -- ssh ... /mnt/raid/smarton/fasth3-d35u02/t1812/job1812.sh flash <tag> 570`,
  then the lightx2v job. Results to /home/smarton/fasth3/data/decode-bundle/. Then slop, ponytail (opus),
  `ttp checks --target origin/ltx-rt`, `ttp push --detach` from the land branch, notes (landed, SENT, ROWS), sulphur note.

## State 19:15 PST (after compaction 8): Flash device job submitted, hand-off `waiting`

- origin/ltx-rt tip 3813ba32da5b (tests only since e0173af8d3b3; the VAE file of e0173af8d3b3 is still today's).
- Land branch `ttp/t1812-h3-decode-and-host-bundle-byte-equal-fol-land` head 7e3cde4ae487 (6657da7ef7be keyframe keep,
  7e3cde4ae487 frame skip + clamp fold). Nothing pushed yet.
- Driver commit 1c772dc29c0e (tt-project/t1812/drive1812.py, job1812.sh, cases1812.json): task branch only.
- Box: lane yyz2-d35u02 (yyz2-c21u08 route down, port 2244 refused; yyz2-d30u08 held by task 1809).
  On the box under /mnt/raid/smarton/fasth3-d35u02/t1812/: tree-7e3cde4ae487 (link-dest tree-b81e9c0ca24f, build
  build-7521c0d87053, same build inputs), drive1812.py, job1812.sh, cases1812.json, vae_base_e0173af8d3b3.py.
- Job 1 (Flash): `ttp detach dec1812 --lock yyz2-d35u02 -- ssh ... job1812.sh flash f1 570`, submitted 19:14 PST.
  Log/rc: tt-project/state/runs/7133/dec1812.log, dec1812.rc. Rows on the box: t1812/out/f1/results.jsonl, run.log;
  exported files t1812/out/f1/*.mp4. Exit 0 done, 7 stopped on time (rows stay), 6 failed, 75 busy, 3 missing file.

### Exact next step (next wake)
1. `cat tt-project/state/runs/7133/dec1812.rc; tail -30 .../dec1812.log`; copy `out/f1/results.jsonl` + `run.log` to
   /home/smarton/fasth3/data/decode-bundle/f1/ (rsync from the box; the mp4s only if small, hashes are in the rows).
   `bin/fasth3-box-hours add yyz2-d35u02 1812 <seconds> "decode bundle byte check, Flash"`.
2. Judge rows: `decode:fl:<arm>` and `decode:t:<arm>` sha equal across base / fold / head (k of k), decode profile
   parts (device, joining, other) per arm over the timed rows; `vae_encode` section of fl-miss against fl-hit
   (keyframe keep); `encoder` section of fl-hit-newprompt / t-newprompt against the cached-prompt clips (row 10,
   measured only); `export:*` file_sha base-a against base-b (is the container stable) and against head-a.
   An `error` row on the head arm (5D slice/concat) or no gain from the frame skip: rework 7e3cde4ae487 to the clamp
   fold only (new land head, CPU tests, re-stage, one more job) and say so.
3. Job 2 (LightX2V): `ttp detach dec1812l --lock yyz2-d35u02 -- ssh ... job1812.sh lightx2v l1 570` (same pre-checks:
   READY, no HOLD, `ttp lock --probe yyz2-d35u02`). If the land head changed, change W and the COMMIT guard in job1812.sh.
4. Landing: `ttp slop --diff origin/ltx-rt..<land head>`, ponytail review (opus subagent, SKILL.md of
   ~/.tt-project/lib/0.2.2279/skills/tt-ponytail-review), `ttp checks --target origin/ltx-rt`, numstat under 400,
   `ttp push --detach` from the land branch, `ttp note "landed: <40-char sha> ..."`, `bin/fasth3-gap-row`,
   note to sulphur (commit, seconds, off key MINIMAX_H3_KEYFRAME_REUSE=0, nothing to set), notes `SENT decode
   bundle:` and `ROWS decode bundle:`, `tp-commit --check`, result.json with `message`.
5. Not built, to report: prompt encode beside the picture encode (both are device waves on the same chips: no
   byte-equal overlap to build; measured only); kernel-level fold of the small decode ops (C++ kernel + tree build:
   `continue:` follow-up); host tail already on ltx-rt (task 903 via 957).

## 19:35 PST 12-13 (run 7154, after compaction 3): job f1 judged, land head rebuilt

### Job f1 (Flash, tree 7e3cde4ae487, yyz2-d35u02, 262 s, load1 4.1 -> 13.1). Rows: /home/smarton/fasth3/data/decode-bundle/f1/
- Bytes: decode from the same latents, base / fold / head: first+last 12 of 12 sha 6b259aa8743c..., text 12 of 12 sha
  401307c682b2... -> 24 of 24 equal. Exported mp4 base-a = base-b = head-a (first+last f770c2dbfe..., text 3e94034527...):
  the file is byte-equal, container included.
- Frame skip: decode 1.368 -> 1.358 s (first+last), 1.369 -> 1.3625 (text): about 0.007 s (estimate 0.02-0.04).
  Clamp fold alone: 1.368 -> 1.368, 0.000 s. Why: the yuv420 read-back is 0.045 s for the whole clip; the decoder still
  computes the frames; 1.25 s of the 1.37 s is chip compute (device 0.67 + waiting for the chips 0.58).
- Keyframe keep: vae_encode 0.162 / 0.164 s (fresh / miss) -> 0.006 / 0.005 / 0.005 s (hits); frames identical.
- Prompt encode (row 10, measured only): first+last new prompt 0.358-0.43 s, kept 0.016-0.025 s; text 0.19 s.
- Clip walls (Flash 4-step, 10 s 1344x768): first+last 10.18-10.66 s, text 10.08-10.29 s (t-cold 10.89).

### Decision
- Shelved: frame skip + clamp fold (commit 7e3cde4ae487, local tag t1812-frame-skip-shelved): 0.007 s is not worth
  lines in the hot decode path (and with H3_VAE_ASSEMBLE_BESIDE_DECODE=0 the warm-up and a served decode would differ).
- To land: keyframe keep only. Land branch head 232250cdd29c (one commit on ltx-rt tip 29a2f8f5d5cc, +67/-2, build
  key 7521c0d87053). CPU: test_prompt_reuse + test_lowres_steps 198 passed. Ponytail review of the same hunk on the
  old head: pass. Tree staged on the box: /mnt/raid/smarton/fasth3-d35u02/t1812/tree-232250cdd29c (COMMIT written).

### Exact next step
1. Drivers (task branch): job1812.sh W + COMMIT guard -> 232250cdd29c; drive1812.py arms ("base","head") only
   (the head has no kept_frames, _FoldOnly would raise) and a key=0 warm fresh clip in the LightX2V plan. Commit,
   scp both to the box t1812/.
2. Pre-checks (READY, no HOLD, `ttp lock --probe yyz2-d35u02`), then one job at a time:
   `ttp detach dec1812f2 --lock yyz2-d35u02 --idle-ok ... -- ssh ... job1812.sh flash f2 570`, then
   `... job1812.sh lightx2v l1 570`. Rows to /home/smarton/fasth3/data/decode-bundle/<tag>/; box-hours per job.
3. `ttp slop --diff 29a2f8f5d5cc..232250cdd29c`; on the land branch `ttp checks --target origin/ltx-rt`,
   `ttp push --detach`; `ttp note "landed: <sha> ..."`; `harness/bin/fasth3-gap-row` row 9; note to sulphur;
   notes SENT / ROWS; remove scratch/review; `tp-commit --check`; result.json with `message`, `no_push`.

## 19:38 PST 12-13 (run 7154): device check of the land head 232250cdd29c running
- Drivers on the task branch and on the box (t1812/): drive1812.py (arms base + head; LightX2V plan with a key=0
  fresh clip), job1812.sh (tree-232250cdd29c), run1812.sh (host side, copy at
  /home/smarton/fasth3/data/decode-bundle/run1812.sh; starts the box job in its own session and holds the lock).
- Flash job f2: `ttp detach dec1812f2 --lock yyz2-d35u02 --idle-ok ... -- .../run1812.sh flash f2 570`, 19:35:13 PST.
  rc/log: tt-project/state/runs/7154/dec1812f2.rc, .log; box: t1812/out/f2/results.jsonl, tmp/f2.out, tmp/f2.rc.
- `ttp checks --target origin/ltx-rt --detach` on 232250cdd29c started 19:35 PST: state/runs/7154/checks.out, checks.rc
  (`ttp checks --result tt-project/state/runs/7154`). `ttp slop --diff 29a2f8f5d5cc..232250cdd29c`: rc 0, nothing counted.
- Judge a job: `python3 /home/smarton/fasth3/data/decode-bundle/judge1812.py <results.jsonl>` (copy: tt-project/t1812/).
### Exact next step
1. f2 done (rc 0): rsync out/f2/results.jsonl + run.log to /home/smarton/fasth3/data/decode-bundle/f2/, judge,
   `harness/bin/fasth3-box-hours add yyz2-d35u02 1812 <s> "..."`.
2. LightX2V: pre-checks, `ttp detach dec1812l1 --lock yyz2-d35u02 --idle-ok ... -- .../run1812.sh lightx2v l1 570`.
3. Both pass + checks pass: `git checkout <land branch>`, `ttp push --detach`; landed note; `fasth3-gap-row beyond-list`
   (no row of its own in fasth3-rows-owners.json); sulphur note; SENT / ROWS notes; `tp-commit --check`; result.json.

## 19:44 PST 12-13 (run 7154): Flash job f2 passed on the land head, LightX2V job l1 running

Land head 232250cdd29cbf23905d86a26fb348bb2b500962 (one commit on origin/ltx-rt 29a2f8f5d5cc): keyframe keep only.
`ttp checks --target origin/ltx-rt`: 4 checks passed on 232250cdd29c (state/runs/7154/checks.log). `ttp slop` rc 0.

Job f2 (Flash, exact land head, yyz2-d35u02, 19:35:16-19:38:54 PST, 220 s, rc 0, load1 2.66 at start, 4.8-11.2 in clips):
- first+last: fl-fresh (key=0) wall 10.645 enc 0.431 kf 0.159 den 8.554 vae 1.379; fl-miss 10.269 kf 0.165;
  fl-hit 10.210 kf 0.005 den 8.662 vae 1.381; fl-hit-2 10.305 kf 0.006. Frames sha 6b259aa8743c on all four.
  fl-hit-newprompt 10.551 enc 0.340 kf 0.006.
- text: t-cold 10.760 (enc 0.533), t-warm 10.096 (enc 0.194 den 8.425 vae 1.384), t-newprompt 10.027. sha 401307c682b2.
- exports: first+last f770c2dbfeb6 (5,501,241 bytes) base = head = f1's; text 3e9403452726 (9,238,391 bytes) base = head = f1's.
- decodes 20 of 20 equal; decode 1.366-1.370 s (device 0.66-0.68, readback 0.04-0.05, join 0.57-0.60, blend 0.011, prep 0.027, upload 0.02).
- reconcile: fl-hit steps end 2.323 4.46 6.604 8.747 (2.14 s a forward), sections 10.130 of wall 10.210, residue 0.080;
  t-warm steps 2.436 4.504 6.572 8.64 (2.068 s), sections 10.060 of 10.096, residue 0.036.
Results: /home/smarton/fasth3/data/decode-bundle/f2/. Box time recorded (f1 270 s, f2 220 s).

Job l1 (LightX2V first+last, same head): `dec1812l1`, pid 1052813, submitted 19:39:25 PST under the yyz2-d35u02 lock.
rc: /home/smarton/fasth3/tt-metal/tt-project/state/runs/7154/dec1812l1.rc (log beside it).
retry_when: /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7154/dec1812l1.rc

Next, in order:
1. l1 ended: rsync yyz2-d35u02:/mnt/raid/smarton/fasth3-d35u02/t1812/out/l1/{results.jsonl,run.log} to
   /home/smarton/fasth3/data/decode-bundle/l1/; `python3 /home/smarton/fasth3/data/decode-bundle/judge1812.py <results.jsonl>`;
   pass = frames sha of l-fl-fresh = l-fl-miss = l-fl-hit = l-fl-hit-2, decode arms equal, exports base-a = head-a.
   `fasth3-box-hours add yyz2-d35u02 1812 <s> "decode bundle check of land head 232250cdd29c, LightX2V (job l1)"`.
2. Pass and origin/ltx-rt still 29a2f8f5d5cc: `git checkout ...-land`, `ttp push --detach` (`--land` if refused).
3. Landed: `ttp note "landed: <sha> ..."`, `fasth3-gap-row beyond-list 0.158 <sha> 1812`, note to sulphur,
   `ttp note "SENT decode bundle: <id>"`, `ttp note "ROWS decode bundle: ..."`, result.json (no_push, landed commit named).
Order 5585 (19:37 PST): nothing changes in the plan; the hand-off gives the exact cuts as plain rows for the projection.

## 19:48 PST 12-13 (run 7154): l1 stopped clean at its budget, l2 running

l1: rc 7 = the plan stopped at its budget (not a failure): the box had no LightX2V weight cache, the build took 434 s
(convert 104 s + cache write), `stopped before l-fl-fresh-cold`, 0 clips. Box time 450 s recorded.
l2 (same head, same plan, warm cache): `dec1812l2`, submitted 19:47:51 PST under the yyz2-d35u02 lock.
rc: /home/smarton/fasth3/tt-metal/tt-project/state/runs/7154/dec1812l2.rc
retry_when: /home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7154/dec1812l2.rc
Next: the same steps 1-3 as above with out/l2 (fetch to /home/smarton/fasth3/data/decode-bundle/l2/). If l2 also stops
before its last row (rc 7), judge the rows it has: the keep rows (fresh/miss/hit) come first in the plan.

## 20:02 PST 12-13 (run 7154): l2 passed, landed, notes sent; only the hand-off is left

l2 (LightX2V first+last, exact head 232250cdd29c, yyz2-d35u02, 19:47:51-19:51 PST, 180 s, rc 0, load1 4.3-5.9):
- `l-fl-fresh` (key=0) wall 12.488 enc 0.401 kf 0.159 den 10.429 vae 1.390; `l-fl-miss` 12.209 enc 0.017 kf 0.164;
  `l-fl-hit` 12.049 enc 0.018 kf 0.005 den 10.509 vae 1.385; `l-fl-hit-2` 12.135 kf 0.006; frames sha 738d98ff0329…
  on cold, fresh (key off), miss, hit, hit-2; `l-fl-hit-newprompt` 12.381 enc 0.345 kf 0.005.
- exports base-a = head-a: file 6cad90b9c226…, 5,323,695 bytes; decodes 6 of 6 equal (1.3700 / 1.3668 s).
- reconcile: `l-fl-hit` step ends [2.776, 5.379, 7.985, 10.592] (2.60 s a forward), sections 11.974 of 12.049, residue 0.075.
- results: /home/smarton/fasth3/data/decode-bundle/l2/ (results.jsonl sha256 60b7421e8dd5…). Box time 180 s recorded.

Landed: 232250cdd29cbf23905d86a26fb348bb2b500962 on origin/ltx-rt, about 19:53 PST (my own `ttp push`; marker
tt-project/state/pushes/t1812-20261214-035125-3736772.json). `landed:` note sent. Gap row: `fasth3-gap-row beyond-list
0.158 232250cdd29c… 1812` (the keep has no row of its own).
New tests on base 29a2f8f5d5cc: 3 failed (AttributeError `_KEYFRAME_REUSE_ENV`). Ponytail lane on the final diff: pass, no block.
Note to sulphur: 8264b251454679ab (20:00 PST; nothing to set on its side). `SENT decode bundle:` and `ROWS decode bundle:` notes sent.

Next (only this): `tp-commit --check`, then write $TTP_RUN_DIR/result.json: status done, `no_push` naming 232250cdd29c,
follow-up for the kernel-level fold of small decode ops (estimate 0.03-0.10 s) and the picture-prep keep (about 0.06 s).
