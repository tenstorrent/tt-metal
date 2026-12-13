# t1768 notes (HyperFlow reference-to-video darkening)

State at 09:40 PST 12-13 (run 7005):
- Rule file RULE.txt committed 9f893e61d285 (09:28 PST), before any clip. Never rewritten.
- Note to sulphur ec0b5af4af092ea2 asks for the sheet case (pictures, prompt, request, clips, rows). Read by its daemon, no answer yet.
- `RATE: hf ref2v 09:29 PST` posted.

Records finding (the cheapest authors' read, task 1659, /home/smarton/fasth3/data/t1659/read/READ.txt):
- HyperFlow on the references transformer, ex4 first+last anchors, seed 44, 243 frames, 1344x768, same noise.
- Authors' code on CPU, mean luma against its own frame 0: frame 24 -4.16, frame 120 -5.49.
- Ours (tree bb3645e89ac9, blx04 job 203, arm hfr-fl of task 1524): frame 24 -3.44, frame 120 -4.95.
- Against the first picture (128.54): authors -2.19 / -6.35 / -7.68 at frames 0 / 24 / 120; ours -3.05 / -6.49 / -8.00.
- So on this one seed the authors' code itself darkens by rule D1, and ours is within 0.3 of it at frames 24 and 120
  (0.86 lower at frame 0). Caveat: the scene moves, the whole-frame mean carries content too.
- No sheet-only HyperFlow clip on record.

Next step:
1. Device job 1: HyperFlow 8 ref2va at the ltx-rt tip on yyz2-d30u08 (lock yyz2-d30u08), the sheet case, 243 frames,
   seeds 42-44, as-served defaults. Driver modelled on tt-project/t1524/drive_t1524.py arm j3; job pattern of
   tt-project/t1769/{stage,send,job}1769.sh.
2. Notes FIRST / ROWS / ROWS next, same rows to sulphur; the 08:40 update (ROWS hf8 frame0).
3. result.json in the run folder; ttp obligation receipt o772.

## State at 09:30 PST 12-13 (real clock; the "09:28" in RULE.txt and "09:40" above were 09:18 and 09:20 PST)

Done: RULE.txt (commit 9f893e61d285), note to sulphur ec0b5af4af092ea2 (no reply yet), records read (task 1659, above).
Coordinator update 09:22 PST: do not crowd yyz2-d30u08 (wait about an hour); go to yyz2-d35u02 or yyz2-c21u08 if files
are there or can be within 10 min; note `BOX: hf ref2v <box> (<why>)`.

Boxes at 09:24 PST:
- yyz2-d30u08: lock busy (Quad 15829, 3 waiting). Warm: build a29b7b89691c, tree-3dba04a274bc, both HyperFlow
  transformer_ref leaves (fsdp and plain) in cache/dit/minimax-h3.
- yyz2-d35u02 (/mnt/raid/smarton/fasth3-d35u02): gate1731.sh says free, lock held only by Quad's soak 15777 (yields),
  333 G free, build-7521c0d87053 (serves the tip), tree-b81e9c0ca24f (tip is 9 files past it), models incl.
  transformer_ref + hyperflow adapter. NO HyperFlow transformer_ref leaf: first job converts (280-450 s, about 63 G).
  No ffmpeg there: read raw frames in the driver.
- yyz2-c21u08: 80 G free, CPU chain of task 1758 on it. Not used.
Choice: yyz2-d35u02.

Driver design (tt-project/t1768/drive1768.py, from t1524/drive_t1524.py arm j3): MiniMaxH3TurboPipeline.create_pipeline(
task="ref2va", weights_dir(("transformer_ref",)+BASE), lora_path=hyperflow adapter, lora_strength=1.0, video_shift=12.0,
audio_shift=3.0, vae_output_type="yuv420", warmup=False), call with references=[MiniMaxH3Reference(image=sheet)],
243 frames, 1344x768, seeds 42,43,44; per-frame luma (Y-16)/(219/255), inner 16 px border, whole + top/bottom fifth of
frame 0; rows to results.jsonl per seed (resumable), D2 frames' raw Y saved. Job from t1735/job1735d.sh; send like
t1735/send1735d.sh (gate1731.sh, ttp occupancy, ttp lock --timeout 600 yyz2-d35u02).
Case: ex4 sheet (sha256 22166a0e...), since serving's example is not known; say so in the rows.

Next step: ack the update + BOX note; read ex4 h3_prompt (chat-int tools/ltx_cases.py); write drive1768.py, job1768.sh,
send1768.sh; stage tip tree (link-dest tree-b81e9c0ca24f) inside the lock; send job 1 detached; note FIRST.

## State at 09:40 PST 12-13 (after the 4th compaction)

Done since 09:30 PST:
- `drive1768.py` (pytest driver, `test_t1768`): HyperFlow 8 forwards, task ref2va, one sheet reference (no anchor),
  10 s 1344x768, seeds 42,43,44; reads luma of every raw decoded frame (reader of task 1659), writes
  `results.jsonl`, `s<seed>/d2.npz`, PNGs of the D2 frames, `s<seed>/done`; resumable; stops at a clip boundary.
- `selftest1768.py`: the driver's reader against task 1659's rows on /home/smarton/fasth3/data/t1524/hfr-fl/frames.yuv
  (detached as `selftest1768`; rc tt-project/state/runs/7005/selftest1768.rc; no result at 09:38 PST).
- `job1768.sh` (box side, written for yyz2-d35u02's folder layout): `job1768.sh <tag> <budget> <label> <served|off>`.
- Serving's sheet case read from sulphur's files (read only): mode `refs` sends one sheet picture as a reference and
  the prompt `h3_prompt(prompt.txt)` = LOCKLINE + the text with `**` removed and blanks folded, cut at 4000.
  As-served keys: MINIMAX_H3_DIT_FSDP=1, MINIMAX_H3_DYNAMIC_LENGTH=0, MINIMAX_H3_LOWRES_STEPS=0, H3_SOL_ATTN=0,
  lora strength 1.0, video shift 12.0, audio shift 3.0. Which example its 03:05 PST run used: not known (no reply to
  note ec0b5af4af092ea2); ex4 (hedgehog sheet) is used and named as the nearest case.
- Defaults-off arm (each named; the hfo list of tt-project/t1419/run1419.sh): MINIMAX_H3_AGMM_MODE=accurate,
  MINIMAX_H3_QKV_MM_FIDELITY=hifi4, MINIMAX_H3_FF_UP_MM_FIDELITY=hifi4, MINIMAX_H3_SDPA_MM_FIDELITY=hifi4,
  MINIMAX_H3_STEP_CACHE=0, MINIMAX_H3_ADALN_PRECOMPUTE=0, H3_VAE_DECODER_MM_FIDELITY=HiFi4, MINIMAX_H3_PROMPT_REUSE=0.

Coordinator update of 09:36 PST: yyz2-d35u02 is under Quad's soak until about 14:55 PST: no job there, no wait for it.
Choose between yyz2-d30u08 (Quad 15829 holds it; tasks 1770, 1773, 1771 in line) and yyz2-c21u08 (tasks 1758, 1762,
1764, 1772 in line) by whose turn comes first. One job of at most 600 s, never 1200. Note `BOX: hf ref2v <box> (<why>)`.

Result so far (records, task 1659, first+last anchors on the references transformer, seed 44, earlier tree
bb3645e89ac9): frame 24 against its own frame 0: authors' code on CPU -4.16, ours -3.44; frame 120: -5.49 and -4.95.
Against the first picture at frame 24: ours -6.49, authors -6.35. Pointer: the model darkens by itself.

Exact next step: pick the box (lock probes), adapt job1768.sh's paths to that box's lane folder, write send1768.sh
(from the box's own sender pattern), build in/prompt_h3.txt, send job 1 detached with `ttp detach`, hand off waiting.

## State at 09:46 PST 12-13 (5th compaction; box is yyz2-d30u08)

- Self-test of the driver's reader: `SELFTEST ok` (rc 0) against task 1659's rows (frames 0/24/120/242 = 125.49, 122.05,
  120.54, 124.49). The reader is the one of record.
- Coordinator update 09:36 PST: no job to yyz2-d35u02 (Quad's soak until about 14:55 PST). Box chosen: yyz2-d30u08
  (/mnt/raid/smarton/fasth3-d30u08): both HyperFlow reference leaves are warm there (the fsdp one the served key picks),
  20T free, load 2.5. yyz2-c21u08 has no such leaf, 79 G free, load 32. d30u08's lock: Quad task 15829 holds it since
  09:18 PST, 3 FastH3 chains wait (1770, 1773, 1771). A job there is a direct run under `ttp lock yyz2-d30u08`.
- Tree and build: the tip is cbe00d7cae34. On the box: tree-3dba04a274bc and build-a29b7b89691c. 3dba04a274bc..tip is
  2 commits, Python only. The tip's own build key (7521c0d87053) differs from a29b7b89691c in one C++ file,
  tt_metal/impl/dispatch/kernels/cq_dispatch_subordinate.cpp (15 lines, the profiler's terminate at mesh close; no
  arithmetic). Plan: stage the tip's Python tree with --link-dest against tree-3dba04a274bc, run on build-a29b7b89691c,
  and say so in the rows.
- Authors' code (read by a subagent, files cited): diffusers 0.40.0 modular MiniMax-H3 pipeline takes `references=`
  (before_encoder.py:165,227; modular_blocks_minimax_h3.py:107-109,768; references.py:82; encoders.py:652-660;
  before_denoise.py:560,575; runs on transformer_ref, modular_pipeline.py:153-158). HyperFlow (github.com/Video-Rebirth/
  hyperflow at 1dd2f342aba5, /home/smarton/fasth3/data/t1124/src-gh-hyperflow/repo) is published for ref2va: README.md:19,
  97, 218-220, examples/generate_ref2va.py. Task 1659's CPU reference was anchored first+last (ref1659.py:61,66-67);
  a sheet-only one needs `--anchored 0 --our-noise 0` and line 221 `pictures = [load_image(a.first)]`; its cost was
  about 21.5 h on 24 threads for 243 frames, 167.7 GB peak.
- tt-metal main (695a783b6add) has packing_ref2va.py and hyperflow_minimax_h3.py: in code it can run this job; no main
  tree is staged on d30u08, so no main job.
- Task 1769 has no `ROWS luma stages:` note (its NOTES.md:14 "Not done yet").
- Next step, exactly: (1) `ttp note "BOX: hf ref2v yyz2-d30u08 (...)"`; (2) job1768.sh: T=/mnt/raid/smarton/
  fasth3-d30u08, hostname bh-glx-803-d30u08, B=$T/build-a29b7b89691c; FIRST_CLIP_S 200 in drive1768.py; (3) build
  /home/smarton/fasth3/data/hf-ref2v-dark/in/prompt_h3.txt (h3_prompt recipe) and copy sheet.jpg; (4) write
  send1768.sh (chain: occupancy check, `ttp lock --timeout 600 yyz2-d30u08`, stage inside the lock, job detached on the
  box, pull without frames.yuv, box-hours); ledger entry; killscan; commit; (5) `ttp detach hf1768 --idle-ok ...`;
  hand off waiting with the records finding in the message.

## State at 09:56 PST 12-13 (6th compaction; ONE confirming job is all that is left)

The coordinator's 09:47 PST update (wins over the spec): the owner's word (message id 5355, 09:38 PST) settles the
question from the record pair of task 1659 (frame 24: ours -6.49, the authors' code -6.35): the darkening is the
model's own, the serving project's host-side brightness lock stays. Left for this task: ONE confirming row on today's
tip on the serving project's sheet case, at most 600 s, behind the jobs of tasks 1771, 1773 and 1762 on yyz2-d30u08
(not yyz2-d35u02). No authors' render, no second job, no defaults-off arm, no code task.

The serving project's case (its reply bcf088e01e1a5835; folder /home/smarton/ltx-fasth3-share/t10793, read only):
- weights h3-hyperflow-r2v, task ref2va, 1344x768, 243 frames, seeds 42-44, no negative prompt, tree 54bc1bd94258.
- pipeline call: `pipeline(text, num_frames=243, height=768, width=1344, seed=..., num_inference_steps=9,
  references=[MiniMaxH3Reference(image=sheet), MiniMaxH3Reference(image=first, anchor="first")], on_event=...)`
  (sheet first, start picture second). `num_inference_steps=9` is the HyperFlow default (8 forwards).
- "pinned" is host post-processing after the decode (luma fit of frame 0, frame 0 replaced by the cover-cropped
  picture with a 4-frame hand-off), not a pipeline argument. Its rows' "frame 0" is therefore the picture itself.
- its measure (driver/dark.py): Y plane in limited-range codes, 5x5 box mean, still = |y24-y8|<3 & |y120-y24|<6,
  fit Y[n] = a*Y[0] + b over still pixels, shadows = a*30+b-30, highlights = a*220+b-220, whole frame.
- its rows without the lock, f24 shadows/highlights: seed 42 -6.2/-5.0, seed 43 -7.9/-4.7, seed 44 -6.8/-6.2;
  whole-frame mean f24/f120: -7.4/-8.4, -6.8/-4.7, -8.5/-9.6.

Our job: seed 44 first (42, 43 only if they fit), tip Python tree cbe00d7cae34 on build a29b7b89691c (the tip's
build key differs in one C++ file, profiler terminate at mesh close, no arithmetic), raw decoded frames (no pin, no
luma fit, no mp4 encode: said in the row). The row reads frames 24 and 120 against raw frame 0 and against the
cover-cropped start picture, with the fit above. Inputs: /home/smarton/fasth3/data/hf-ref2v-dark/in/ (sheet.jpg,
first.jpg, prompt_h3.txt, sha256 equal to the share's).

Next step: drive1768.py and job1768.sh changed to that case, send1768.sh (one job) launched with
`ttp detach hf1768 --idle-ok ...`; ledger entry for yyz2-d30u08; `ttp obligation progress o772` by 11:20 PST; hand off
`waiting`. When the row reads: note `ROWS hf ref2v confirm: confirms|does not confirm ...`, one reply to the serving
project (`ttp note --reply bcf088e01e1a5835`), receipt o772, result.json.

## State at 10:12 PST 12-13 (7th compaction; the sender is written, launch is next)

- Done: drive1768.py and job1768.sh changed to the serving project's exact case (sheet as reference, then the start
  picture with anchor "first", 9 grid points = 8 forwards, seeds 44, 42, 43, no negative prompt); read1768.py written
  (the serving project's dark.py measure against raw frame 0 and against the cover-cropped start picture; self-test ok,
  picture crop ok); send1768.sh written (one job only: waits for the chains of tasks 1771, 1773, 1762, then occupancy,
  then `ttp lock yyz2-d30u08`, stages tree-cbe00d7cae34 with --link-dest, runs job1768.sh detached on the box for at
  most 570 s, pulls d2.npz and the log, books the box seconds, runs read1768.py).
- The chains of tasks 1771, 1773 and 1762 had ended with rc 0 at 10:05 PST (`ttp detach --check` on their rc files).
- Next: ledger entry for the box, `ttp detach hf1768 --idle-ok "waits on the yyz2-d30u08 lock" -- bash
  tt-project/t1768/send1768.sh chain`, `ttp obligation progress o772`, hand off `waiting` on the detach rc.
- At the wake: read /home/smarton/fasth3/data/hf-ref2v-dark/out/tip/read.jsonl (lines `T1768 READ`) and
  jobs/hf1768-tip.log; note `ROWS hf ref2v confirm: confirms|does not confirm ...` (seed 44, frames 24 and 120, against
  raw frame 0 and against the start picture; the serving project's rows beside: seed 44 f24 shadows/highlights
  -6.8/-6.2, mean -8.5, f120 mean -9.6); one reply `ttp note --reply bcf088e01e1a5835` with the row and thanks;
  `ttp obligation receipt o772`; final result.json. No second job, no authors' render, no code task.

## State at 10:09 PST 12-13 (the one job runs; hand-off `waiting`)

- Clock fix: the section above was written at about 10:04 PST, not 10:12 (the sender's own log lines carry the time).
- Launched 10:05 PST: `ttp detach hf1768` (run 7005; log and rc: tt-project/state/runs/7005/hf1768.log, hf1768.rc).
  It got the yyz2-d30u08 lock after 1 min (behind task 1771's read-only pull), staged tree-cbe00d7cae34 (7 files not
  linked, 0.4 MB sent) and started job hf1768-tip at 10:06:57 PST (budget 570 s, seeds 44, 42, 43, box load1 5.46).
  Ledger entry 9967 covers the tree and t1768/ on the box (expires in 24 h). Scripts: commit bfa4d4716fbb.
- Obligation o772: progress sent at 10:06 PST (next by about 12:05 PST unless the receipt goes first).
- The wake (standard: it judges the row): `ttp detach --check tt-project/state/runs/7005/hf1768.rc`; then
  `cut -c1-900 /home/smarton/fasth3/data/hf-ref2v-dark/out/tip/read.jsonl` and
  `grep -E "T1768 (ROW|loaded|stops)|job1768" /home/smarton/fasth3/data/hf-ref2v-dark/jobs/hf1768-tip.log`.
  Rule for the first word: 'confirms' if seed 44's frame 24 against the start picture (fit shadows and highlights,
  and the mean) reads 5 to 8 levels darker; say beside it what raw frame 0 reads against the picture, since the serving
  project's frame 0 is the pinned picture and ours is the decode's own frame. Then the note `ROWS hf ref2v confirm:`,
  one reply `ttp note --reply bcf088e01e1a5835`, `ttp obligation receipt o772`, final result.json (`message` for chat
  c3897f6, cells hf-ref2v-tip, cells_unrunnable hf-ref2v-defaults-off and hf-ref2v-authors, no_push).
- rc 6 from the sender with no row: quote the job log's first error line and last 20 lines; no second job without the
  coordinator's word (the 09:47 PST update allows one job).

## Result at 10:30 PST 12-13: confirms (task over, hand-off `done`)

The one job ran on yyz2-d30u08 from 10:06:57 PST, 156 s, rc 0, three seeds (box seconds booked by the sender).
ltx-rt tip cbe00d7cae34, HyperFlow 8 forwards, ref2va, the serving project's sheet case, 1344x768, 243 frames,
raw decode (no lock, pin, start match or serving encode).

Mean luma against the clip's own frame 0, full-range grey levels, tip | serving tree 54bc1bd94258 with the lock off
(its rows_S.json, first.py's mean row):

| seed | frame 24 | frame 120 |
|---|---|---|
| 44 | -8.87 \| -8.5 | -9.96 \| -9.6 |
| 42 | -7.87 \| -7.4 | -8.79 \| -8.4 |
| 43 | -6.71 \| -6.8 | -4.91 \| -4.7 |

- Every cell within 0.5 of the serving tree's. By rule D1 (RULE.txt, written before the job) all three seeds
  darken, so the tip still does it. With the record pair of task 1659 (ours -6.49, the authors' code -6.35) it is
  the model's own (D4); the serving project's brightness lock stays (message id 5355).
- Like-for-like line: the serving clips' frame 0 is pinned to the start picture after a host-side start match; ours
  is the raw decode, whose frame 0 sits 3.26 / 3.14 / 3.65 under the picture (seeds 44 / 42 / 43) with about 2.5%
  more contrast. Against the picture the raw frames read -12.13 / -11.01 / -10.36 at frame 24. The dark.py fit ends
  against frame 0 therefore differ from the serving rows (ours shadows/highlights at frame 24: -5.4/-8.9, -4.9/-7.3,
  -5.9/-6.3; theirs -6.8/-6.2, -6.2/-5.0, -7.9/-4.7) while the slopes against the picture agree
  (1.007/1.011/1.028 against 1.003/1.006/1.017). The mean row is the like-for-like one.
- Seed 43: the camera pushes in, the mean steps from 120.3 at frame 120 to 108.9 at frame 140 with the scene
  (still share 0.0025), so its last-frame figure (-18.7) is content, not the fall this task reads.
- Looked at: /home/smarton/fasth3/private/hf-ref2v-dark/tip-f0-f24-f120.jpg (frames 0, 24, 120, rows 44, 42, 43):
  the scene of the start picture on every seed, mildly darker at frames 24 and 120, no fault.
- Sent: note `ROWS hf ref2v confirm:` (first word confirms); one reply to the serving project
  (`ttp note --reply bcf088e01e1a5835`, filed as 1a1d05f0b04aac68).
- Not run, by the owner's word of message id 5355: the defaults-off arm and the authors' render (cells
  hf-ref2v-defaults-off and hf-ref2v-authors). The frame-0 figure of the 08:40 PST update is the side figure
  above (raw frame 0 against the start picture), read from this one job; no job of its own ran for it.
- Box clean-up: cleanup1768.sh (the undo of ledger entry 9967, then the close) runs detached as t1768clean of run
  7020; it waits on the box lock behind task 1775's chain. If it never gets the lock the entry expires 12-14.
- Files: rows /home/smarton/fasth3/data/hf-ref2v-dark/out/tip/read.jsonl and results.jsonl, job log
  /home/smarton/fasth3/data/hf-ref2v-dark/jobs/hf1768-tip.log, per-seed d2.npz beside the rows.
