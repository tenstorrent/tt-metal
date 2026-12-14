# Task 1876, device side (subagent B) — notes

## Jobs
State at 03:28 PST 12-14: both jobs DONE, box hours logged, small files of both on blx04. Nothing queued or running.

| broker id | tag | sent PST | result |
| --- | --- | --- | --- |
| 147 | `dev-f1` | 03:06:04 | ran 03:11:30, 108 s, job.rc 0, DONE-f1: 62 of 62 points, 50 block files, 20 GB, no errors. Prompt rows OURS |
| 152 | `dev-f1-ptext` | 03:18:47 | ran 03:21:47, 84 s, job.rc 0, DONE-f1: 62 of 62 points, 50 block files, 20 GB, no errors. Prompt rows the AUTHORS' |

Both through `tt-device-mcp run-bg -t 600 --preemptable`; occupancy, warm-cover and device-lint passed each time.
Box hours logged: 147 (108 s), 152 (84 s). Use 152 for the per-block read (all three inputs are the authors').

## Result of job 152 (`dev-f1-ptext`)
- Noise: fed, equals our own seed-44 draw bit for bit, same sha256 as in 147.
- Prompt rows: the authors' fed (guard: median row cosine 0.9993 > 0.9); on the device they equal bf16 of the authors'
  rows (true); fed against the authors' fp32 rel L2 0.00109.
- Condition rows: the authors' fed (as 147).
- v against the authors' fp32 (job's own line, target rows): video rel L2 0.400, pcc 0.917; audio rel L2 0.116, pcc
  0.993. So feeding the authors' prompt rows did not move the video number (0.396 -> 0.400); audio 0.169 -> 0.116.
- Read on blx04 from v.pt (both jobs alike): the video error rises steadily with the latent frame, 2.7 % on frame 0,
  8 % on frame 1, 25 % on frame 10, 42 % on frame 20, 60 % on frame 31 (1008 rows a frame). The row order is right
  (frame 0 fits; the wrong cut gives 1.0). Our v norm 2632 against 2762. A not-yet-checked guess: something that depends
  on the frame position (time positions of the target or condition rows, or how the picture rows are attended), not
  block rounding. The CPU side's per-block read decides; this is a pointer, not a finding.
- Forward 1: 34.1 s with reads. Chip clock 800 MHz on all 32 chips at job start and end (job.log), 1350 MHz on all 32
  inside the job after the load and at the end of forward 1. Load1: 13.06 at start, 9.8 after the load, 8.02 at the
  end of forward 1, 7.54 at job end.
- Switches, layout, adapter sha256: as 147 below.

## Result of job 147 (`dev-f1`)
- Noise: the three files fed; each equals our own seed-44 draw bit for bit (max abs 0.0); tensor sha256 b636a49d4d2b,
  5c0f495aef45, 52374fc7a302 = record.json of task 1825. Target x and xa on the host equal the authors' forward00.pt.
- Condition rows: the authors' fed (ours against theirs before the feed: rel L2 1.36 %, pcc 0.99993).
- Prompt rows: OURS, not the authors'. The guard (global pcc > 0.9) refused: pcc 0.749, rel L2 0.708. Read on the box
  after the job: same point and row order (median row cosine 0.9993), but 57 of 1272 rows have cosine under 0.9 and the
  giant rows differ: theirs at rows 0, 31, 58, 62, 82 (norms 12.6k to 22k), ours at 0, 31, 58, 60, 107, 135; over the
  other 1215 rows rel L2 4.6 %. So our text encoder's output is off the authors' on a few giant rows. The guard is now
  the median row cosine; job 152 feeds the authors' rows.
- v against the authors' fp32 (job's own line, target rows): video rel L2 0.396, pcc 0.919; audio rel L2 0.169, pcc
  0.986. This is with our own prompt rows: do not read it as block error. Use 152 for the per-block read.
- Layout (checked against the layout's index lists: match): text [0,1272), condition [1272,2280), audio [2280,2636),
  video [2636,34892); sequence 34,892, bucket 36,096 (4512 rows a device), padding not saved.
- Forward 1: untraced (trace_denoise False as served on 4x8), no Sol schedule (H3_SOL_ATTN=0: plain dense attention;
  the Sol dense flag reads False but no Sol request is armed), AdaLN by resident schedule tables, sigma 1.0 / 1.0,
  shifts 6.0 / 3.0, sigmas video [1, 0.9474, 0.8571, 0.6667, 0], audio [1, 0.9, 0.75, 0.5, 0]. 42.1 s with reads.
- Adapter sha256 on the box 97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b = blx04 SHA256SUMS.
- Chip clock: 800 MHz on all 32 chips before and after the python process (job.log start / end lines); 1350 MHz on
  all 32 inside the job after the load and at the end of forward 1. Load1: 8.79 at start, 19.44 after the load,
  24.0 at the end.

## What the job does
- LightX2V v1.3 as served: `MiniMaxH3TurboPipeline.create_pipeline(task="t2va", dit_fsdp=False, vae_output_type="yuv420",
  warmup=False, lora_path=<v1.3 adapter>, lora_strength=1.0)`, serving ladder, request `image=<ex4-first.png>`, seed 44,
  107 frames, 1344x768, num_inference_steps=5 (4 forwards). Forward 1 only: the loop is stopped after it, no decode.
- Switches (as tt-project/t1839/job1839.sh, arm served): H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0,
  MINIMAX_H3_LORA_STRENGTH=1.0, MINIMAX_H3_VIDEO_SHIFT=6.0, MINIMAX_H3_DYNAMIC_LENGTH=0, LTX_TRACED=1,
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1. Attention of forward 1 as served: dense (H3_SOL_ATTN=0 = dense on every forward).
- Departures: (1) the hooks need the untraced denoise; on the 4x8 mesh the served preset does not trace the denoise
  anyway (trace_denoise is a 4x32 preset); the driver refuses if it is on and records the value in points.json.
  (2) MINIMAX_H3_STEP_CACHE=0 is the job's own key (served leaves it unset); no effect on forward 1.
  (3) warmup=False (no warm request before; as 1839's driver).
- Tree `tree-bd5ff4ccf50e` (COMMIT checked by the job), build `build-a29b7b89691c` (key 7521c0d87053 as given; no key
  file in the build folder to check against, 1870 records it the same way).

## Inputs
- Fed, the authors' (task 1825's files, sha256 on the box = blx04): noise-condition.pt, noise-video.pt, noise-audio.pt
  through the draw hook (5-dim latents to rows by the tree's own patchify_video_latents; compared with our own seed-44
  draw: `noise` in scalars.json has equals_our_draw and the sha256 of each).
- Fed if the guard passes (recorded in scalars.json `prompt_fed`): the authors' prompt rows (text-state.pt
  values.prompt_embeds [1,1272,5120] fp32, uploaded as bf16) in place of our text encoder's; guard: shape fits and the median
  row cosine of ours against theirs > 0.9 (job 147 still had the global pcc: refused, see the result), else ours stay.
- Fed if the guard passes (scalars.json `condition_rows`): the authors' 1008 condition rows (forward00.pt x[:, :1008]) in
  place of our VAE encode of the picture; guard: pcc of ours against theirs > 0.9, else ours stay.
- Ours: the picture itself is opened from ex4-first.png (PIL RGB); prompt text sha256 f5588a0c... = the authors' record.
- `T1876_OWN=1` on send turns both guarded feeds off; `T1876_OWN_PROMPT=1` only the prompt feed (= job 147's inputs).

## Packed layout on the device (differs from the brief's guess)
- Device order: text | condition video | audio | target video. Expected rows for this case: text [0,1272),
  condition (start picture) [1272,2280), audio [2280,2636), video [2636,34892). The job checks it against the
  layout's index lists and writes the true ranges to points.json `layout` and scalars.json `layout`.
- The authors' x and v are [condition rows | target rows] (33264 rows): proj_in.pt and v.pt of ours hold the 32256
  target rows only; the condition rows after proj_in are rows [1272,2280) of packed.pt.

## Paths
- Box: `/mnt/raid/smarton/fasth3-t1876/` bin1876/{drive1876.py,devjob1876.sh}, in/{noise-*.pt,record.json,prompt.txt,
  ex4-first.png}, in/ref/{forward00.pt,text-state.pt}, job.env, cwd/, out/dev-f1/ and out/dev-f1-ptext/, each {blocks-f1/,points.json,job.log,
  job.rc,run-*.log,DONE-f1}. Full dumps stay on the box (20 GB each).
- blx04 (small files only: v.pt, va.pt, scalars.json, points.json, job.log, job.rc, run log, markers):
  `/home/smarton/fasth3/data/lightx2v-block-read/dev/dev-f1/` and `.../dev/dev-f1-ptext/`.
- Files in tt-project/t1876/: drive1876.py, devjob1876.sh, send1876.sh, stage1876.sh, back1876.sh, in1876/prompt.txt, NOTES-B.md,
  tmp/ (mk1876.py that built the driver from drive1843.py, lint.txt, sent.log, stage.log).
- Adapter: `/mnt/raid/smarton/fasth3-d30u08/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors`,
  1383677808 bytes; blx04 SHA256SUMS says 97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b; the job
  computes the box file's sha256 into points.json `adapter.sha256` (compare after the job).

## Left
- No second block-range job is needed: one job holds all 50 blocks (108 s).
- Job 152: done, logged, copied back.
- Fed arm (later): put the authors' block-0 inputs under `/mnt/raid/smarton/fasth3-t1876/in/<folder>/` as
  token_refiner.pt [1,1272,7168], audio_proj_in.pt [1,356,7168], proj_in.pt [1,33264,7168] in their order
  [condition | target] (or [1,32256,7168] target rows only: the condition block then stays ours), any float dtype;
  then `bash tt-project/t1876/send1876.sh dev-fed T1876_FEED_PACKED=<folder>` (folder name: lower case, digits, dashes).
