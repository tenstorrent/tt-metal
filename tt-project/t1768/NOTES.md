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
