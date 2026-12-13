# Task 1793: Flash reference weights + proof cells (state at 15:17 PST 12-13, run 7079)

Times PST. Run dir tt-project/state/runs/7079. Box: yyz2-d30u08 (lock `yyz2-d30u08`, T=/mnt/raid/smarton/fasth3-d30u08,
own folder Q=/mnt/raid/smarton/fasth3-t1793, ledger entry #10040).

## Done
- source-first (15:03): Hugging Face `VideoRebirthAI/hyperflow-h3-flash`, revision 6834923e1a9c, subfolder `ref2va_bf16`,
  public, not gated, 8 files, 27.9 GB (FILES.ref2va_bf16: sha256 size path). Note to sulphur e701539fb3c9212d (what does
  serving run for Flash + a reference): read, no answer yet.
- Copies: blx04 /home/smarton/fasth3/data/flash/ref2va_bf16, full, checked 12-07 (task 1467); its SHA256SUMS.ref2va_bf16
  equals the source list on all 8 files (checked 15:12). Dev lanes had only fl2va_bf16.
- Staging: pull1793 (detached, public source, no token, 50 MB/s) started 15:04 into
  /mnt/raid/smarton/fasth3-t1793/flash/ref2va_bf16; at 15:12 5 of 6 big files were there. Check:
  `ttp detach --check tt-project/state/runs/7079/pull1793.rc`; done line: `ssh yyz2-d30u08 tail -1 /mnt/raid/smarton/fasth3-t1793/pull.log`
  (`DONE ref2va_bf16: ... 8 of 8 sha256 equal`). /mnt/raid/smarton/fasth3-t1793/flash/fl2va_bf16 is a link to the lane's copy.
- Update of 15:11 (msg 5482) taken: "copy from blx04, no download" came when the pull was on its last file; let it end
  (lane rule: nothing over about 200 MB into blx04's copy queue); proof = TWO cells; window on the box 17:00-18:30 PST
  (told to Quad by the coordinator); fix the Flash line in /home/smarton/fasth3/private/fl2v-ref (TABLE.md, CELLS*).
  Cells now: source-first, copy-sha256, table-line-fixed, proof-voice, proof-pictures, serving-note.
- Lowest ltx-rt commit that loads ref2va_bf16: 4edcce3a91f9. Key: MINIMAX_H3_FLASH_PATH=<folder with fl2va_bf16 and
  ref2va_bf16> (or flash_path=), task ref2va. Tree on the box good for the proof: tree-b5fe2096ada7 on build-a29b7b89691c.
- Obligation o879: this task is a required owner: `ttp obligation progress o879 "<evidence>"` at milestones.

## Proof design (nothing written yet)
- Template: tt-project/t1789/drive1789.py (265 lines; T1789_MODEL em|lx|hf, T1789_ARM fl|st, T1789_MODE ref|fl; refs =
  sheet + anchors first/last; same-noise hook on pm.draw_request_latents) + job1789.sh + send1789.sh + read1789.py.
  Add model `fx`: `MiniMaxH3FlashPipeline.create_pipeline(mesh_device=..., weights_dir=weights_dir("text_encoder","vae","audio_vae"),
  task=<t2va|ref2va>, vae_output_type="yuv420", warmup=False, flash_path=FLASH)`; 6 forwards (num_inference_steps 7); no lora,
  no shifts, no dit_fsdp kwarg (tree default, recorded); env as Flash is served: no MINIMAX_H3_LOWRES_STEPS, no H3_SOL_ATTN,
  MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1, serving's ladder.
- Cell pictures: hedgehog first/last + novel sheet of task 1789 ($T/t1789/in/{sheet.png,first.png,last.png,prompt.txt});
  held = the look at frames 8/24/60/120/180/235 (cat in cell, not in twin, 3 of 3) + fur figure of read1789.py; raw luma
  8/24/120; still flicker (hm.still_flicker).
- Cell voice: task 1783's man scene ($T/in/t1783/frames/man-first.png, man-last.png, prompt = key `man` of
  $T/in/t1783/cases.json; voice $T/t1756/in-man/voiceA-ref-l18.wav, -18.0 LUFS / -6 dBFS); likeness = measure1735.py
  (ECAPA) on yyz2-c31u02, line 0.68; twin = plain first+last on the man scene, same noise.
- First send converts the Flash ref2va weights into a cache leaf (one extra job).

## Next step
1. pull done -> note `STAGED flash ref weights: ...`; ledger #10040 stays.
2. RULE.txt (before any clip), drive1793.py, job1793.sh, send1793.sh, CPU self-test; stage to Q.
3. Device jobs in the 17:00-18:30 PST window under the box lock, detached; reads; notes ROWS/PATHS; table fix; note to sulphur.

## State at 15:22 PST (4th compaction)
Done since 15:17:
- Pull finished 15:15 PST: yyz2-d30u08:/mnt/raid/smarton/fasth3-t1793/flash/ref2va_bf16, 27.9 GB, 8 of 8 sha256 equal
  to the source list and to blx04's own SHA256SUMS.ref2va_bf16. STAGED note posted; ledger entry 10040;
  obligation o879 progress recorded. `MINIMAX_H3_FLASH_PATH=/mnt/raid/smarton/fasth3-t1793/flash` (fl2va_bf16 there is
  a link to the lane's copy).
- Templates read in full: tt-project/t1789/drive1789.py + job1789.sh (pictures cell with the novel sheet, same-noise
  hook, no wav kept), tt-project/t1785/drive1785.py lines 680-803 (resumable leaf writer `_publish_resumable`,
  load guard `_load_model`).
- Box cache: `transformer_resident_adaln_flash_fl2va_bf16_914cbb9c38f9` exists; no Flash ref2va leaf: the first
  ref2va load converts about 28 GB (time unknown): the driver gets the resumable writer, as a `build` send first.
Open: RULE.txt (before any clip), drive1793.py, job1793.sh, chain; table fix in private/fl2v-ref; note to sulphur.
Window on the box told to Quad: 17:00-18:30 PST. This run ends about 16:57 PST: launch the chain detached, hand off waiting.
Exact next step: write RULE.txt and commit; then drive1793.py from drive1789.py (model fx, cells voice + pictures).

## State at 15:27 PST (5th compaction)
- Serving's rule for Flash, read from /home/smarton/sulphur/ltx-server/ltx_server/h3.py (a1baa0f1a, read only):
  FLASH_MODES h3-hyperflow-flash (fl2va DiT, speed defaults on) and h3-hyperflow-flash-r2v (ref2va DiT, off keys
  MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0); fsdp off for both (DIT_FSDP_MODES holds only h3-hyperflow-r2v); 6 forwards.
- Decided build of the proof: RULE.txt (this commit). Order update o879 (msg 5496) acknowledged, no change of plan.
- drive1793.py / job1793.sh: raw copies of task 1789's (renamed), being rewritten for Flash (cells voice + pics,
  resumable leaf writer from tt-project/t1785/drive1785.py:680-803, sound kept as wav).
- Next: finish driver + job + chain, bash -n / py_compile / killscan, stage to yyz2-d30u08:/mnt/raid/smarton/fasth3-t1793
  (bin/, in/), fix the Flash line in private/fl2v-ref, note to sulphur, launch the chain detached for 17:00 PST, hand off waiting.

## State at 15:48 PST 12-13 (8th compaction: hand-off `waiting` on the sender)

Done in this run:
- source-first, copy-sha256 (see above; STAGED note; ledger entry 10040).
- Proof scripts committed: drive1793.py, job1793.sh, send1793.sh (6ee3d2902f56, bb6c6a804d84), collect1793.sh.
  The cell is built as serving's `h3-hyperflow-flash-r2v` rule (ltx-server h3.py at a1baa0f1a): task ref2va on
  ref2va_bf16, fsdp off, MINIMAX_H3_LOWRES_STEPS=0, H3_SOL_ATTN=0, 6 forwards; the twin is plain Flash first + last
  (task t2va, fl2va_bf16, the tree's speed defaults, fsdp off). Both: DYNAMIC_LENGTH=0, LTX_TRACED=1, 10 s 1344x768.
- Inputs on the box: /mnt/raid/smarton/fasth3-t1793/in/voice (task 1783's man scene: first.png, last.png, prompt.txt
  equal to cases.json `man`, voice.wav = voiceA-ref-l18.wav, 6.4 s stereo 32 kHz) and in/pics (task 1789's case:
  first, last, prompt, sheet.png with the cat that is in neither picture); all pictures 1344x768; sha256 list
  in/SHA256SUMS.in.
- No-device check on the box at 15:43 PST under the lock (collect1793.sh): 1 test collected; the voice decodes
  ([2, 204000] at 32000); the three reference objects build; the leaf writer hook is in place; forwards 6. CHECK OK.
- Sender launched 15:42 PST, detached: `ttp detach send1793 ... -- bash tt-project/t1793/send1793.sh chain voice pics`.
  It sends nothing before 17:00 PST (epoch 1797210000) and nothing new after 19:20 PST (1797218400). Voice: up to 6
  sends (the first ref2va load writes a 28 GB cache leaf, resumable over sends: job rc 7 = send again); pictures: up to 3.
  Log: tt-project/state/runs/7079/send1793.log; rc file: .../7079/send1793.rc.
  Per job: /home/smarton/fasth3/data/flash-ref-weights/jobs/t1793-<cell>-<n>.{log,res,occ}; results:
  /home/smarton/fasth3/data/flash-ref-weights/out/<cell>/<ref|fl>/{results.jsonl,setup.jsonl,run-*.log,s<seed>/audio.wav}.
  frames.yuv stay on the box: /mnt/raid/smarton/fasth3-t1793/out/<cell>/<mode>/s<seed>/frames.yuv.
- table-line-fixed (15:46 PST): /home/smarton/fasth3/private/fl2v-ref/TABLE.md, 5 places (Flash voice / pictures / video
  lines and point 5); old file kept as /home/smarton/fasth3/private/flash-ref-weights/TABLE.fl2v-ref.before-1793.md.
  The CELLS files had no such line. The rows go into the table at the wake.
- Serving's reply 4cdf86fcdc721585 (data): its Flash weights (52 GB, text + reference) sit in
  /home/sulphur/models/hyperflow-flash/ on f201, f202, f301, f302, blx04; a Flash job with a reference today runs dense
  attention on the text weights; its ref2va path reaches no box before a move on cs04 planned for 19:00 PST.
  The coordinator: answer serving again only with the staged path and the rows (one note, at the wake).

Exact next step (the wake, when `ttp detach --check tt-project/state/runs/7079/send1793.rc` passes):
1. `tail -40 tt-project/state/runs/7079/send1793.log`; `cat /home/smarton/fasth3/data/flash-ref-weights/jobs/*.res`.
   - `END chain over`: go to 2.
   - `END chain stopped` (job rc 4 or none: chips or a hung job): quote the job log's last 20 lines and first error
     line; one urgent note to Quad; nothing more on the box until Quad's word.
   - `END window over` or voice used its 6 sends with rc 7: one note to Quad with the new time, then send again with
     `T1793_OPEN=<now> T1793_CLOSE=<epoch>` (a cell whose .res files all read 7 needs a longer list in `sends_of`).
   - a `failed` file in out/<cell>/<mode>: read error.txt there; fix the driver, remove `failed`, send again.
2. Reads (RULE.txt): noise shas equal cell/twin (results.jsonl `noise`); runs N of 3; voice likeness per seed with
   tt-project/t1735/measure1735.py on yyz2-c31u02 at nice 19 (as tt-project/t1785/spk1785.py; line 0.68, above the
   twin); LUFS, peak, clipped share; pictures: frames 8/24/60/120/180/235 looked at (cat in the cell, not in the twin),
   fur figure (tt-project/t1789/read1789.py:81-121) first pass only; raw luma at frames 0/8/24/120 (`y` in each row)
   against the start picture, last frame against the last picture, under the head line 'luma lines are read on raw
   clips; the serving host corrects them for users'; still flicker (read1789.py:148) on the box when no device job
   holds the lock; seconds beside the twin (`wall_s`, `load1`, `seq` padded length). The cell runs with the speed
   defaults off and the twin with them on (serving's rule), so the seconds difference holds both: say so.
3. Notes: `ROWS flash + voice: ...`, `ROWS flash + pictures: ...`, `PATHS flash refs: ...`; pages under
   /home/smarton/fasth3/private/flash-ref-weights/; rows into fl2v-ref/TABLE.md; one note to sulphur (staged path
   yyz2-d30u08:/mnt/raid/smarton/fasth3-t1793/flash/ref2va_bf16, 27.9 GB, sums file beside it, lowest ltx-rt commit
   4edcce3a91f9, the rows; nothing needs staging on its hosts; ends '[Authored by AI]'); `ttp obligation receipt o879`.
4. Final result.json: cells source-first, copy-sha256, table-line-fixed, proof-voice, proof-pictures, serving-note;
   the verdict, gap, reconcile and model-card lines; no_push; the public pull finished before the 'no download' order
   reached it (checked 8 of 8 against blx04's own copy) said plainly.
