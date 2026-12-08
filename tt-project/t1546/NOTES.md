# Task 1546 notes (run 5855)

Done: step 1 (OPTIONS.md, the list of decode options). Chunk-join fix = 988af3f8762d + 1f60777b73a1, in task 1513's tree.
Facts for the job:
- Tree /home/smarton/fasth3/data/t1437/tree-f0920c13c067 (VAE code = ltx-rt 1c36a9150127), build worktree t1140-land: no build needed.
- 1513's O job (broker job 125): load about 2.5 min, first decode 23.7 s cold, then 0.50 s; control crc32 of the reference latent's
  decode 02a7562c (/home/smarton/fasth3/data/t1513/out/O/reflat-decoded-ours.yuv), rows_sha256 3b83d2f7b47b04ae.
- Reference clip /home/smarton/fasth3/private/mystic-ref/clips/ref-s44.mp4 (text 0.3920, leaves 0.2520); B 0.4205 / 0.2555.
- Second latent: /home/smarton/fasth3/data/t1513/out/O/s44.latent5d.npy; authors' decode frames 0-48
  /home/smarton/fasth3/data/t1513/A/A-s44-f0-48.mp4 (frames 24-48: A 0.3955 text, our decode O 0.4151).
- float decode of a yuv pipeline returns RGB in [-1,1] unclamped: uint8 = round(clip((x+1)/2,0,1)*255).
- Decoder rebuild for hifi4: vae.decoder.deallocate_weights(); vae.decoder_matmul_fidelity = HiFi4; vae.decoder = vae._make_decoder();
  vae.decoder.register_eviction_hook(vae._release_decode_caches); vae.modules = (decoder, image_encoder, video_encoder) non-None.
  vae._release_decode_caches() between switches.
Next: RULE-1546.txt (sha256) before any clip; then run1546.sh + drive_t1546.py + chain1546.sh, device-lint, submit job 1.

## State at 18:25 EST 12-08 (after the 5th compaction of run 5855)
- Done: step 1 (OPTIONS.md), step 2 (RULE-1546.txt, sha256 5f29ddcf6656ebd3b2f41ab0b73a746de2568006245fea9b4bc88c2de8d7cbfb; never rewritten; additions go in RULE-1546-ADDENDUM.txt with its own sha256).
- Found in the code: the tile overlap is set per request (`pipeline._set_decode_tile_overlap` -> `vae.set_decode_tile_overlap`), not at load. A decode-only driver must call `vae.set_decode_tile_overlap(32)` to be as served; the crc32 02a7562c of the `served` arm proves it.
- Float output on blx04 (one host): strips stitch with a float readback, cross-fade in time in float on the host (no yuv kernel, no truncation, no uint8 join).
- Job 1 files (this folder): run1546.sh (copy of run1513.sh, names changed, label O = the load of 1513's arm O), drive_t1546.py (no clip rendered; arms in the rule's order, each decoded twice), chain1546.sh (chain_job, at most 2 jobs), blx04-submit.sh (the template). Output /home/smarton/fasth3/data/t1546/out/O: `<arm>.yuv` or `<arm>.f32.npy`, `<arm>.json`, arms.jsonl, run.log.
- Next: write the driver and chain, `run1546.sh O check <arms>`, the T1546_COLLECT=1 collect, device-lint, box health, `ttp detach chain1546 --idle-ok "waits on the blx04 broker"`, then hand off waiting. After the job: post1546.sh (encodes, host splits, table1546.py, difference videos, crops) into /home/smarton/fasth3/private/mystic-ref/decode/.

## State at 18:20 EST 12-08: job 1 submitted

- Rule addendum (written before any clip): `/home/smarton/fasth3/private/mystic-ref/decode/RULE-1546-ADDENDUM.txt`,
  sha256 36da0b6a71707165392d58b9dc7ad1b0b37f7a389e926f3fc4e2de7006d683a0 (copy here).
- Job files committed in 4532cc49eadd: `drive_t1546.py` (one load as arm O of task 1513, then the arms in order
  served, served2, float, o-served, o-float, ov64, hoststitch, gather, nopack, nobeside, neighbor, hifi4; each arm
  decoded twice; a kept arm has `<arm>.json`), `run1546.sh`, `chain1546.sh` (2 jobs at most), `blx04-submit.sh`.
  CPU-only checks passed: `run1546.sh O check ...` and `T1546_COLLECT=1 run1546.sh O 570 ...`.
- Chain `O` launched 18:17 EST with `ttp detach chain1546` (run 5855): blx04 broker job 256 (O.1).
  Chain files here: `O.log`, `O.results`, `O.state`, `O.done` (rc when the chain ends).
  Finish check: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/5855/chain1546.rc`.
- Output: `/home/smarton/fasth3/data/t1546/out/O/` (`<arm>.yuv` 107 frames planar yuv420 1344x768, or
  `<arm>.f32.npy` float RGB (1,3,107,768,1344) in [-1,1]; `<arm>.json`, `arms.jsonl`, `setup.jsonl`, `run.log`).
- If the job kept only part of the plan (exit 7) the chain submits job 2 for the rest: then no job is left for a
  combined arm (the spec's cap is 2 jobs).
- Next: `post1546.sh` (encodes, host-side splits of the float arm, difference videos, crops) and `table1546.py`
  (flick text/leaves frames 24-106, Laplacian variance of the text window, mean luma; verdicts by RULE-1546.txt),
  everything under `/home/smarton/fasth3/private/mystic-ref/decode/`; then the stop check and the hand-off.

## State at 18:27 EST 12-08: post script ready, job 256 still queued

- `post1546.py` (this folder) is written and self-tested: its `measures` gives text 0.3920 / leaves 0.2520 for ref-s44.mp4 and
  0.4205 / 0.2555 for t13-B-s44.mp4 (ROWS-1513's numbers); sharpness of the text window 167.72 (ref) and 169.80 (t13-B); mean luma
  118.92 and 118.84. The encode routes (rgb24, host yuv rounded, host yuv truncated) and the difference / pair videos ran on 4 frames.
  Host truncation alone lowers the mean grey by about 0.6 level (self-test).
- Next step, once chain O has ended (`ttp detach --check tt-project/state/runs/5855/chain1546.rc`; a later run: read `O.results`,
  `O.done` and `/home/smarton/fasth3/data/t1546/out/O/arms.jsonl`):
  1. a failed job: quote its last 20 log lines and first error line (`tt-device-mcp logs -j <id>`), then decide on job 2 (cap 2 in all).
  2. `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1546/post1546.py` -> clips, `ROWS-1546.txt` and verdicts
     under /home/smarton/fasth3/private/mystic-ref/decode/. A float arm is judged by its `-rgb` row.
  3. stop check by RULE-1546.txt. If an arm PASSes: rerun with `second` (frames 24-48 of the second latent against A-s44-f0-48.mp4).
  4. method videos: rerun with `pairs:served,<each arm that MOVES or PASSes>` (colour over difference x8 in diff/, text window 2x of
     ref | served | arm in pairs/); look at them and at the frame-48 PNG before quoting a number.
  5. hand-off: result.json with `message`, cells, no_push; `ttp obligation receipt o569` once the table and pairs exist and are checked.

## State at 18:45 EST 12-08 (run 5875)
- Job 1 (blx04 broker job 256) is read: table `/home/smarton/fasth3/private/mystic-ref/decode/ROWS-1546.txt`. Only `hifi4`
  (OPTIONS.md row 9: decoder matmul and SDPA fidelity HiFi4, key `H3_VAE_DECODER_MM_FIDELITY=hifi4` at load, off value unset)
  PASSes: sign-text flicker 0.3990 (+1.8 % over the authors' decode 0.3920; served 0.4205, +7.3 %), leaves 0.2515 (served 0.2555),
  sharpness 167.23 (ref 167.72), luma 118.65 (served 118.84). float, ov64, hoststitch, neighbor: each under 1 point; gather, nopack,
  nobeside: the served bytes. Stop check: does not apply (one arm PASSes).
- Decode seconds from job 256's own lines (one pair of decodes, host load1 about 40: a reading, not a timing): warm wall 0.698 s
  (served 0.553 s), profile total 0.6875 s (0.5083 s), device part 0.2325 s (0.2318 s); first decode after the rebuild 6.69 s.
- Remark: the addendum's text says "written 18:30 EST 12-08"; its file time is 18:10 EST and job 256 was submitted 18:17 EST.
  The file is sha-pinned and not edited.
- Job 2 (the last allowed; commit 49043d1ce430): chain `P`, label `P`, plan `served,o-served,hifi4,o-hifi4,hifi4-float`, timeout 252 s
  (job 1 ran 167.9 s, plus half), output `/home/smarton/fasth3/data/t1546/out/P`. Launched 18:37 EST with
  `ttp detach chain1546P --idle-ok "waits on the blx04 broker" -- env T1546_TIMEOUT=252 bash tt-project/t1546/chain1546.sh P P <plan> - 1`:
  blx04 broker job 263. Finish check: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/5875/chain1546P.rc`.
- Method pictures made (first latent): `decode/diff/t46-{served,hifi4}-stack.mp4`, `decode/pairs/t46-text-ref-served-hifi4.mp4`
  with `-f48.png`, and `decode/pairs/t46-map-hifi4.png` (`map1546.py`: per pixel the time-mean of the flick measure; served minus ref
  is red on the letter edges, hifi4 minus ref is mixed, hifi4 minus served is blue on the letters; 56 of 82 frame steps lower than served).
  In one frame and in the x8 difference video the three clips look alike: the effect is 0.02-0.03 grey levels.
- Next step once chain P has ended: `tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1546/post1546b.py`
  (appends the job 2 section to ROWS-1546.txt), then `map1546.py o-hifi4 /home/smarton/fasth3/data/t1513/A/A-s44-f0-48.mp4
  <decode>/clips/t46-o-served.mp4 <decode>/clips/t46-o-hifi4.mp4 24 49`, look at the map, then the hand-off (result.json: the
  option, key, off value, rows, seconds, the rule's sha256, chunk-join fix 988af3f8762d + 1f60777b73a1; a follow-up for the landing).

## State at 18:46 EST 12-08 (run 5875): job 2 read, hand-off next
(The heading above, "18:45 EST", was written a few minutes early, about 18:38 EST, while job 263 was queued.)
- Job 2 (blx04 broker job 263, 18:39-18:41 EST, 96.3 s, exit 0; the second and last allowed job) is read:
  `post1546b.py` wrote the section `===== job 2 (label P) =====` of `decode/ROWS-1546.txt`.
- Bytes come back in a second process: served crc 02a7562c, o-served e9df60f2, hifi4 d1e73dfa are job 1's.
- Second latent (task 1513's device latent of arm O, seed 44, frames 24-48) against the authors' decode A (text 0.3955, leaves 0.2748,
  sharp 165.32, luma 119.97): o-served text 0.4151 (+5.0 %), leaves 0.2795, sharp 167.89, luma 119.92; **o-hifi4 text 0.3885 (-1.8 %),
  leaves 0.2797 (+0.0002 over o-served), sharp 165.30, luma 119.71: PASS, the leaves inside the first latent's 0.5 % allowance only**
  (the rule's words are "leaves not raised"; with no allowance 0.2797 > 0.2795 by less than one part in a thousand).
- The one combined arm, HiFi4 + float output, first latent: rgb text 0.3940 (+0.5 %), leaves 0.2484, sharp 164.71, luma 118.77; its warm
  decode reads 1.6-1.9 s: a reading, not proposed.
- Decode seconds, warm, 4 s clip, from the jobs' own lines (host load1 40-57: a reading, not a timing): profile total served 0.5083 /
  0.5087 / 0.5092 s, HiFi4 0.6875 / 0.6876 / 0.6938 s; job 1's other served-decoder decodes read 0.5065 (served2) and 0.5362 s (o-served): +0.15 to +0.18 s a decode; wall 0.70-0.75 s against 0.55-0.58 s. First decode
  after the rebuild 6.7 s (job 1) and 2.5 s (job 2).
  CORRECTION of the 18:45 section: job 1 showed the device part equal (0.2325 against 0.2318 s), job 2 shows 0.2602 against 0.2353 s with
  the rest in `readback_join` (0.3455 against 0.1811 s). The phases are `device_synced False`, so the split between device and host is
  not known; only the +0.18 s total stands. The 10 s clip was not decoded.
- Luma: HiFi4 reads about 0.2 grey levels under served on both latents (118.65 against 118.84; 119.71 against 119.92; the authors'
  118.92 and 119.97). Inside the rule's 0.5; cause not read.
- Maps (`map1546.py`): `decode/pairs/t46-map-hifi4.png` (first latent: text frame steps lower than served 56 of 82),
  `t46-map-o-hifi4.png` (second: 21 of 24; served above A in 18 of 24, o-hifi4 above A in 10 of 24; 58 % of text pixels lower than
  served; by eye the signed panels are a red-blue mix with more blue on the letters in the arm-minus-served panel: a faint effect),
  `t46-map-hifi4-float.png`. Difference stacks: `decode/diff/t46-{served,hifi4,o-served,o-hifi4}-stack.mp4`.
- Left: the hand-off only (result.json of run 5875). No device job is left to this task (2 of 2 used). No landing here: the
  follow-up names the default-on change (HiFi4 decoder matmuls, key `H3_VAE_DECODER_MM_FIDELITY`), with background rows.
- Whole device clip (O latent, frames 24-106) against the authors' whole clip (not a rule row; table's last lines): sign text +15.3 % (served
  decode) to +9.9 % (HiFi4), leaves +13.4 % to +11.0 % (0.2857 to 0.2797), sharp 170.02 to 167.50, luma 119.20 to 118.98. Map
  `decode/pairs/t46-map-o-hifi4-whole.png`: text lower than served in 56 of 82 frame steps, leaves 51 of 82.
- One frame (36) of the second-latent difference stacks, served beside HiFi4, text window: alike by eye (`tmp/o-stack-f36.png`, not kept).
- The chat message draft: `tmp/message.md` (checked with `ttp links --file`).
