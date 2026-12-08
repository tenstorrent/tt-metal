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
