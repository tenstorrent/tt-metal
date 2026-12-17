# t2076 notes (C2S coarse-only speech against dense, HyperFlow-Flash, hedgehog seed 42)

State at 13:15 PST 12-17 (run 8448, after the 3rd compaction).

## Done
- FIRST note sent about 13:10 PST (signal reads of job 432's saved wavs; a recognizer's text judges no word).
  - coarse against dense wav (mid): correlation 0.265; differ from the first audio frames; agree late (0.97 at 9.0-9.5 s).
  - "make": dense voiced 6.36-6.50 s (260-270 Hz, -13..-7 dBFS); coarse -49..-57 dBFS there, no pitch.
  - "instantly" 7.26-7.94 s: both arms near identical, so that defect is dense's own.
  - "carrots": correction for ROWS: dense also has weak noise before the vowel (0.10 s; coarse 0.14 s, word starts 0.12 s earlier).
  - R128 -9.2 LUFS dense / -9.0 coarse; floor dense(task 1870) against dense(job 432): corr 1.0000, 8% gain.
- Listening copies and pictures: /home/smarton/fasth3/private/t2076-c2s-speech/ (SHA256SUMS).
- Saved reads: /home/smarton/fasth3/data/t2076/saved/.
- Found from task 1870's meta: audio sigmas [1.0, 0.934, 0.728, 0.3415, 0.1354, 0.0451, 0]; video [1.0, 0.9827, 0.9146, 0.6748, 0.3852, 0.1591, 0].
  The 2 coarse forwards take the audio to sigma 0.728 (27% of its way) while the video is at 0.915. Coarse video sigmas [1.0, 0.9742, 0.8772].

## Next step
1. Write drive2076.py (my copy of drive2069.py as module + the dump hooks of drive1870.py), job2076.sh, blx04-submit.sh, env2076.yaml, chain2076.sh.
2. `ttp note "scale: ..."`, device-lint, `ttp detach chain2076 --idle-ok "waits on the blx04 broker" -- bash tt-project/t2076/chain2076.sh`.
3. rows2076.py: reads (a)-(e) on /home/smarton/fasth3/data/t2076/out/dump1/dump/<arm>/, floor = task 1870's dump (/home/smarton/fasth3/data/flash-fl-voice-packet/v6/dump).
4. `ttp note "ROWS: ..."`, box-hours, obligation receipt o1132, result.json (cells: saved-files, inputs-forward1, per-forward-distance, earliest-divergence, cause).

## State at 13:27 PST 12-17 (5th compaction)
Done: FIRST note sent about 13:10 PST (saved-file reads, baseline block). Device kit written and checked (bash -n, killscan,
CPU import of the driver against tree 2e7c94ca15d4): drive2076.py (per-forward dumps, files `cN-fNN-{x,xa,v,va}.npy`,
`cN-start-audio.npy`, `cN-final-audio.npy`, `cN-layout-*.npy`, `dump/<arm>/meta.json` with level_calls; arms control, coarse and
the candidate arm audio4 = sound rows held in the coarse forwards and stepped only in the 4 full forwards on the 4-forward audio
grid), job2076.sh (phases dump1 traced / dump0 untraced), blx04-submit.sh (template copy), env2076.yaml, chain2076.sh.
Lint: call it with host `g15blx04` (not `blx04`: that name does not resolve here); the submit script does it itself.
Not yet done: launch `ttp detach chain2076 --idle-ok "waits on the blx04 broker" -- bash tt-project/t2076/chain2076.sh`;
output at /home/smarton/fasth3/data/t2076/out/dump1/ ({arm}-s42.{json,mp4,wav}, dump/<arm>/); done marker
/home/smarton/fasth3/data/t2076/chain2076.done.
Next: rows2076.py (reads a-e: forward-1 inputs across arms; per-forward distance of va/xa, overall and over word frames
make 504-526, carrots 526-554, instantly 581-635; floor = control dump vs task 1870's dump
/home/smarton/fasth3/data/flash-fl-voice-packet/v6/dump/; picture side levels/positions; c0-final-audio vs c1-start-audio),
then `ttp note "ROWS: ..."`, box-hours, obligation receipt o1132, result.json (cells saved-files, inputs-forward1,
per-forward-distance, earliest-divergence, cause; no_push; C2S stays off by default, no default-on follow-up).
Hypothesis to prove: audio sigmas (shift 3) run ahead of video's (shift 12): after the 2 coarse forwards audio is at 0.728,
video at 0.915 dense / 0.877 coarse; coarse forward 2 video level 0.9742 vs dense 0.9827.
Correction for ROWS: "carrots" in dense also has weak noise before the vowel (0.10 s; coarse 0.14 s and 0.12 s earlier).

## State at 13:34 PST 12-17: the dump job's chain is launched, waits its turn on the blx04 broker
- Chain: `ttp detach chain2076` from run 8448 (rc file tt-project/state/runs/8448/chain2076.rc, log
  /home/smarton/fasth3/data/t2076/chain2076.log, done marker /home/smarton/fasth3/data/t2076/chain2076.done). At 13:31 PST the
  lint let task 2069's chain go first (its rows are promised 14:15, ours 14:30); the chain retries its submit every 30 s.
  Job: `job2076.sh dump1 570` (arms control, coarse, audio4; traced), TIMEOUT 600, preemptable. Exit 7 = sent again (max 4).
- After the chain ends: `bash tt-project/t2076/post2076.sh` (CPU, about 1 min; also set as on_pass_cmd) writes
  /home/smarton/fasth3/data/t2076/saved/{rows2076.txt,rows2076.json,rows2076.log,wav2076.txt,dump1.sha256,
  v-rel-per-frame-coarse-control.npy}, listening copies `dump1-<arm>-{full,5.8-8.2s}.wav` in
  /home/smarton/fasth3/private/t2076-c2s-speech/ and regenerates its SHA256SUMS. Both scripts dry-ran clean on saved files.
- Then judge and write: (1) each meta's errors (rows2076.txt, "metas" block); if the traced dump has errors or no forward files,
  rerun with `T2076_CONFIGS=dump0 ttp detach chain2076b --idle-ok "waits on the blx04 broker" -- bash tt-project/t2076/chain2076.sh`
  (check first that chain2076.sh's state/pid files allow a second launch) and `post2076.sh dump0`; (2) wav2076.txt: this job's
  control and coarse wavs against job 432's (same sha256 or corr about 1; rows' `noise_matches_v6` in
  out/dump1/<arm>-s42.json); (3) the table (b, c), the earliest forward over 3x the floor, (a) inputs, (e) the hand-off,
  the "x0 to final" block; (4) audio4: valid only if its call 1 level_calls show the 4-forward audio grid from t=0 and its
  start noise was held (rows2076.txt says); judge it on its own signal reads (wav2076.txt: level, voiced share in the
  windows, the 6.2-7.0 s grid), one seed, a recognizer may only locate words (asr2076.py), never judge them.
- Then: `ttp note "ROWS: ..."` (per-forward table, earliest divergence, cause, candidate fix, wav and dump paths with
  hashes, the carrots-onset correction, one seed, signal reads not a listen, C2S stays off by default);
  `bin/fasth3-box-hours add blx04 2076 <device seconds from the chain log> "per-forward sound dump, 3 arms"`;
  `ttp obligation receipt o1132 "<evidence>"`; `tp-commit --check`; result.json (cells saved-files, inputs-forward1,
  per-forward-distance, earliest-divergence, cause; `message` = the chat deliverable; no_push "drivers, dumps and notes only";
  follow-up: the candidate fix for the C2S code task #2069; no default-on follow-up).

## Findings that need no device (for the ROWS note)
- Dense dump of task 1870 (same noise): corr of the x0 estimate after forward i with the final sound latent:
  make 0.55 0.83 0.95 1.00 1.00 1.00; carrots 0.33 0.63 0.94 1.00 1.00 1.00; instantly 0.51 0.73 0.93 0.99 1.00 1.00;
  all 810 frames 0.49 0.70 0.94 1.00 1.00 1.00. So the words are laid out in forwards 1-3 (audio sigma 1.0, 0.934, 0.728);
  forwards 4-6 only refine. Audio sigmas from the data: 1.0000 0.9343 0.7285 0.3418 0.1357 0.0453 (fit error 0.002).
- Code read of tree 2e7c94ca15d4 (read only): one packed sequence with full self-attention, no cross-attention
  (attention_minimax_h3.py:111), so every sound row attends to every picture token. Coarse stage: the sound rows are
  stepped by `audio_scheduler.window(0, steps)` (pipeline_minimax_h3.py:4999), the first points of the same 6-forward grid;
  the picture's levels are mapped by sigma / (1.5 - 0.5 sigma) (c2s_minimax_h3.py:55-64): 1.0, 0.9742, 0.8772 against
  dense 1.0, 0.9827, 0.9146. `_lowres_handoff` touches only picture rows (Fourier zero-extension, re-noise to sigma 0.9146 with
  the request's own start noise; pipeline_minimax_h3.py:5012-5018, c2s_minimax_h3.py:133-135); the sound continues from 0.728.
  Positions: picture rows are normalised (packing.py:232-239), coarse and full cover the same range, time positions are the
  same; the sound rows' width pin `width_grid[-1]` (packing_ref2va.py:266-270) moves a little with the coarse width grid.
  No existing key scales coarse positions or holds the sound rows in the coarse stage (so the candidate arm is in my driver only).
- So by construction 2 of the 3 forwards that lay out the words run against 32x56 picture tokens at a different picture level,
  and the third (first full forward) against a picture that was just rebuilt from the coarse one. The dumps must show how much
  of the final difference is already there after forward 1 and 2 (x0 corr between arms per word).
