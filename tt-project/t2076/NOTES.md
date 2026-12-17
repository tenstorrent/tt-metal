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
