# t1066 final message draft (timing part; superseded by ANSWER.md, which final1066.py writes from its MESSAGE text)

Written 20:10 PST 11-30 so the last wake only fills the quality lines. Numbers: table1066.py over jobs 785, 788, 792, 795.

## Answer first
- 8 forwards with Sol cannot keep up with a 10 s start + last-frame clip on one box: 14.86 s of device time a clip on blx04
  (about 14.5 s as served: my driver's audio decode is untraced, 0.39 s against 0.06 s), 4.5-4.9 s longer than the clip plays.
  All dense: 17.46 s. Sol saves 2.59 s.
- With the cuts measured here (2 dense forwards -0.24 s, VAE overlap 32 -0.12 to -0.16 s) it is about 14.5 s; with the cuts
  only sized (1 dense forward about -0.46 s more, low-res first forwards about -1.0 to -1.2 s, not built, no code path on jobs
  with frames) about 12.8-13.0 s if they add up. It would need about 1.0 s a forward; today 1.86 s dense, 1.38 s sparse.
- 4 forwards with Sol is the only setting that fits: 9.29 s here (9.06 s as served, task #1065), 0.7-0.9 s spare a clip.

## Times (Mystic 0.25 v1tm025, 1344x768, warm, blx04 through its broker, ltx-rt 8f79ff9811f4, 4 clips an arm after a warm-up clip, export not included)
export: times are device and host seconds of the request without the export; measures on x264 qp 0 (lossless); playable clips
and pairs are the /v1 export (x264 ultrafast crf 20, no sharpen).

Start + last frame, 10 s, rung 77824 (serving's):
- fl8-dense (attention dense, per-request H3_SOL_DENSE_JOB=1): 17.46 s (17.24-17.77) = text 0.49 + frame 0.14 + set-up 0.14 + 8 x 1.867 + 0.02 + audio 0.39 + video decode 1.28 + rest 0.07
- fl8-sol3 (Sol dddsssss, served env): 14.86 s (14.79-14.93) = 0.36 + 0.12 + 0.14 + 3 x 1.861 dense + 5 x 1.382 sparse + 0.02 + 0.39 + 1.28 + 0.06; saves 2.59 s
- fl8-sol2 (Sol ddssssss, worker env H3_SOL_DENSE_STEPS=2): 14.62 s (14.35-14.92) = 0.49 + 0.14 + 0.15 + 2 x 1.855 + 6 x 1.395 + 0.02 + 0.38 + 1.28 + 0.08; saves 2.84 s against dense, 0.24 s against sol3
- fl8-sol3-v32 (Sol dddsssss, worker env H3_VAE_TILE_OVERLAP=32): 14.74 s (14.69-14.80); video decode 1.28 -> 1.12 s; saves 0.12 s against fl8-sol3 (0.16 s in the decode)
- fl4-ctl-10s (4 forwards ddds, Sol, as streamed): 9.29 s (9.22-9.36) = 0.35 + 0.12 + set-up 0.12 + 3 x 1.862 + 1 x 1.383 + 0.02 + audio 0.37 + decode 1.28 + rest 0.06
- fl4-v32-10s (same, H3_VAE_TILE_OVERLAP=32): decode 1.28 -> 1.11 s on every clip (0.17 s saved); clip mean 9.40 s (9.12-9.75) carries one clip with a slow forward (c4-s42: 2.50 s against 1.86 s) and one with a slow prompt encode (c1-s42: 0.70 s against 0.36 s); neither is the decode
Start + last frame, 4 s, 4 forwards Sol ddds, rung 38912 (alley clip 36864):
- fl4-ctl-4s: 4.23 s (4.21-4.24, n=3; its alley clip compiled programs, 10.46 s, left out) = text 0.37 + frame 0.13 + set-up 0.10 + 3 x 0.673 + 1 x 0.569 + 0.02 + audio 0.39 + decode 0.60 + rest 0.03
- fl4-v32-4s: decode 0.60 -> 0.51 s on every clip (0.09 s saved); clips 4.95 (one forward 1.49 s against 0.67 s), 4.08, 4.12, 3.93 s
Start frame only, 10 s, 8 forwards (rung 76800 in my jobs; serving pads these to 75776, 1.3% fewer rows):
- s8-dense 16.82 s (16.70-17.00) = text 0.32 + frame 0.06 + set-up 0.13 + 8 x 1.819 + 0.02 + audio 0.40 + decode 1.28 + rest 0.06
- s8-sol3 14.25 s (14.09-14.61) = 3 x 1.811 dense + 5 x 1.293 sparse + the same stages; saves 2.57 s
- s8-sol2 13.97 s (13.64-14.41) = 2 x 1.809 + 6 x 1.325 + stages; saves 2.85 s against dense, 0.28 s against sol3
Residue of every sum: within 0.01 s.

## Settings sulphur would send
- 8 forwards with Sol: send no H3_SOL_DENSE_JOB with the request (the server sends H3_SOL_DENSE_JOB=1 on 8-forward jobs today).
- 2 dense forwards: worker env H3_SOL_DENSE_STEPS=2 today; per request H3_SOL_DENSE_STEPS_JOB=2 once ltx-rt 4366b7002057 is deployed (not in my jobs' tree).
- VAE overlap 32: worker env H3_VAE_TILE_OVERLAP=32, read at model load (not per request).

## Not runnable: no code path
lowres1-10s, lowres2-10s, lowres1-4s, lowres2-4s, sol8-lowres2-10s: the pipeline's low-res first stage refuses any job with a
start or last frame. Sized from code (not built, by the coordinator's order): one file (pipeline_minimax_h3.py), about 100-130
lines plus about 100 lines of tests; estimate 1.0-1.2 s saved of the 9.3 s clip with 2 low-size forwards, not measured.
Not run for the job cap (4 jobs): H3_VAE_DECODER_MM_FIDELITY=lofi.

## Gap
- 10 s clip, 4 forwards Sol: 9.29 s here (9.06 s as served, task #1065) against 10 s of clip (0.7-0.9 s spare) and the 3.7 s target (5.4-5.6 s over).
  Open cuts: 1 dense forward 0.95 s (measured, task #1065; 2 dense forwards 0.52 s); VAE overlap 32 0.17 s (measured here);
  low-res first forwards about 1.0-1.2 s (estimate, not built); decode of clip N under clip N+1's forwards at most 0.1 s
  (task #1067: no useful overlap on one box). All together about 2.2 s if they add up: about 6.9-7.1 s, 3.2-3.4 s left to 3.7 s.
- 10 s clip, 8 forwards Sol: 14.86 s; see the answer.

## Quality (to fill): per arm PASS / MISS / OPEN by RULE.txt on 4 clips (3 prompts), each miss with its number;
the look was by AI on stills and sheets, not on playback. Pairs and index: /home/smarton/fasth3/private/streaming/cuts/index.html

## result.json fields
no_push: "measurement and look only; nothing lands from this task"
cells: dense8-10s, sol8-10s, sol8-dense2-10s, vae-switches (overlap 32 at 10 s and 4 s; lofi not run)
cells_unrunnable: lowres1-10s, lowres2-10s, lowres1-4s, lowres2-4s, sol8-lowres2-10s: "not runnable: no code path"
followups: (1) low-res first forwards on start-frame and start+last-frame jobs behind a switch, off by default (code, tt-metal ltx-rt; the size above);
(2) the lofi VAE decode arm (H3_VAE_DECODER_MM_FIDELITY=lofi) on the same clips, one blx04 job; (3) for an arm that passes: the proposal to turn it on
(cells, setting, off switch), after a wider seed check (the low-res cut passed 5 seeds and failed 20); (4) a dense 8-forward 4 s reference if the
background measure is wanted on 4 s clips.
obligation: ttp obligation receipt o350 "<evidence>" once the message exists and is checked.
