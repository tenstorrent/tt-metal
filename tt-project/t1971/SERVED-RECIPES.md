# Task 1971: which recipe each served ErosMax and Mystic form gets (read of 2026-12-16 07:00 PST)

Sources: serving's checkout /home/sulphur/ltx-server at 998618dae9 (read only: `ltx_server/h3.py`, `config.py`,
`fleet.py`), sulphur's note 6b00783434aeac73 (agrees, one addition below), our tree origin/ltx-rt
`models/tt_dit/pipelines/minimax_h3/policy.py` and `pipeline_minimax_h3.py`.

ErosMax = mode h3-10eros-max (file v1t), worker env H3_SOL_ATTN=0 (dense), upscaler loaded. K = MINIMAX_H3_.
Two-pass = N small forwards at 896x512, learned upscaler, M full forwards at 1344x768; `num_inference_steps = N + 1`.

| Form | Forwards | Sampler | Sizes | Keys serving sets per request | Row in our tree |
|---|---|---|---|---|---|
| ErosMax web / v1 default (quality unset; steps unset or picker 8): text, start picture, start + last | 8 small + 3 full | LCM | 1344x768 at 4, 5, 6, 8, 10, 15 s | K SAMPLER=lcm, LOWRES_SCALE=2/3, LOWRES_UPSCALE=learned, LOWRES_STEPS=8, REFINE_STEPS=3; PROMPT_KEYFRAMES=0 for a start picture, 1 for start + last and text; H3_SOL_DENSE_JOB=1 on text over 6 s (no effect under H3_SOL_ATTN=0) | policy.PROMPT_TEXT_ONLY[EROS_MAX_V1_TURBO] `((1344, 768), None, ("first",), 8, 8, 3, "lcm")` for the start picture; start + last and text have no row (env only) |
| ErosMax picker 4 (steps 4, quality unset): same kinds | 4 small + 3 full | LCM | same | same with LOWRES_STEPS=4; PROMPT_KEYFRAMES=1 | `((1344, 768), 10, ("first",), 4, 4, 3, "lcm")` (start picture, 10 s) |
| ErosMax quality 'fast', start picture or start + last (h3.py:777 stream_two_pass_job) | 3 small + 1 full | Euler | 1344x768 | K SAMPLER=euler, LOWRES_SCALE=2/3, LOWRES_UPSCALE=learned, LOWRES_STEPS=3, REFINE_STEPS=1; PROMPT_KEYFRAMES=1 | `((1344, 768), 10, ("first", "last"), 3, 3, 1, "euler")` |
| ErosMax stream clip, start picture or start + last (box option LTX_H3_STREAM_TWO_PASS not 0; unset is on) | 3 small + 1 full | Euler | 1344x768 | the same keys; PROMPT_KEYFRAMES=0 for first + last at 1344x768 (STREAM_PROMPT_KEYFRAMES_SIZES) | the same row |
| ErosMax stream clip, text, or a box with the option at 0 | one pass, 4 | Euler | full size | LOWRES_STEPS=0 | `((1344, 768), 10, ("first", "last"), 0, 4, 0, "euler")` |
| ErosMax quality 'fast', text (my code read; sulphur's note does not name it) | 4 small + 3 full | LCM | the two-pass shapes | as picker 4 | none |
| ErosMax quality 'high' | one pass, 4 | Euler | full size | LOWRES_STEPS=0 on the listed cells | none |
| ErosMax portrait, square, other lengths | one pass, 8 (or 4) | Euler | as asked | - | none |
| ErosMax reference and voice jobs | one pass | Euler | - | - | not this task |
| Mystic (h3-10eros-max-mystic, fused file; worker env H3_SOL_ATTN=1, TAU 1.13, DENSE_STEPS 3, ADALN_PRECOMPUTE_ROWS=160) | one pass, 8 (4 on picker 4, a quality or a stream) | Euler | as asked | - | SOL_DEFAULT_ON_WEIGHTS v1tm / v1tm025 |
| Mystic as adapter on the full file (4 small + 3 full) | 4 + 3 | LCM | ErosMax's shapes | TWO_PASS_ENV, LOWRES_STEPS=4 | PROMPT_TEXT_ONLY[EROS_MAX_V1_TURBO_MYSTIC_025]; **fleet feature mystic_lx is off on every box (h3.py:664): test-labelled jobs only** |
| 2 + 2 and 3 + 2 splits (LCM, REFINE_STEPS=2), Mystic two-pass 5 s and 10 s | - | LCM | 1344x768 | - | **test jobs only (fleet feature turbo_split "is on no box", test options fh2p2 / fh3p2)** |

## (a) Is the cell measured for the 8.0 s target served?

No. 'ErosMax plain fast first + last 10 s' of tasks 1954, 1962 and 1965 is 3 small + upscale + 2 full, LCM: serving's
'3+2' split recipe. turbo_split is on no box; only test jobs (fh3p2) get it. The 8.0 s rows (1954: 8.45 s; 1962:
8.711 -> 8.574 s; 1965: 8.622 -> 8.320 s and 8.527 -> 8.216 s) were measured on a test recipe.

## (b) What a 'fast' first + last 10 s request and a stream clip get: 3 small + 1 full, Euler

Seconds on record (both before this week's cuts, both on a loaded box, marked not clean):
- task 1936, 12-15, yyz2-c21u08 broker job 207: 6.40 s a clip (small forward 0.706 s, full pass 2.1 s, decode 1.09 s), load 17-18.
- task 1923, 12-14, broker job 410, tree 03e000630779: 6.23 s (small stage 2.42 + upscale 0.35 + full 2.19 + decode 1.27), load 11-18, 1350 MHz.
None on a tree at or past a4828ebf596f: an arm of 6 timed clips goes in my first blx04 job.
So the served fast recipe is about 6.2-6.4 s, 1.6-1.8 s under the 8.0 s target.

This week's cuts on it:
- a4828ebf596f (start noise on a host thread): acts (any sampler); 0.032 + 0.066 s on the 3 + 2 profile of task 1954, so about 0.10 s (estimate, not measured on 3 + 1).
- 30858a50f7c5 (the LCM step's noise drawn during the forward): does not act (Euler adds no noise).
- bf22c029ac1b with 7e0d7e11c5af (short reference buffer): does not act (reference jobs only).
- d2770f22abba (LCM step on the device): does not act (Euler).

The web default, 8 + 3 LCM: no record on a tree at or past a4828ebf596f; about 14 s by per-step times (estimate);
measured in the first job. Cuts: a4828ebf596f acts; 30858a50f7c5 acts (10 LCM steps add noise); d2770f22abba acts with
its switch on, about 7 x 0.09 + 2 x 0.07 = 0.77 s a clip (estimate from task 1965's per-step rows; this task measures it).

## (c) Where the Euler step runs

On the device already: pipeline_minimax_h3.py, untraced loop, `if lcm_rows is None:` branch: `ttnn.multiply_` and
`ttnn.add_` on the held video and audio rows, no read-back. There is no host step to move, so the same cut gives 0 s
on 3 + 1 Euler (code read). Task 1965's 0.275 s came from the LCM host step's read-back and upload.
