# t2053 — ErosMax web default (8 small + 3 full, LCM, start picture, 10 s, 1344x768): what is left toward 8.0 s

Records, source and the card only. No device job, render, build or speed measurement. Written 2026-12-17 PST.
Luma lines are read on raw clips; the serving host corrects them for users. A speed gain that makes the background swim does not ship.
Target: "Target for the 10 s clip: 8.0 s or less on the device." (user msg 3131). Rule: correction #1320 (search beyond the list).

**Correction, 12-16 22:40 PST (task 2054, Step 0): row 1 (decode tile overlap 32, about 0.17 s) is in the base and is
no open cut.** Serving sets `H3_VAE_TILE_OVERLAP=32` in the env of every ErosMax V1 worker
(`ltx_server/h3.py:273` `EROS_V1_VAE_ENV`, `config.py:2483-2488`, serving commit cf35b886990 of 12-06) and the env key
wins for every decode (`policy.vae_tile_overlap`); the jobs behind the 13.457 s base ran with it
(`t1998/run1998-box.sh:45`, `t2021/run2021-box.sh:36`). Where this record counts 0.17 s for it (the answer paragraph,
the open-cuts line, row 1 and the 0.45 s bundle), read 0 s: the bundle is about 0.28 s (estimate). Row 2 (decode
`attn` off) is open, but `attn` was set on 12-09 to fix the sign-text flicker users saw (task 1549).

## Answer in one paragraph
No exact lever on this recipe is over 0.3 s. The ones on no list yet are the decode tile overlap (0.17 s, estimate) and
the decode `attn` fidelity (0.10 s, estimate); with the set-up prepared ahead (at most 0.18 s) and to_qkv LoFi (0.18 s)
the exact and near-exact levers add up to about 0.6 s: 13.45 -> about 12.8 s. Every picture-changing lever, including ones
that already failed their lines, stacked: 8.2-9.4 s (an upper bound on the savings, the cuts overlap). So there is no
route to 8.0 s on the 8 + 3 recipe with its picture lines held. The route that exists is another recipe: the served
fast form (3 small + 1 full, Euler) is on record at 6.2-6.4 s (not clean, older tree), and 3 + 2 at 8.2-8.5 s.

## Gap line
Clip time 13.45 s (task 2040 job j3; task 1998 row 13.456 s) against 8.0 s: gap 5.45 s.
Open cuts (seconds a clip): decode overlap 0.17 (estimate); decode `attn` off 0.10 (estimate); set-ups ahead <= 0.18
(estimate, task 2021); to_qkv LoFi 0.18 (estimate, task 2041 share rows); bf8 0.05 (estimate, used up); the used-up picture-changing
cuts small03 1.50 (measured, task 2040, misses), Sol small 0.57 / Sol all 1.86 (measured, task 2040, miss), 7+3 0.62 /
6+3 1.31 / 8+2 1.88 (measured, task 2040 j3 and task 1994, miss). Gap left after all exact levers: 5.45 - 0.6 = about 4.8 s.

## Reconcile line (task 1998 stage split, measured)
text 0.341 + picture encode 0.295 + 8 small forwards 5.350 (steady 0.657 each, first step carries about 0.09 of set-up:
8 x 0.657 = 5.256) + 3 full forwards 6.180 (2.355 + 1.921 + 1.904) + denoise residue 0.016 + audio 0.057 + decode 1.196
+ export 0.022 = 13.457 s. Named residue: 0.016 s. Open gap in the full pass: the first full forward is 0.44 s over the
steady 1.91 (hand-off, upscale, set-up): no separate bucket on record, so the "set-ups ahead" lever (<= 0.18 s) is only
part of it; the other 0.26 s is unattributed.

## Batch line (user msg 6996: 10 at once, e2e/10)
Ten requests at once: 13.72 s a clip to device end (task 2021 job 378) beside 13.45 s single (task 1998 / 2040 j3):
batch is 0.27 s worse a clip, not better; no per-stage split of job 378 is on record, so the difference is not placed.
Batch-only lever: none (host/device overlap measured 0 s, task 2021). The seconds in the table are single-clip rows from the
stage split; a lever's gain is only counted as "measured" when its own job was run 10 at once.

## Ranked levers (beyond the used-up list)
Every row: measured (task, job) or estimate. An estimate never sets a verdict.

| # | Cell | Lever | s/clip | Basis | Picture effect | Cost of one try | Risk |
|---|------|-------|--------|-------|----------------|-----------------|------|
| 1 | b decode | **Corrected 12-16 (task 2054): already in the base through serving's worker env, 0 s open; see the correction above.** As first written: `H3_VAE_TILE_OVERLAP=32` on the 8+3 job (the switch exists, policy.py `vae_tile_overlap()`; two-pass jobs do not get it). Grid 4x7 -> 4x6: 13 passes of about 91 ms on 392 tile-units -> 336 | 0.17 | estimate; measured 1.287 -> 1.114 s on the one-pass 4-forward job (commits 91179de6a19a, 2b2e9aef9905) | tile seams only (pixels in the 32 px overlap blend change): recipe-level, needs the seam and detail rows | 1 job about 10 min, CPU rescore | low |
| 2 | b decode | start-picture jobs decode at `attn` fidelity (+0.10 s); `H3_VAE_DECODER_MM_FIDELITY=off` | 0.10 | estimate (ba296b215de6 sizing) | rounding only in the decoder matmuls | same job as 1 | low |
| 3 | c encoders | prepare the next stage's set-up (AdaLN rows, trace hand-off) ahead | <= 0.18 | estimate (task 2021) | exact | code change + 1 job | medium: warm traces |
| 4 | a inside forward | to_qkv LoFi (ErosMax serves qkv HiFi2, FF-up LoFi, SDPA LoFi, pins balanced: t2033, t1150) | 0.18 | estimate (task 2041 op-share rows) | rounding, seed-dependent detail (t1844 fp32 order read) | 1 job + detail rows | medium |
| 5 | a inside forward | bf8 Linear weights (used up) | 0.05 | task 2041 estimate, at most 0.20 | rounding | - | used up |
| 6 | d pins | balanced reference pins: already on for ErosMax (v1t: "pins balanced"); worth 0.05 s a forward on HyperFlow (t1150: SDPA 0.35 + FF-up 0.04 + pins 0.05 of 0.455 s) | 0 here | t2033 notes | already taken | - | - |
| 7 | e batch | none | 0 | task 2021 job 378 (+0.27 s worse) | - | - | - |
| 8 | card | x1.3 pixel upscale after a smaller second pass (card workflow; we have none) | 2.5-3 | estimate (t1997 row 7, Sol-H3 paper claim) | recipe change, untested | needs a build first | high |
| 9 | card | step cache on the full pass | 0-0.5 | estimate (t1997 row 5) | recipe change | 1 job | medium |
| 10 | g not ours | chip clock 1350 MHz at clip start, dips mid-clip; Quad's cap 1200 MHz | up to about 0.5 s if held at 1350 (estimate: 4 % of 12 s denoise+decode) | estimate only; no job of ours sets it | none | not ours | - |

Inside-forward split (cell a): the newest profile is task 1675's Flash dense full forward (not an ErosMax profile; there
is no small-forward profile on record): attention is 68 % of a forward; its exact cuts on record (blocking, task 1851;
to_qkv order, task 1844; bf8, task 2041) found nothing over 0.05 s. Scaled to the ErosMax full forward (1.91 s against
Flash's 2.04 s) the shares stay the same: estimate. ab-check: each bucket beside the earlier A/B of the same stage:
task 1675's max-pass zone estimate (94-98 ms) is 137.3 ms measured: a 40 % gap, not reconciled by this record (named
open: no new profile may be run under this task); profiler overhead is its own bucket in task 1675 (13.53 profiled
against 11.61 unprofiled, 1.92 ms unassigned, task 840), so the per-op table is a share table, not seconds to cut.

## Used up (cited, not sized again)
small03 1.50 s (task 2040, background ratio 1.370 on seed 44: miss); Sol small 0.57 / Sol all 1.86 (task 2040: detail miss,
flicker 5.7-7.4x the bar); 7+3 / 6+3 / 8+2 = 0.62 / 1.31 / 1.88 (task 2040 j3, task 1994: miss); Sol on the 3 full forwards
(task 1998: flicker miss); bf8 0.05; host/device overlap 0 (task 2021); set-ups ahead <= 0.18; LoFi by forward on
HyperFlow 8 (task 2033: detail loss; pins 0.27 s with 6 of 6 clips differing is HyperFlow's, not ErosMax's).

## Other served ErosMax recipes (cell f, one line each; task 1971 SERVED-RECIPES)
- Picker 4 (4 small + 3 full, LCM): about 11 s by per-step times (estimate); same full-pass floor.
- Fast 3 + 1 (Euler, learned upscaler; stream and 'fast' form): 6.2-6.4 s on record (task 1936 job 207 6.40 s; task 1923
  job 410 6.23 s; loaded box, older tree, not clean); 1.6-1.8 s under 8.0. Its quality status is not re-read here.
- 3 + 2 (test recipe, not served): 8.45 / 8.32 s (tasks 1954, 1962, 1965; 8.216 s best row); 1777: stream 2+2 7.77 s.

## Card against ours
| Card (10Eros-Max, read through a summarising fetch, quotes may not be exact) | Ours | Verdict |
|---|---|---|
| 8 first-pass steps, LCM, shift 12 video / 3 audio, learned upscaler, 3 refine at denoise 0.3 | same | same |
| First pass 0.4-0.6 MP; workflow 0.3 MP at 1.83x | 896x512 = 0.459 MP | small03 arm measured, misses (task 2040) |
| x1.3 pixel upscale after a smaller second pass | none | lever 8, untested, needs a build |
| Sparsity 10 % / 13 % from step fraction 0.2 | dense on full forwards (v1t not in SOL_DEFAULT_ON_WEIGHTS: sparse made still background flicker) | Sol arms measured, miss |
| Euler/Simple for the turbo | LCM on the web default, Euler on streams | no time difference per step; LCM is the card's sample path for 8 steps |
| Sol-H3 (NVIDIA): 3.73 s on 8 B300, 4 forwards, tau 1.0, INT8 QKV / FP8 transport, parallel VAE decode | none of INT8/FP8 on our side | vendor claim, on other hardware; not measured by us |
Sources: Sol-H3 README.md:55,63-65 and engine.py:22,330-333 (tt-project/state/runs/3048/src/sana/models/minimax_h3), arXiv 2609.35110.
Not read: the "Newer Ref2va ErosMax" workflows.

## The floor
- All exact and near-exact levers (rows 1-4): 0.17 + 0.10 + 0.18 + 0.18 = 0.63 s -> about 12.8 s (estimate).
- Add every picture-changing lever, counted without overlap: small03 1.50 + Sol on all forwards 1.86 + 8+2 1.88 + bf8 0.05
  = 5.29 s on top -> about 7.5 s on paper; with the overlaps taken out (8+2 leaves 2 full forwards, so Sol saves 2/3 of
  1.86 = 1.24): 13.45 - 0.63 - 1.50 - 1.88 - 1.24 - 0.05 = 8.15 s. That is the optimistic floor and every one of its
  parts already missed a picture line alone (task 2040), so stacked it fails more. Without 8+2: 9.4 s.
- Is there a route to 8.0 s on 8 + 3 with picture lines held: no. Gap after exact levers about 4.8 s.
- A route exists only by changing the recipe: 3 + 1 (6.2-6.4 s on record) or 3 + 2 (8.2-8.5 s). This is the Fast checkbox's form.

## Recommendation: at most three to try first
None over 0.3 s. If one job is spent, bundle 1 + 2 + 3 (decode overlap 32, decode `attn` off, set-ups ahead): about 0.45 s
together (estimate), exact or seam-level, one job of about 10 min with CPU rescore. The real step toward 8.0 s is the
decision to serve 3 + 1 / 3 + 2 on the Fast checkbox, not a cut of the 8 + 3 default.

## Open
- Not read: the latent upscaler code (no same-output cut found on record), the full card page (only a summarising fetch).
- 0.26 s of the first full forward's excess, and task 1675's 94-98 vs 137.3 ms zone gap, are unplaced.
