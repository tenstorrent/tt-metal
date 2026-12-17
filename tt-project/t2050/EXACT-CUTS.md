# Task 2050: Flash exact cuts toward 8.0 s — sizing of the three pieces (21:00 PST 12-16)

[task 2050](http://127.0.0.1:18701/#task=2050), base ltx-rt
[0f426385c2fe](https://github.com/tenstorrent/tt-metal/commit/0f426385c2fe). Records and source only: no device job
ran, nothing was built, nothing landed. It corrects section 4 of [the gap table](../t2046/FLASH-GAP.md) of
[task 2046](http://127.0.0.1:18701/#task=2046).

Form: HyperFlow-Flash as served, 10 s 1344x768, 6 dense forwards, voice + picture, 15.40 s single-clip
(blx04 job 257), target 8.0 s, gap 7.40 s.

Bar of this task: frames and sound byte-equal to as served. Stop rule, checked first: a piece whose bound is under
0.1 s a clip, or that needs kernel work over about 100 lines, is not built.

## Verdict per piece

| piece | bound a clip | exact? | size of the change | verdict |
|---|---|---|---|---|
| reference pins on the voice form (row 5) | 0.48 s a clip single-clip, measured on the voice form (15.99 to 15.51 s; [task 2052](http://127.0.0.1:18701/#task=2052), job 305 on blx04, 21:41-21:48 PST 12-16, seeds 42/43/44/52); before it 0.42 s voice, 0.44 s sheet | **no**: pair PSNR 25.5-30.1 dB against as served | 1 table line + 1 line in the transformer + tests | **measured, closed, nothing landed**: background ratio 1.027 / 1.073 / 1.123 / 0.990 against 1.10, a miss on seed 44 (detail at frame 24 at 79 % of served); message id 7038: 'A background miss does not ship'; message id 7046: 'no seed-44 re-render for the pins'; rows in `/home/smarton/fasth3/private/flash-pins-voice/TABLE.md`. Cannot meet the byte-equal bar either. The plain first + last form at the same padded 79872 was [task 1755](http://127.0.0.1:18701/#task=1755)'s (`/home/smarton/fasth3/private/flash-pins/TABLE.md`: flicker 137-184 % of stock, background ratio up to 4.24 on seeds 42-44, "It does not land") |
| max-pass fixed cost X3 (row 9) | 0.02-0.03 s exact part (0.15-0.19 s is the ceiling of the whole phase) | yes | 60-90 lines over 6 LLK and kernel files, in a kernel every model shares | not built: under 0.1 s |
| prompt encode beside the picture encode (row 11) | at most 0.03-0.05 s host-only, new inputs only; 0 on the measured row | yes | 40-80 lines | not built: under 0.1 s |

### Reference pins (cell pins-sized; pins-proof not run)

- The change: `FLASH_BALANCED_RUNGS` in `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py` (:58) gets
  `("ref2va", 4, 8): (79872,)`; today it holds only the text entry at 77824. Beside it
  `transformer_minimax_h3.py:418` (`_floor_rows[False] = floor & balanced_rows`) must not give the 4-forward sheet
  jobs their block-table floor back (cfce12888e58 took it off them: their sound read over 1 dB quieter).
- The pins are not a placement-only change: they move the to_qkv and ff1 all-gather matmuls to another blocking
  ((8,7,12) / (8,6,16)), a transposed worker grid, subblock 4x2 and fp32 accumulation off
  (`agmm_config.py:142-157, 228-291`). The sums are taken in another order, so the rounding differs.
- Measured, exactly this arm: [task 1809](http://127.0.0.1:18701/#task=1809) job 5 (10 s 1344x768, 6 forwards,
  start + last, seeds 42-44, padded 79872): voice + floor + balanced pins 15.54 s against 15.96 s (saves 0.42 s),
  sheet 15.85 s against 16.29 s (saves 0.44 s); **pair PSNR 25.5-30.1 dB against as served, "so not exact, not
  built"**. [task 1842](http://127.0.0.1:18701/#task=1842) then worked under "exact maths only: no pins at 79872".
- The same task shows why no matmul re-blocking can be byte-equal on this form: its block-table floor changes only
  matmul block sizes, and the floor clip against the clip without it was already another picture (PSNR 26.1-28.6 dB,
  sound cos 0.66-0.80: "exact maths, but the 6-forward sampler re-rolls"). The floor landed on quality rows, not on
  byte-equality. The pins change the blocking too, and are an approximation on top.
- The gap table's row 5 said "changes the picture? no (placement)". That label was wrong.
- Not re-run here: a new device job would repeat a recorded miss of the same arm on a lane two other tasks share.
- Still open as a non-exact lever: 0.42-0.44 s measured, judged on the quality lines instead (as
  [task 1633](http://127.0.0.1:18701/#task=1633) did for the first + last shape: held on 3 seeds; text missed
  flicker, pulse and luma).

### Max-pass fixed cost X3 (cell maxpass-sized; maxpass-proof not run)

- The change: in `ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/compute_streaming.hpp`
  (`reduce_c_row_group` :273-334, call site :1191-1215), `tt_metal/hw/inc/api/compute/reduce_custom.h:298-327` and
  the LLK headers under them: drop the repeated reduce set-up, the copy of the previous max and the hand-shake
  between the two threads that run 4 times a K chunk.
- [task 1685](http://127.0.0.1:18701/#task=1685) (blx04 job 496) measured the whole fixed part of the max pass:
  24-31 ms a forward without the profiler's marks = 0.15-0.19 s a clip. That is a ceiling: most of it is work that
  must stay (the 4 MOP programs are needed because matmul init, copy and reduce overwrite each other).
- [task 1811](http://127.0.0.1:18701/#task=1811) read the LLK: about 25-30 of about 170 instructions and writes a
  call are removable = 4-5 ms a forward = **0.02-0.03 s a clip**, 60-90 lines over 6 files (this is X3 plus M4's trim together; the '25-30 of about 170 instructions' is an estimate from a code read).
- ab-check: no A/B of a built X3 is on record (it was never built); the profile ceiling (task 1685) and the source
  read (task 1811) do not contradict: one is the whole phase, the other the removable part of it.

### Prompt encode beside the picture encode (cell encode-sized; encode-proof not run)

- Today (`pipeline_minimax_h3.py`): prompt encode (:3076 first + last, :3290 voice + picture) and then the picture
  encode (:3101, `encode_references` :3314), one after the other. The noise draw already runs on a host thread.
- Both encoders run on the same 32-chip mesh through one command queue, so their device work cannot overlap. Only
  host work can hide behind the other's device work: picture prep 0.029 s, a little more with a voice
  (`/home/smarton/fasth3/private/best-timings/FRESH-INPUT.md`). Bound: **at most 0.03-0.05 s**, and only when the
  prompt and the pictures are both new. With repeated inputs both stages are served from the caches (0.003 s and
  0.005 s), which is the case of the measured 15.40 s row: 0 there. 0 on text. (The cached prompt encode of 0.003 s is the text-only row; with pictures it is 0.020-0.027 s: `/home/smarton/fasth3/private/best-timings/FRESH-INPUT.md` lines 50-76.)
- The records' "up to 0.16 s first + last, up to 0.27 s with a voice" was a guess from the stage sizes
  ([task 1698](http://127.0.0.1:18701/#task=1698)) that assumed the device work overlaps. Overlap on the device would
  need the two encoders on separate chip groups: a redesign, not a cut of this size.

## What this does to the gap

- Exact levers left, corrected (rows 9-13; row 5 is not exact): X3 0.02-0.03, prompt encode at most 0.05 (new
  inputs only), M4 0.04 measured (built as 94594abf2615, not landed), row 12's small items 0.09-0.30 *est*, K1
  0-0.15 (liveness unproven). Together about **0.15-0.4 s** (0.6 s if K1 is live), against the table's 0.5-1.0 s.
- Clip on exact cuts alone: about 15.0-15.25 s. **Gap left to 8.0 s: 7.0-7.25 s.**
- The small first forward (*est* 1.0-1.4 s) does not come on top: [task 2049](http://127.0.0.1:18701/#task=2049), pair job 302 on blx04, 21:30-21:35 PST 12-16, seeds 52/42/43/44: background ratio 4.195 / 1.574 / 1.784 / 3.216 against 1.10, the arm's clips are broken renders on every seed, 1.23 s saved single-clip (15.39 to 14.15 s, not clean); a miss by its written line, nothing landed: the arm as built has a fault (diagnostic job 310 on blx04, 22:27-22:31 PST 12-16: the learned upscaler's output goes out of range on a one-forward estimate). With a bicubic hand-off the arm renders clean and is about 1.6 s under dense single-clip (15.30 to 13.69-13.70 s, not clean), but seed 44's background ratio is 1.257 against 1.10 (seed 42: 0.721): the lever is closed and not counted (rows in `tt-project/t2049/RESULT.md`).
  The gap stays at the exact cuts alone, 7.0-7.25 s. The pins as a non-exact lever are closed too (0.48 s measured, background miss on seed 44; the row above).
- No exact cut reaches 8.0 s on the recipe as served; the seconds are in the six dense forwards (13.68 s denoise in `t2046/FLASH-GAP.md:40`: 6 x 2.2566 = 13.540 plus 0.113 extra on forward 1 plus 0.027 unnamed; one figure used here: 13.68 s; a 13.65 s quoted elsewhere is not in the gap table's own rows).

## Cells

- pins-sized, maxpass-sized, encode-sized: done, above.
- pins-proof, maxpass-proof, encode-proof: not run (nothing built).
- pins-record: closed on quality rows (edited 22:17 PST 12-16 by [task 2049](http://127.0.0.1:18701/#task=2049) on the coordinator's word). The same-noise pair on the voice form is measured: [task 2052](http://127.0.0.1:18701/#task=2052), job 305 on blx04, 21:41-21:48 PST 12-16, seeds 42/43/44/52. It saves 0.48 s a clip single-clip (15.99 to 15.51 s); background ratio 1.027 / 1.073 / 1.123 / 0.990 against 1.10, a miss on seed 44 (detail at frame 24 at 79 % of served); nothing landed, lever closed (message id 7038: 'A background miss does not ship'; message id 7046: 'no seed-44 re-render for the pins'); rows in `/home/smarton/fasth3/private/flash-pins-voice/TABLE.md`. Before it no record closed the pins on that form: [Task 1809](http://127.0.0.1:18701/#task=1809) job 5 gave only seconds and pair PSNR, [task 1755](http://127.0.0.1:18701/#task=1755)'s rows were on the plain first + last form (`/home/smarton/fasth3/private/flash-pins/TABLE.md`), the coordinator's "pins stay off" of 12-13 (chat message 5285) was no order, and [task 1842](http://127.0.0.1:18701/#task=1842)'s "exact maths only: no pins at 79872" was that task's scope, not a verdict.
- flash6-b10: not run here. The first row of Flash as served timed as 10 requests at once is in
  [task 2049](http://127.0.0.1:18701/#task=2049)'s pair job on the same lane tonight (its off arm); a second job for
  the same row would only take lane time. Single-clip rows above are single-clip, not 10 at once.

Sources: `tt-project/t2046/FLASH-GAP.md`; task 1809's notes (job 5); `/home/smarton/fasth3/private/flash-cuts/ATTN-CUTS-1683.txt:150-157`;
task 1811's notes (LLK read); `/home/smarton/fasth3/private/best-timings/FLASH-LEFT.md` (:47, :139, :183) and
`FRESH-INPUT.md` (:50-76, :185-190); source at ltx-rt 0f426385c2fe.
