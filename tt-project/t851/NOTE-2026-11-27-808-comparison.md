# 2026-11-27: corrected reading of #808's low-res/upscaler comparison

Written by task #866 from #851's findings (README.md here) and #808's saved records: blx04 broker jobs
804 (04:31-04:35 PST) and 820 (07:55-07:58 PST), `~/fasth3/data/t808/out/f158_fw8/results.jsonl`,
5 timed clips per arm, 6 s, 8 forwards. No device job ran for this note: the "steady" columns are
estimates from those records, not measurements.

## What was wrong with the comparison

- #808's jobs alternated the arms. Their step schedules need 216 AdaLN rows together and the tables
  hold 128, so every timed clip rewrote the tables before each stage's first forward. A service that
  runs one configuration again and again does not pay this. The default arm paid one write per clip
  (0.92 s), the two-stage arms two (0.67-1.32 s + 0.75-1.62 s).
- The decode's device time is the same in every arm. The default arm's decode median (1.29 s, job 804,
  run while our scoring loaded the host) is 0.4 s above the other arms' (0.85-0.91 s) by host state
  alone. This works the other way.
- The learned-upscaler arms (job 820) were compared with the default of job 804, 3.5 hours earlier:
  job 820 has no timed default arm.

## Numbers (medians of the 5 timed clips; ranges in brackets)

| job | arm | clip #808 reported s | set-up in it s | decode in it s | rest s (forwards, encoder, audio) | steady clip, estimated s |
|---|---|---|---|---|---|---|
| 804 | default, 0 + 8 | 10.93 | 0.92 (0.88-0.96) | 1.29 (0.86-2.12) | 8.67 (8.64-8.70) | 9.68 |
| 804 | 2 low-res, trilinear | 9.96 | 1.95 (1.87-2.09) | 0.88 (0.86-2.16) | 7.13 (7.12-7.15) | 8.29 |
| 804 | 5 low-res, trilinear | 8.96 | 2.88 (2.81-2.97) | 0.91 (0.87-1.83) | 4.83 (4.82-5.15) | 5.99 |
| 820 | 2 low-res, learned | 9.98 | 1.95 (1.55-2.05) | 0.85 (0.84-0.86) | 7.21 (7.15-7.31) | 8.37 |
| 820 | 5 low-res, learned | 7.86 | 2.17 (1.65-2.91) | 0.85 (0.84-0.86) | 4.83 (4.81-4.84) | 5.99 |

Set-up is each stage's first step end minus one steady forward, summed over the stages; for a second
stage it includes the hand-over from the first. Steady clip = rest + 0.15 s of set-up per stage + a
0.86 s decode: 0.13-0.17 s per stage is what the repeated two-stage clips of both jobs show (clips 5
and 6, table-808.md), and 0.86 s is the decode with no slow joining. The 0.35 s "outside the step
timers" in #808's row for the learned 2-step arm is set-up too: that arm's set-up per clip is 1.95 s,
the same as the trilinear arm's.

## Corrected reading

| arm | saving against the default, #808 reported s | estimated steady s | understated by s | of it set-up s | decode s |
|---|---|---|---|---|---|
| 2 low-res, trilinear | 0.97 | 1.39 | 0.4 | 0.9 | -0.4 |
| 5 low-res, trilinear | 1.97 | 3.69 | 1.7 | 1.8 | -0.4 |
| 2 low-res, learned | 0.95 | 1.31 | 0.4 | 0.9 | -0.4 |
| 5 low-res, learned | 3.07 | 3.69 | 0.6 | 1.1 | -0.4 |

- Set-up alone understates the two-stage arms by 0.9-1.8 s per clip (#851's "about 1-2 s"). That is
  the whole error in #808's denoise column (9.32 / 8.81 / 8.80 / 7.44 / 6.73 s).
- In the whole-clip column the default's slow decodes take 0.4 s of it back, so the reported clip
  savings are 0.4-1.7 s too small.
- The 5-step learned arm looked 1.1 s faster than the 5-step trilinear arm (7.86 against 8.96 s).
  That gap is set-up (0.7 s) and decode spread, not the upscaler: the rest is 4.83 s in both.
- Quality figures of #808 are not affected.

## What a rerun must do

Run each arm as a block behind an untimed clip, two at the start of the process, record host load and
free memory with each clip, and keep the decode profile's phase lines, so set-up and decode joining
are reported apart: `tt-project/harness/bin/fasth3_ab.py` (worker guide, "A/B timing jobs on H3
clips"). Until then use the estimates above as estimates.
