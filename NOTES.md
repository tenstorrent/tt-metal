# Task 1950: why the plain start + last form's forwards read slower than the voice form's

State at 01:08 PST 2026-12-16 (run 7809). No code change, no device job of this task so far.

## Cause (settled, from code and the logs of blx04 jobs 962 and 970 of task 1942)

The gap is the padding rung, an artifact of task 1942's driver, not a property of the form.

- Task 1942's driver (`/home/smarton/fasth3/data/t1942/job/drive1942.py` lines 309-313) applied serving's
  ladder (`_serve_ladder`) only when `PROC != "plain"`. The plain process ran on the tree's own t2va ladder.
- Logs (`/home/smarton/fasth3/data/t1942/out/time3-j962/{plain,voice8,voice}/run-*.log`), denoise path
  bucketed (`MINIMAX_H3_DYNAMIC_LENGTH=0`):
  - plain: `packed sequence 36282 -> bucket 38912` (small), `77722 -> bucket 82688` (full)
  - voice: `36829 -> bucket 36864` (small), `78269 -> bucket 79872` (full)
- So plain padded 2630 rows (small) and 4966 rows (full); voice padded 35 and 1603.

## What serving pads the plain form to (first ROWS note, posted about 01:00 PST)

Serving gives every task the same 2048-row ladder, the plain form too:
`/home/smarton/sulphur/ltx-server/ltx_server/worker.py` `h3_dense_ladder` (lines 1206-1232; `H3_BUCKET_STEP = 2048`,
`H3_DENSE_TOP = 131072`), called at the build (line 1115), on every task switch (1194) and in the swap warm
(1603/1607), unless `H3_WARMUP=full`, which nothing in serving's repo sets. In since serving commit bf0c6785c
(2026-11-14). Serving's own test `tests/test_h3_prompt_rungs.py` expects fl2v 10 s at 77824 or 79872.
FastH3 records agree: plain first + last with a short prompt pads to 77824, with a served-length prompt
(about 492 text tokens, 77910-77925 rows) to 79872 (`tt-project/t1713/NOTES.md:158-159, 428-429`,
`t1759/NOTES.md:31`). No served job's own log line was read: this rests on serving's code, its test and our records.

Conclusion: the 0.59 s is no cut for users. Spec step 3 (a default the plain form misses) does not apply.

## Rows of jobs 962 and 970 (timed clips; host load 23-49, not quiet)

Seconds by step position, means over both jobs (plain at 38912 / 82688, voice at 36864 / 79872):

| step | plain | voice | plain - voice |
|---|---|---|---|
| small 1 (with set-up) | 1.009 | about 1.04 | -0.03 |
| small 2 | 0.829 | 0.765 | +0.064 |
| small 3 | 0.732 | 0.675 | +0.057 |
| upscale + full 1 (with set-up) | 2.709 | 2.61 | +0.100 |
| full 2 | 2.138 | 1.935 | +0.203 |

Denoise: plain 7.42 s, voice8 7.05 s, voice about 7.0 s: measured 0.37-0.42 s a clip. The title's 0.59 s
assumed every forward gains the steady difference; steps 1 and 4 carry set-up that differs between the forms.
Whole clip, plain: 9.28-9.45 s.

Estimate, not measured: plain fast clip on serving's ladder 8.84-9.06 s at 79872, 8.74-8.96 s at 77824.
Gap to the owner's 8.0 s: about 0.7-1.1 s.

## Residue of the full forward (open)

Full 2: +203 ms at 82688 against 79872. Rows predict +68 ms (linear in rows) to +139 ms (quadratic).
Small: +57-64 ms against +40-82 predicted, in range.

Code read does not explain the full-stage residue. to_out (7168,1344) blocking by rung, from
`models/tt_dit/models/transformers/minimax_h3/agmm_config.py` (`agmm_block_size`, table of swept per-core M):

| rung | rows/device | tiles | tiles a core (12) | to_out blocking |
|---|---|---|---|---|
| 82688 | 10336 | 323 | 27 | (10,8,6) |
| 79872 | 9984 | 312 | 26 | (2,8,6) short walk |
| 77824 | 9728 | 304 | 26 | (2,8,6) short walk |
| 38912 | 4864 | 152 | 13 | (2,14,6) short walk |
| 36864 | 4608 | 144 | 12 | (6,8,8) |

to_qkv and ff1 take the bucketed pin at every length. So the table would favour 82688, not 79872.
Unmeasured candidates: how the M_block-8 pins and the attention programs split 323 tiles (not a multiple of 12).

Coordinator, 00:56 PST: no timing job of mine before task 1949's job has run. That job runs the plain twin and
the voice arms on the same ladder and prints rows packed and padded per arm: the like-for-like forwards.

## Open cut candidate (not measured on ErosMax)

ErosMax at serving's rungs 77824 and 79872 reads the to_out table at its short-walk entry and names no
table-floor rung. Flash measured the floor there (`pipeline_minimax_h3_flash.py:28-36`,
`FLASH_TABLE_FLOOR_RUNGS`): about 155-210 ms a forward (tasks 1713, 1738; `t1738/ROWS-speed.md:11-16`,
`t1713/NOTES.md:515-516`). Never measured on ErosMax, LightX2V or HyperFlow 8-step (none on record).
If it carried over: about 0.25-0.3 s on the fast split clip (2 full forwards), about 1 s on a one-pass
8-forward clip. Sign and size unknown. Needs its own same-job A/B with picture and sound rows: Flash's 78848 arm
missed picture line 5 on seed 42, and a sheet job's sound came out more than 1 dB quieter under the floor.

Other options: a finer `H3_BUCKET_STEP` in serving (512 or 1024) cuts padding of served-length prompts
(up to 2048 rows, 2.6% of a full forward) at the cost of more cold rungs (a new rung compiled cold in job 962:
638 program-cache misses, about 35 s on the first clip): serving's decision. FastH3's timing kits should apply
serving's ladder to every process.

## Closing read (01:08 PST, coordinator's addendum of 01:04 PST: close with one ROWS note, no device job)

Sulphur's answer (its note c19fec4ede5b3c24, 01:00 PST): every bucketed, untraced H3 pipeline gets the 2048-row
ladder; plain first + last at 10 s 1344x768 pads to 77824 with a short prompt, to 79872 or above with a prompt
370 or more tokens longer. Closing ROWS note posted about 01:07 PST. Its content:

(a) Rows per forward as serving runs task 1942's plain clip: small 36282 -> 36864 (582 unused), full
77722 -> 77824 (102 unused). A prompt more than 102 rows longer than task 1942's pads the full forward to 79872
(records: 77953 and 78150 rows, 1722-1919 unused). The ROWS note said 'about 230 or more rows longer': the
threshold is 102 rows; 231 and 428 are the two prompts on record.

(b) Record that narrows the residue: ErosMax plain first + last (2016 condition rows), one pass 8 forwards, both
rungs in one job, tree 721c4cfd08d2, 12-14, on the box that was ours then (logs read from
`/home/smarton/fasth3/data/t1900/jobs/e3-erosmax.log` and `t1905/jobs/v1-erosmax.log`, `denoise breakdown` lines):
- 77824: 1880, 1874, 1864, 1863, 1861, 1866 ms a steady forward (mean 1868)
- 79872: 1893, 1908, 1878, 1896, 1911, 1911 ms (mean 1900)
About 30 ms for 2048 rows: 0.016 ms a row. At that cost the 2816 rows from 79872 to 82688 are about 45 ms; about
160 ms of the measured 203 sit on rung 82688 itself (323 tiles a device, 27 a core), not on the plain form: plain
at 79872 reads 1.88-1.91 s there, the voice form 1.935 s at 79872 in jobs 962/970 (other box and day: a pointer).
Which program is slow at 82688 is not measured. Serving reaches 82688 only for a job of 81921-82688 rows.
`trace_audio=False` in the voice process of task 1942's driver changes the sound decode stage, not step seconds.

(c) A 256-row step in serving (smallest its check allows, sp 8 x 32): task 1942's prompt saves 512 rows on each
small forward (36352, still 12 tiles a core), 0 on the full: 3 x 14-16 ms = 0.04-0.05 s a clip. Long prompt:
up to 1792 rows a full forward, 2 x 25-29 ms plus 0-0.02 s small = 0.05-0.08 s. Estimates. Flash measured 78080
no faster than 79872 (`tt-project/t1713/NOTES.md:515-516`). Every rung from 77824 to 79872 has 26 tiles a core
(to_out short-walk entry).

(d) gap: plain ErosMax fast first + last clip 9.28-9.45 s measured on the tree's ladder (load 23-49); on serving's
ladder 8.7-9.0 s (77824) or 8.8-9.1 s (79872), estimated: 0.7-1.1 s over 8.0 s. Open cuts: 1. block-table floor
for ErosMax at 77824 / 79872, 0.25-0.3 s a clip estimated, sign not known; 2. finer step in serving, 0.04-0.08 s
estimated. Left after both: about 0.35-0.8 s.

## Exact next step

None in this task: the read is closed and handed off (coordinator decides). Proposed job, not sent: task 1942's
kit with `_serve_ladder` on the plain process too (drive1942.py:309-313), two plain processes in one blx04 broker
job (floor off; floor on for 77824 and 79872 by overriding `_table_floor_rungs` in the driver, the tree has no
env switch for it outside Flash), same noise, seeds 42-44, 3 timed clips each, picture and sound rows.
