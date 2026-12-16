# Task 1950: why the plain start + last form's forwards read slower than the voice form's

State at 01:05 PST 2026-12-16 (run 7809). No code change, no device job of this task so far.

## Cause (settled, from code and the logs of blx04 jobs 962 and 970 of task 1942)

The gap is the padding rung, an artifact of task 1942's driver, not a property of the form.

- Task 1942's driver (`/home/smarton/fasth3/data/t1942/job/drive1942.py` lines 309-313) applied serving's
  ladder (`_serve_ladder`) only when `PROC != "plain"`. The plain process ran on the tree's own t2va ladder.
- Logs (`/home/smarton/fasth3/data/t1942/out/time3-j962/{plain,voice8,voice}/run-*.log`), denoise path
  bucketed (`MINIMAX_H3_DYNAMIC_LENGTH=0`):
  - plain: `packed sequence 36282 -> bucket 38912` (small), `77722 -> bucket 82688` (full)
  - voice: `36829 -> bucket 36864` (small), `78269 -> bucket 79872` (full)
- So plain padded 2630 rows (small) and 4966 rows (full); voice padded 35 and 1603.

## What serving pads the plain form to (ROWS note, posted 01:03 PST)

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

## Exact next step

1. Wait for task 1949's job rows (its folder `/home/smarton/fasth3/data/t1949` did not exist at 01:04 PST).
2. Read its per-arm `packed sequence ... -> bucket ...` lines and steady forwards: plain at 77824 or 79872
   against voice at 79872, beside 82688 from jobs 962/970. Say what the full-forward residue is on a like rung.
3. Only if still open: one blx04 broker job (at most 570 s, behind the voice-bug jobs of tasks 1946 and 1947,
   device-lint, `ttp occupancy blx04 --step test`, box-hours after), plain form at 79872 and 82688 from the
   same noise with task 1942's kit and `_serve_ladder` on for plain in one arm.
4. Obligation o966: `ttp obligation progress o966 ...` done with this file's commit; the receipt once the
   residue is delivered.
