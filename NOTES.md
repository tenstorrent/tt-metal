# Task 1950: why the plain start + last form's forwards read slower than the voice form's

State at 01:42 PST 2026-12-16 (run 7823, the fix round after review run 7818). No code change, no device job of
this task. The first closing read (01:08 PST, run 7809) misread the 12-14 record; corrected for it: Cause,
Conclusion, the estimate, Residue, Open cut candidate and Closing read.

## Cause (from code and the logs of blx04 jobs 962 and 970 of task 1942)

Settled: the padding of both stages, and the small forwards' gap. Open: 64-135 ms of the full forward's 203 ms.

The two forms ran on different padding rungs, an artifact of task 1942's driver. That explains the small forwards
and 68-139 ms of the full forward. Whether the rest sits on rung 82688 or on the plain form is not shown.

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

Conclusion: the padding part of the gap (the small forwards and 68-139 ms a full forward) is no cut for users.
The open 64-135 ms a full forward (0.13-0.27 s a clip) is not attributed: if it belongs to the plain form, users
pay it. Spec step 3: the code read found no path or default that the voice form takes and the plain form misses,
so nothing changes in the tree from this read; a form penalty shown by a same-rung run would reopen it.
The same-rung run of task 1949 (job 000, last section) shows none on rung 79872 on one pass.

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
Derivation: job 962's 9.43 s minus 0.59 s (the title's figure) to 0.37 s (the measured denoise difference); at 77824
another 2 x about 50 ms (rows, linear; 2 x 32 ms by the 12-14 pointer with no form penalty: 8.78-9.00 s). Both assume the plain form runs the voice form's step seconds on the voice
form's rungs (no form penalty) and that row cost. If the open 64-135 ms a full forward belongs to the form, the clip
is up to 0.13-0.27 s slower.
Gap to the owner's 8.0 s: about 0.7-1.1 s, up to about 1.3 s.

## Residue of the full forward (open)

Full 2: +203 ms, plain at 82688 against voice at 79872. Rows predict +68 ms (linear in rows) to +139 ms (quadratic):
64-135 ms open, attributed neither to the rung nor to the form.
Small: +57-64 ms against +40-82 predicted, in range (form and rung change together there too).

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
If it carried over: 2 x 155-210 ms = 0.31-0.42 s on the fast split clip unscaled; scaled by the forward's seconds
(ErosMax 1.935 s against Flash's 2.42 s: 0.12-0.17 s a full forward) 0.25-0.34 s. One pass 8 forwards: 1.2-1.7 s
unscaled, 1.0-1.3 s scaled. Sign and size unknown. Needs its own same-job A/B with picture and sound rows. Flash's
risks on record: its 78848 arm missed picture line 5 on seed 42; a sheet job's sound came out more than 1 dB quieter
under the floor; at 768x1344 the 10 s first + last clip repainted its background under the floor at 77824, where
82688 held it (`FLASH_NO_FLOOR_RUNGS`, `pipeline_minimax_h3_flash.py:37-40`).

Other options: a finer `H3_BUCKET_STEP` in serving (512 or 1024) cuts padding of served-length prompts
(up to 2048 rows, 2.6% of a full forward) at the cost of more cold rungs (a new rung compiled cold in job 962:
638 program-cache misses, about 35 s on the first clip): serving's decision. FastH3's timing kits should apply
serving's ladder to every process.

## Closing read (first written 01:08 PST; (a), (b), (c) and (d) corrected 01:28 PST after review run 7818)

Sulphur's answer (its note c19fec4ede5b3c24, 01:00 PST): every bucketed, untraced H3 pipeline gets the 2048-row
ladder; plain first + last at 10 s 1344x768 pads to 77824 with a short prompt, to 79872 or above with a prompt
370 or more tokens longer.

(a) Rows per forward as serving runs task 1942's plain clip: small 36282 -> 36864 (582 unused), full
77722 -> 77824 (102 unused). A prompt more than 102 rows longer than task 1942's pads the full forward to 79872.
Plain clips on record at 79872: Flash first + last with a served-length prompt, 77910-77925 rows (section above).

(b) The 12-14 record: ErosMax as served, task ref2va with a start and a last picture as references, one pass
8 forwards, tree 721c4cfd08d2, on the box that was ours then (logs read from
`/home/smarton/fasth3/data/t1900/jobs/e3-erosmax.log` and `t1905/jobs/v1-erosmax.log`, `denoise breakdown` lines;
form per clip: `grep -o -E "references [a-z+]+|-> bucket [0-9]+" <log> | paste - - | sort | uniq -c`):
- pictures only, no voice (`references image+image`, 77510-77707 rows) at 77824: 1880, 1874, 1864, 1863, 1861,
  1866 ms a steady forward (mean 1868)
- voice + pictures (`references audio+image+image`, 77953-78150 rows; the voice adds 443) at 79872: 1893, 1908,
  1878, 1896, 1911, 1911 ms (mean 1900)

Form and rung change together: the no-voice reference form at 77824 is 32 ms a forward faster than the voice form
at 79872 in one job. No clip there is task 1942's plain form (task fl2va, `2 keyframe(s)`), and none is a no-voice
clip at 79872. The record gives no cost per row and does not say where the residue sits.

Bounds, a pointer only (two records on different boxes, days, trees and recipes; the 12-14 no-voice reference form
taken for task 1942's plain form; no term negative). P = ms a full forward the no-voice form costs over the voice
form on one rung, r = ms for 2048 rows, X = extra of rung 82688 beyond its rows:
- 12-14: r - P = 32
- jobs 962/970: P + 1.375 r + X = 203
- so P is anywhere from 0 (r 32, X 159) to about 66 ms (r 98, X about 2).
'No term negative' is an assumption, and task 1949's job 000 (last section) reads against it for P: the plain form
is about 10 ms a forward faster than the voice form on one rung. That puts P at the low end or under it; with P
about -10 ms the 12-14 line gives r about 22 ms, under the 32 that (c) starts from (its long-prompt low end would
be 0.04 s, not 0.06 s).

What settles it: plain and voice on one rung in one job (P), or the plain form at 79872 and at 82688 in one job
(1.375 r + X). Serving reaches 82688 only for a job of 81921-82688 rows.
`trace_audio=False` in the voice process of task 1942's driver changes the sound decode stage, not step seconds.

(c) A 256-row step in serving (smallest its check allows, sp 8 x 32): task 1942's prompt saves 512 rows on each
small forward (36352, still 12 tiles a core), 0 on the full: 3 x 10-20 ms from rows (14-16 ms from the measured
57-64 ms) = 0.03-0.06 s a clip. Long prompt: up to 1792 rows a full forward; at r = 32-98 ms that is 28-86 ms,
2 x plus 0-0.02 s small = 0.06-0.19 s. Estimates that depend on the row cost, which is not measured on ErosMax.
Flash measured 78080 no faster than 79872 (`tt-project/t1713/NOTES.md:515-516`). Every rung from 77824 to 79872
has 26 tiles a core (to_out short-walk entry).

(d) gap: plain ErosMax fast first + last clip 9.28-9.45 s measured on the tree's ladder (load 23-49); on serving's
ladder 8.7-9.0 s (77824) or 8.8-9.1 s (79872), estimated with no form penalty and that row cost, up to 0.13-0.27 s more if the open
residue belongs to the form: 0.7-1.1 s over 8.0 s, up to about 1.3 s. Open cuts, neither measured on ErosMax:
1. block-table floor at 77824 / 79872, 0.25-0.42 s a clip if Flash's figure carried over, sign not known;
2. finer step in serving, 0.03-0.19 s by rows, none measured on Flash. Left if both carried over: about 0.1-1.0 s.

What went out wrong (ROWS notes of 01:08 and 01:09 PST, the receipt on o966 of 01:09 PST): 'ErosMax plain first +
last at both rungs', 'plain at 79872 reads 1.88-1.91 s', '0.016 ms a row', 'about 160 ms of the 203 sit on rung
82688 itself, not on the plain form', '231 and 428 rows longer are the two prompts on record', '2 x 25-29 ms'.
Corrected in run 7823: the coordinator's correction in the chat (01:28 PST), my ROWS note of 01:29 PST (sent before
the coordinator's update of 01:30 PST said to write none) and progress lines on o966 (01:30 and 01:36 PST: delivered
are the cause and the 0.37-0.42 s a clip; not delivered is a plain clip at the 79872 rung). The scratch files of
run 7809 in /tmp are removed.

## Exact next step

None in this task. The proposed job is task 1951 now (running; the coordinator placed it): task 1942's kit with
`_serve_ladder` on the plain process too, floor off against floor on at 77824 and 79872. Its spec names '77953 and
78150 rows' as prompts on record: those are voice clips. Its floor-off arm gives the plain form on serving's ladder;
the residue needs one of the two rows named under (b). A floor default for ErosMax also needs the 768x1344 cell's
background row (Flash's finding above).

Pending measure: task 1949's job 000, sent to the blx04 broker at 01:25 PST: the plain twin and the voice form with
the encoder split off and on in one job, one pass 8 forwards, every arm on the 79872 rung with one 500-word prompt;
a short plain-only job on the 77824 rung follows. Plain against voice on one rung gives P; the two plain rows give r.
Read from its logs once all three arms were done, 01:38 PST (`/home/smarton/fasth3/data/t1949/out/time1-j000/`,
host load 25-33 by its rows; task 1949 delivers the rows), ms a steady forward on rung 79872, timed clips of seeds 42-44:
- plain (task fl2va, `2 keyframe(s)`, 78027 rows): 1916, 1917, 1917
- voice (78574 rows), its two encoder arms: 1927, 1926, 1929 (load 25-27) and 1928, 1930, 1926
So on one rung in one job the plain form's forward is not slower than the voice form's: about 10 ms faster, on one
pass of 8 forwards (not the 3 + 2 split). A pointer for the open 64-135 ms: it is not a cost of the plain form on
rung 79872, which leaves rung 82688 or the split's full stage of task 1942's plain process. The plain form at
82688 against 79872 in one job would say which; serving does not reach 82688 with this clip.
The plain-only job on the 77824 rung (short1-j007) started at 01:38 PST and is not read here.
