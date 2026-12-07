# t1434: take the v1t 10 s text 4-forward cell out of LOWRES_DEFAULTS

State at 2026-12-07 10:25 PST: finished. Commit 9ef37adb150f is on ltx-rt (pushed 10:19 PST by `ttp push`,
marker `tt-project/state/pushes/t1434-20261207-181705-1222920.json`; 750 passed, 3 skipped in the push checks).

## Rows (blx04 jobs 597 and 598 on 9ef37adb150f, ended 10:07 and 10:09 PST, both completed, exit 0)
```
a: hh-hht-10-f4-lr-s44 on 9ef37adb150f, rendered 2026-12-07 10:07:21 PST; request keys {'MINIMAX_H3_PROMPT_KEYFRAMES': '1', 'MINIMAX_H3_PROMPT_REUSE': '0'}
   low-res forwards 0 (latent None), 4 forwards, video sigmas [1.0, 0.97297, 0.92308, 0.8, 0.0], warnings []
   log lines on a low-res stage: none
   noise equal to the dense clip of 12-07: True; sigmas equal: True; latent sha 7fd74d16cc81280f against 7fd74d16cc81280f; frames crc32 8f8efd8b against 8f8efd8b
   luma against the dense clip: PSNR of the whole clip 138.13 dB, worst frame 138.13 dB (frame 0), PCC 1.00000 (every 8th frame), identical frames 243 of 243
   mean luma ours 107.24, dense 107.24
   seconds: forwards 7.30 s (1.92 1.79 1.79 1.79) + set-up 0.03 + decode 1.12 + audio 0.39 + encoder 0.20 + residue 0.07 = 9.10 s; decode on the device 0.5646; host {'MemFree': 3.5, 'MemAvailable': 314.3, 'load1': 133.3291015625}
   sheet: /home/smarton/fasth3/data/t1434/tmp/sheet-a.jpg (frames 0/8/24/120/236; ours above, dense below)
b: oe-oet-6-f4-lr-s44 on 9ef37adb150f, rendered 2026-12-07 10:09:32 PST; request keys {'MINIMAX_H3_PROMPT_KEYFRAMES': '1', 'MINIMAX_H3_PROMPT_REUSE': '0'}; weights d17bd72c3ed4
   low-res forwards 2 of 4 at latent 32x56; frames 158; warnings []
   log: low-res first stage: 2 of 4 forwards at latent 32x56
rows hold: True
```
- Audio of (a): equal to the dense clip's audio sample for sample (2 x 324000 float32; peak 1.0, 2 samples at the peak).
- Sheet of (a) looked at: the two rows of frames are the same picture, no seams or artifacts.
- The 09:40 PST withdraw order and the 10:10 PST order that replaced it found both jobs already ended; nothing was
  cancelled or resubmitted.

## After the landing
- `ttp note "landed: 9ef37adb150f ..."` posted; note to sulphur 8eef2665738703c2; o569 progress and receipt recorded.
- Gap table: row `low-res` set to 0.00 s saved (it held #1022's 1.68 s for this cell): `fasth3-gap-row low-res 0
  9ef37adb150f 1434`, tp-commit c9b16d6ded15; gap left 7.12 s.
- Ponytail lane (opus, fresh context) on the final diff 74d30a3909cd..9ef37adb150f: pass, notes only.
- Data: `/home/smarton/fasth3/data/t1434` now holds only `out/` and `tmp/` (626 M; ledger entry 7791, ends 12-14);
  the kernel cache, weights cache and tree copy (12.5 G) were deleted at 10:22 PST.

## Earlier
- Step 1: on origin/ltx-rt 74d30a3909cd the cell `(EROS_MAX_V1_TURBO, 72, 48, 84, 4): (2, "2/3")` was in the table.
- Step 2: code commit 9ef37adb150f (pipeline 3/3 lines, test file 8/7 lines), committed with
  `SKIP=check-models-do-not-import-tests` (that hook fails on the LTX tool `models/tt_dit/tools/diffvae_bench.py:756`,
  which the LTX stop keeps this task off).
- Step 3: 151 passed in `test_lowres_steps_minimax_h3.py`; on the base pipeline the changed test fails at
  `test_other_requests_stay_at_full_resolution_by_default[3b00e4c4...-72-4-size4]` with `assert [(2, 32256)] == []`.
  `ttp checks` on 9ef37adb150f: rc 0 (`tt-project/state/runs/5177/checks.rc`).
- The line gate of the 04:30 PST update never opened (9-12 FastH3 jobs waited from 04:30 to 09:17 PST); the jobs
  were queued at 09:21-09:22 PST. Scripts: `tt-project/t1434/` in the project root.
