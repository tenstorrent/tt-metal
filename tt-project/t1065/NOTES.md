# t1065 notes (state of 19:55 PST 2026-11-30)

Task: FastH3 task #1065, the Mystic stream clip's time split (10 s, 4 s) and fewer dense forwards. Nothing lands.

## Done
- Step 1 (code reading) posted. The per-request switch is FastH3 task #1070's (`H3_SOL_DENSE_STEPS_JOB`): not built here.
- Step 2, device: blx04 job 787 (s10, 15 clips) and job 790 (s4, 12 clips), both clean. No further device job (2 allowed, 2 used).
  Output: /home/smarton/fasth3/data/t1065/out/9cf21b09f31b-<s10|s4>/ (results.jsonl, events.jsonl, clips, frames/, audio/).
- Step 3, split notes posted (s10 19:37 PST, corrected 19:42 PST; s4 19:47 PST). Tables: split-s10.txt, split-s4.txt
  (regenerated 19:50 PST with the right cause of the 4 s one-offs; the posted s4 note's cause for ddds ca-s6 was wrong).
  - 10 s: ddds 9.06 s steady (3 clips), ddss saves 0.52 s, dsss 0.95 s. One-off: ddds c1-s42 13.89 s (21 programs in the prompt encode).
  - 4 s: ddds 3.92 s steady (2 clips), ddss saves 0.03 s (0.10 s in the forwards), dsss 0.22 s. One-offs: ddds c1-s42 4.39 s
    (21 programs, prompt encode) and ddds ca-s6 9.89 s (20 programs in forwards 1 and 4: its 36757 packed rows run in the
    36864-row rung, the other clips in the 38912-row rung; it was the first clip of that rung in the process).
- RULE.txt written 19:26 PST before any clip was rendered. Never rewrite it.
- Windows placed on the control's frame-100 stills before any measure: windows.json (10 s and 4 s), stills in place/.
- Lossless exports of all 27 clips: /home/smarton/fasth3/data/t1065/lossless/. /v1 exports: private folder clips/.

## Running (detached, launched 19:51 PST)
- step4-1065: step4.sh "s10 s4" = measure1065.py export, measure, bgpairs, t990/bgstab.py, pairs, sheets, page. About 45 min.
  Log state/runs/3875/step4-1065.log; ends with STEP4_OK or STEP4_FAIL <stage>.
- vb1065: fasth3-score --list /home/smarton/fasth3/private/streaming/dense-steps/vb-list.txt (24 clips, 3 dimensions).
  Log state/runs/3875/vb1065.log; per-clip logs in the private folder's vb/.

## Next (on the wake)
1. Check both logs ended clean (STEP4_OK; every vb/*.log has its `VB {json}` line).
2. Look at the sheets in /home/smarton/fasth3/private/streaming/dense-steps/sheets/ (AI look on stills: say so), write
   t1065/look.json ({"dense2-10s": {"holds": true, "text": "..."}, ...} for the 4 cells).
3. `harness/bin/fasth3-cpu $PY -I t1065/measure1065.py page` again: RESULT.txt, cells.json, index.html. Verdict strictly by RULE.txt.
4. Final `result:` note (one line, PST, links): per arm and length the seconds saved, the quality numbers, pass or miss with
   the pair count, both setting forms (worker env `H3_SOL_DENSE_STEPS=<n>` today; job switch `H3_SOL_DENSE_STEPS_JOB=<n>`
   once FastH3 task #1070 has it on ltx-rt). Say the 4 s finding: two rungs at 4 s by prompt length, each needs its warm clip.
5. result.json (message = the full chat answer; cells split-10s, split-4s, dense2-10s, dense2-4s, dense1-10s, dense1-4s;
   no_push), tp-commit --check clean, `ttp obligation receipt o350`.
