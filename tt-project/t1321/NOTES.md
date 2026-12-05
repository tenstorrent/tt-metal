# Task 1321 notes (state at 06:05 PST 12-05, run 4819)

## Done
- RULE-PIN.txt (sha256 87d39df8551d...), written before any clip. Never rewrite.
- blx04 job 733 (v1.3, seeds 44, 42, 43, one load, 319.6 s): yuv frames in /home/smarton/fasth3/data/t1321/out/lxh/.
  Warm clip 11.3-11.5 s on the device, first clip 155.6 s, load 127.4 s.
- CPU batch, three seeds: rows3.jsonl, tables3.txt, decide3.txt, check-perframe3.txt, same-s44.txt; pages
  /home/smarton/fasth3/private/lx-frame0-pin/index.html and page3/s44, s42, s43.
- Decisions for v1.3: pin stays (0 of 3 votes, part b fails on every seed); Console's frame 0 is a rendered frame 0
  (raw23 within 10% on 3 of 3 seeds). AI look at the 2x fur crops, three seeds: no pin shows no jump, flash or softer
  first frames; the pin export shows a faint still outline of the picture's mouth over frames 1-4.
- ANSWER.md is the chat answer; it is made by `python3 -I -B mkanswer1321.py rows3.jsonl "<state text>" [V12.md]`
  (V12.md = the prose of point 6 once the v1.2 rows exist; v1.2 table rows appear by themselves).
- Run 4807's records: no path under /home/smarton/chat-run or /home/smarton/models was created or changed (read only).
- For user order o497 (message id 3193): the v1.2 arm went ahead with no folder stop line and nothing freed first.

## Running: adapter v1.2 arm (label lxh12)
- Detached wrapper `v12arm` runs v12-1321.sh: log tt-project/state/runs/4819/v12arm.log, rc .../v12arm.rc.
  1. chain v12c: blx04 job 739 (submitted 05:51 PST) converts the v1.2 weights and writes the leaf (about 63 G) to
     /home/smarton/fasth3/data/t1321/dit_cache/minimax-h3/transformer_resident_adaln_minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16_c3d4a2cf618e_x1.0/TP4_0_SP8_1_mesh4x8_bf16
  2. chain v12: one or two render jobs (seeds 44, 42, 43) into /home/smarton/fasth3/data/t1321/out/lxh12/.
  3. after1321.sh: v12 exports and rows, tables3.txt, decide3.txt, pages with a 'raw v1.2' column.
- rc 0: all done. rc 21: no leaf after the convert job. rc 22: the renders did not finish.

## Next step
- rc 0: read the v12 rows in decide3.txt (decisions 2 and 3), look at page3/s*/ (the v1.2 column and crops), VBench
  through fasth3-score only if v1.2 reads 'sharper'; write V12.md, remake ANSWER.md, remove the 63 G leaf (look
  first), final result.json with `message` = ANSWER.md and all 13 cells.
- rc 21: read /home/smarton/fasth3/data/t1321/out/lxh12/run.log and setup.jsonl, look for a
  `.TP4_0_SP8_1_mesh4x8_bf16.staging-*` directory beside the leaf (ours; remove after looking). The convert job has
  600 s; never a longer job. If the conversion with its write cannot fit, name the v12 cells unrunnable with the
  log lines and answer decisions 2 and 3 for v1.3 only (the rule's last line).
- rc 22: read tt-project/t1321/v12.log and the job's run.log; the render resumes from renders.jsonl.
- Then remove own temp files (/home/smarton/fasth3/data/t1321/tmp/chk.jsonl, du-all*.txt, edit12.py, edit12b.py,
  ANSWER.new) after looking, `tp-commit`, `ttp obligation receipt o496`.
