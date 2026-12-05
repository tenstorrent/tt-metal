# Task 1321 notes (state at 06:50 PST 12-05, run 4838)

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

## Adapter v1.2 arm (label lxh12): what happened and what runs now
- blx04 job 739 (chain v12c, 05:51 PST) ended exit 7, cut by the clock (pytest timeout 553 s of the 600 s job), not a
  crash; no error or Traceback line in /home/smarton/fasth3/data/t1321/out/lxh12/run.log. Its split: 56 s from script
  start to "Cache does not exist. Loading PyTorch state dict.", 201 s host read and adapter merge (312 targets),
  153 s convert, then the leaf write reached 32 of about 63 G in about 140 s. Convert plus write needs about 730 s:
  no v1.2 leaf can be made in one 600 s job. The 32 G `.staging-*` folder (ours) was removed at 06:27 PST.
- Restructure (run 4838; "host work off the device", never a longer job):
  1. premerge1321.sh / premerge1321.py: base H3 + adapter v1.2 merged on the CPU by the tree's own reader
     (`MiniMaxH3TurboPipeline._read_transformer_state`, seeded rounding, so the same state the job would build), kept
     as safetensors shards under /home/smarton/fasth3/data/t1321/merged-v12 (about 62 G, ledger entry 7382), each
     shard read back and compared bit for bit. Detached job `premerge1321` of run 4838 (4 threads through fasth3-cpu).
  2. drive_t1321.py (made by mkdrive1321.py, edit 4): with T1321_MERGED the transformer is converted from that state
     with create_cache=False, so no leaf is written. run1321.sh sets it for lxh12 when no leaf exists; its
     T1205_COLLECT=2 mode runs the driver's reader on the CPU.
  3. v12m-1321.sh (detached job `v12m` of run 4838): waits for merged.json, host check (inputs, collect, reader),
     chain v12 (at most 2 jobs of 600 s; seeds 44, 42, 43 into /home/smarton/fasth3/data/t1321/out/lxh12/), then
     after1321.sh (v12 exports and rows, tables3.txt, decide3.txt, pages with a 'raw v1.2' column).
     Exit 0: all done. 21: no merged state. 23: host check failed, no job submitted. 22: clips missing after the jobs.
- Expected job time from script start: 56 s to the miss line, about 153 s convert, 41 s other loads, 156 s first clip,
  12.4 s each for clips 2 and 3: about 435 s; a clip may start until 530 s. Job cap of the task: 4, used 2 (733, 739).

## Next step
- v12m rc 0: read the v12 rows in decide3.txt (decisions 2 and 3), look at page3/s*/ (the v1.2 column and crops),
  VBench through fasth3-score only if v1.2 reads 'sharper'; write V12.md (point 6, with the seconds per clip from
  out/lxh12/renders.jsonl), remake ANSWER.md, remove /home/smarton/fasth3/data/t1321/merged-v12 (look first; close
  ledger entry 7382), final result.json with `message` = ANSWER.md and all 13 cells.
- rc 22: read tt-project/t1321/v12.log, v12.results and the job's run.log (last 20 lines, first error line). If the two
  jobs could not keep three clips, name the missing v12 cells unrunnable with the log lines and answer decisions 2
  and 3 from the seeds that exist, or for v1.3 only (the rule's last line). Never a longer job.
- rc 21 or 23: read the detached logs (state/runs/4838/premerge1321.log, v12m.log); fix on the CPU, relaunch v12m.
- Then remove own temp files (/home/smarton/fasth3/data/t1321/tmp/chk.jsonl, du-all*.txt, edit12.py, edit12b.py,
  edit_mk.py, ANSWER.new, premerge-home) after looking, `tp-commit`, `ttp obligation receipt o496`.
- For the coordinator update of 06:30 PST (order o496, message id 3206): nothing in this task's plan conflicts with
  it; the task keeps its Console benchmark part and the v1.2 arm was restructured rather than dropped.
