# Task 1321 notes (state at 07:58 PST 12-05, run 4864: finished)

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

## Finished (run 4864, 07:58 PST 12-05)
- blx04 job 757 (v1.2 from the CPU-merged state, no leaf written): completed, exit 0, 06:44-07:30 PST; three clips
  from the same start noise as v1.3 (noise sha256 equal on seeds 44, 42, 43). Warm clip 11.5 / 11.1 s, first clip
  30.1 s, load 191 s. Job cap of the task: 4, used 3 (733, 739, 757).
- Verdicts by RULE-PIN.txt on three seeds (decide3.txt): 1 the pin stays (0 of 3 votes, part b fails); 2 'a rendered
  frame 0, which we replace by the picture' (within 10% on 3 of 3); 3 v1.2 is softer on 3 of 3 (detail -19% / -23% /
  -32%, fur -20% / -23% / -38%), v1.3 stays. VBench not run (the rule asks for it only on 'sharper').
- v1.2 on our stack reads like Console (mean detail of frames 8, 24, 120 at Console's recipe 1.41 / 1.26 / 1.29
  against 1.44 / 1.43 / 1.40): the adapter file separates ours from Console after the first frames.
- AI look at the 2x fur crops of all three seeds with the v1.2 row. No person has looked.
- V12.md (prose of point 6), mkanswer1321.py (figures of point 6 from the rows), ANSWER.md (the chat answer, final).
- Removed: /home/smarton/fasth3/data/t1321/merged-v12 (62 G; its merged.json kept as merged-v12.json here; ledger
  entry 7382 closed) and the temp files under /home/smarton/fasth3/data/t1321/tmp. Ledger entry 7365 (the data
  folder: tree copy, frames, clips) stays open until 12-12.
- Step 0 was answered by run 4837 (update of 06:50 PST); one line in the answer.
- Order o497 (message id 3231, 'fix everything'): nothing changed in this task for it; it measures and reports only.

## Next step
- None. Open for others: the still mouth outline over frames 1-4 from the pin's 8-frame hand-off (a shorter hand-off
  is sulphur's change; a follow-up in the hand-off of run 4864).
