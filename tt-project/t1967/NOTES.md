# Task 1967: the large condition buffer allocated late in a process (one blx04 job)

Question (open point of task 1957's review): since ltx-rt 7e0d7e11c5af short references bind the 8192-row
condition buffer, so the 149632-row buffer is first allocated by the first long reference, possibly late in a
server's life. Does that late allocation succeed on 4x8, and what memory is left?

## Kit (this folder; staged copy in /home/smarton/fasth3/data/t1967/job)
- `drive1967.py`: one process. Steps: w w (warm, short refs) | a a a (seeds 42-44, short) | m (memory) |
  L (first long reference: voice + first + last + seven more 1344x768 pictures = 9072 condition rows; a 39-frame
  video reference takes its place if that form is refused for another reason than memory) | m | e (first `a`
  request again: the byte pair) | L2 (long again, new inputs: steady long seconds; optional) | m (end, per chip).
  Memory = the tree's own report (`models/tt_dit/utils/dram_probe.py`, switched on only around the call) plus the
  allocator views (DRAM, L1, L1_SMALL, TRACE: allocated, free, largest free block per bank).
- `run1967.sh <budget> <label> [run|check]`: the job (ErosMax fast v1t, serving's keys, as task 1957's job 022).
- `chain1967.sh <name> <label> [tries]`: sends it through `blx04-submit.sh` (the template, names changed).
- `wait1967.sh <name>`: the retry_when.
- Tree: /home/smarton/fasth3/data/t1967/tree = origin/ltx-rt a4828ebf596f (contains 7e0d7e11c5af);
  build /home/smarton/fasth3/data/builds/91b739f8f40b (its key).
- blx04 reason: ErosMax fast weights and a build of the ltx-rt tip are on blx04 only.

- `table1967.py <out folder> [-v]`: the rows as text (stage sum and residue, set-up and forward, memory per bank).

## State
- 05:44 PST 12-16 (run 7889): tree and job folder staged, collect-only check passed, `ttp killscan` clean, chain
  `c1` (label run1, 3 tries) launched detached as `t1967-chain`; its log and rc are
  tt-project/state/runs/7889/t1967-chain.{log,rc}, its steps /home/smarton/fasth3/data/t1967/chain-steps.log.
- 05:48 PST: the submit is still refused by device-lint (6 tries): another owner's job waits in blx04's queue.
  The chain retries every 30 s by itself (users first, not bypassed). No rows yet.
- Gap row of the 05:35 PST update (`ref-short-buffer`, 0.105 s, 7e0d7e11c5af, task 1957): recorded by another
  run at 06:01 PST (root commit 72e44f8a0b59, scope `reference`, so it is not counted into the plain 10 s clip's
  gap). This task wrote neither the owners file nor the gap table.
- 05:56-05:59 PST: blx04 broker job 039 ran the whole sequence (exit 0, 694 s submit to end, booked in box hours).
- 06:06 PST (run 7904): RESULT in `ROWS.md`. The late allocation succeeds: free memory per chip 12.549 GB of
  33.508 GB before (37.5 %), 12.501 GB after (37.3 %), largest free block 1497 MB a bank both times; first long
  call 50.83 s, second 14.40 s (36.4 s once per process, compile); the short request repeated after the long one
  is byte-equal (video and audio). Per-chip read failed (`MeshDevice` has no `get_devices`): the memory rows are
  the mesh allocator's view. Note `ROWS late buffer` sent; reply to sulphur filed as f6747fbfc498a3e8.

## Next step
None: the task is done (hand-off in tt-project/state/runs/7904/result.json).
