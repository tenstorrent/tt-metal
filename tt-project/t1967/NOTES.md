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
- Gap row of the 05:35 PST update (`ref-short-buffer`, 0.105 s, 7e0d7e11c5af, task 1957): NOT recorded.
  `fasth3-gap-row` sums every row of tt-project/t879/measured.json into the gap left of the plain 10 s clip and has
  no way to leave a row out, and the update says not to record it in that case. Owners file and gap table untouched.
  (`ref2va-setup`, 0.508 s, task 966, is already counted that way.) Follow-up: a scope for reference-only rows.

## Next step
1. `bash /home/smarton/fasth3/data/t1967/job/wait1967.sh c1` (exit 0 once the chain ended; prints its exit code:
   0 done, 6 failed, 7 preempted or cut three times).
2. `python3 tt-project/t1967/table1967.py /home/smarton/fasth3/data/t1967/out/run1` -> save as `ROWS.md` here.
   Read: clip `06-L-s45` (`alloc_ok`, buffers before/after, misses, wall, sections), memory rows before/after the
   long reference (DRAM free and largest free per bank; under about 10% free = tight), `pair` row (video_equal),
   `09-L2-s46` (steady long seconds: first long call minus this = compile + first allocation).
   A failed job: quote the last 20 lines of out/run1/run-*.log and its first error line.
3. `ttp note "ROWS late buffer ..."`; `ttp note --reply f9655c783dc25b24 "<text> [Authored by AI]"` (allocation
   succeeds or not, memory left, set no key, warming one long reference at load needed or only saves seconds; the
   off switch's lowest commit is 7e0d7e11c5af, the served tree c43101b15110 does not contain it).
4. `bin/fasth3-box-hours` row if the chain did not book it; `tp-commit` ROWS.md and notes; `tp-commit --check`;
   result.json done (cells alloc-late, memory, long-seconds, short-after; no_push; `message` for chat c3897f6).
