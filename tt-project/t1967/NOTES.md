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

## State
- 05:45 PST 12-16: kit written, not yet staged or sent.

## Next step
1. Stage tree + job folder, `run1967.sh 570 x check`, `ttp killscan`.
2. `ttp note "scale: ..."`, then
   `ttp detach t1967-chain --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t1967/job/chain1967.sh c1 run1 3`
3. After the job is sent: the gap row of the 05:35 PST update (`ref-short-buffer`, 0.105 s, 7e0d7e11c5af, task 1957).
4. Rows: /home/smarton/fasth3/data/t1967/out/run1/rows.jsonl -> note 'ROWS late buffer', reply to f9655c783dc25b24,
   result.json (cells alloc-late, memory, long-seconds, short-after; no_push).
