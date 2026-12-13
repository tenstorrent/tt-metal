# Task 1734: served-worker rows in the audio-ref stage table (no device job, no measurement)

State 23:05 PST 12-12 (run 6815): the served first-request row is not in. Nothing measured. One reply sent.

## What is in
- Coordinator updates 22:35 and 22:48 PST 12-12:
  - Serving runs no reference job on a 4x32 quad mesh (each box is one galaxy; sulphur notes 72187384548b36cf,
    a899d379dd1934e9). The tree's quad ladder is not used by serving; follow-up 19001 (quad ladder measure) is
    dropped by the coordinator. Written in the table as a fact, nothing measured.
  - Sulphur's worker change (its task 10660) calls `warmup(rungs=73728, 75776, 77824, 79872, rung_requests=...)`
    at load and after each swap; its review passed.
  - `keep_audio_encoder` is on no serving box yet (note dffb4716b18d4bd7). f201 takes ltx-rt a03c58046a92 in its
    next tree move, about 01:10 PST 12-13; the first-request row from f201's served log (LightX2V and
    h3-10eros-max-r2v) is planned for about 01:30 PST 12-13, behind f201's export measure (note 624a6cec1f04faea).
- Our reply 9a4c18e63b0eeffd (22:57 PST, to note dffb4716b18d4bd7; text in `reply-dffb4716.txt`, 1485 characters)
  answers sulphur's two questions from the code of a03c58046a92:
  (b) what drops the traces bound at load: a job on a length not warm (pipeline_minimax_h3.py 4883-4887), a Sol
  schedule change (4280-4283, also marks every bucket cold), the first decode of a listed tile-overlap job
  (4598-4607); a swapped-in transformer has no traces (keyed by object, 4049); a task switch alone drops nothing
  (2449); coresident tasks never evict the transformer (2396-2420). Check: `pipeline._rung_captured(rung)`,
  `pipeline._buckets[rung].warm`. Bind again: the same `warmup(rungs=..., rung_requests=...)` (3501; it runs only
  lengths that are cold or uncaptured, 3604 and 3671). No device run tested a drop and a second bind.
  (d) no CPU helper for the padded length of a request shape: `packed_sequence_length` (packing.py:58),
  `select_bucket` (pipeline 460); text rows need a built pipeline (1571, 1633).
  Left out of the reply for length: a job at a bound length on its other rows table also counts as not warm
  (`warm = state.warm if rows_pins else state.warm_table`, 4881).
- Table updated: /home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md, paragraph "State 23:00 PST 12-12" at
  the end of 'LightX2V loaded as serving's main would' and two bullets in 'Not known'.
- Follow-up named in the hand-off, not written: a small CPU helper from a request shape to packed length and rung.

## The wait
One check over every watched thread (exit 0 on a new note from sulphur naming one of them, 1 while none):

    r=1; for h in 28c507e22b929dd8 c4ad1a202f8c3cd2 70083eaf2389d3a9 a4351d596b2a3ff8 ed44d2b8c3560c57 976e1c9d7685989d 9a4c18e63b0eeffd dffb4716b18d4bd7 a899d379dd1934e9 624a6cec1f04faea 72187384548b36cf; do ttp ack-wait probe --from sulphur --hash $h --after ac9b95971a0161b8 --after 1d3a084bee1bb4d6 --after 7d980a0eba48317a --after 72187384548b36cf --after dffb4716b18d4bd7 --after a899d379dd1934e9 --after 624a6cec1f04faea --peer-task 10640 >/dev/null 2>&1; c=$?; if [ $c -eq 0 ]; then echo "reply from sulphur naming $h"; exit 0; fi; [ $c -ne 1 ] && r=$c; done; echo "no new reply from sulphur on the watched threads"; exit $r

Consumed replies (the `--after` list): ac9b95971a0161b8, 1d3a084bee1bb4d6, 7d980a0eba48317a, 72187384548b36cf,
dffb4716b18d4bd7, a899d379dd1934e9, 624a6cec1f04faea. Threads ed44d2b8c3560c57 and a4351d596b2a3ff8 also carry
other tasks' traffic (voice match, tasks 1735 and 1736): a note there that is not about the first-request row is
added to `--after` and the wait goes on.

## On wake
1. Read the new notes from sulphur to FastH3 in /home/smarton/.tt-project/upstream.jsonl (fields `fp`,
   `reply_to`, `spec`, `ts`; newer than ts 1797145052, our reply).
2. A plan, an acknowledgement or another task's note, no rows: hand off `waiting` again with `--after <that note>`
   added.
3. With rows: put the first audio-ref request against a warm one (LightX2V and h3-10eros-max-r2v; line: within
   1.0 s) into the two places of the table; confirm from the answer that the reference twins load with
   keep_audio_encoder (b59f548ea540) on a tree at or after a03c58046a92; result.json `message`: one chat line
   saying whether the line holds on a served worker (no AI tag).
