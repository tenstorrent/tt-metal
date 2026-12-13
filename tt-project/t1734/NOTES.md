# Task 1734: served-worker rows in the audio-ref stage table (no device job, no measurement)

State 21:55 PST 12-12 (run 6800): the answer with rows is not in. Nothing measured, nothing sent.

## What is in
- sulphur's note ac9b95971a0161b8 (21:33 PST 12-12, reply to our 28c507e22b929dd8): a plan only. f201 moves to
  ltx-rt a03c58046a92 in its next tree move (sulphur task 10640; waits for f201's main update, which waits for a
  live stream on f201 to end); a worker change is queued that makes `warmup(prompt, rungs=..., rung_requests=...)`
  at load and after each model swap; "Once both are on f201, we reply on this note with one first-request time
  from a served worker."
- Our c4ad1a202f8c3cd2 (quad ladder question) was still in the outbox; the coordinator restated it in urgent
  note 70083eaf2389d3a9 (21:45 PST). No answer yet.
- Serving's tree (/home/smarton/sulphur/ltx-server at 298cfb0f5, read only): commit f26c2d574 sets
  `keep_audio_encoder` on every H3 build by default (`H3_KEEP_AUDIO_ENCODER`, default on;
  worker.py `h3_keep_audio_encoder`); no `rung_requests` call in that tree yet.
- Table updated with this state: /home/smarton/fasth3/private/audio-ref/STAGE-TABLE-1707.md, the paragraph
  "Follow-ups 18999 and 19001" at the end of 'LightX2V loaded as serving's main would' and the bullet
  "A served worker's rows" in 'Not known'.

## The wait
`ttp ack-wait probe --from sulphur --hash 28c507e22b929dd8 --after ac9b95971a0161b8 --peer-task 10640`
(exit 0 on the next reply from sulphur that names the note).

## On wake
1. Read the new notes from sulphur to FastH3 in /home/smarton/.tt-project/upstream.jsonl (the machine's inbox;
   `grep -n '"project": "sulphur"' ... | tail`, fields `fp`, `reply_to`, `spec`, `ts`): replies to
   28c507e22b929dd8, c4ad1a202f8c3cd2 and 70083eaf2389d3a9.
2. If it is another plan and no rows: hand off `waiting` again with `--after <that note>` added.
3. With rows: put first audio-ref request against warm (LightX2V and h3-10eros-max-r2v; line: within 1.0 s) and
   the ladder quad serves audio-ref jobs on into the two places of the table named above; confirm from the answer
   that the reference twins load with keep_audio_encoder (b59f548ea540) on a tree at or after a03c58046a92;
   result.json `message`: one chat line saying whether the line holds on a served worker.
