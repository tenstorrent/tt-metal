# t1824 notes (run 7160, started 19:37 PST 12-13)

Task: what a stream clip on the ErosMax split recipe with a voice pays for the encode of new references
(pictures new each clip, voice the same), pictures and voice apart, beside its plain first + last twin.
Builds nothing (no_push).

## Step 1 (records and code): done
- The kept reference rows (ltx-rt 2e1ce1686eb7) are keyed per item (shape, dtype, sha256 of the prepared bytes),
  not per set and not by position; 32 items are kept. A kept voice is reused when only the pictures change:
  kept per item: yes. No voice-keep cut to name.
- In the split recipe the small (2/3 size) copies of the two pictures go through the same encode call:
  a clip with new pictures encodes 2 full + 2 small pictures.
- Split of the 0.40 s all-new encode (0.390, 0.395, 0.412 s in records):
  voice 0.159 s (sv1 row 12, new voice only), 2 small pictures 0.129 s (sv2 row 4), 2 full pictures about 0.12 s
  (by subtraction), lookup 0.008 s. Pictures together 0.23-0.25 s.
- Plain split twin (sv1 rows 1-3): 7.69-7.73 s, picture encode 0.273-0.276 s on every clip, same pictures or not.
- Voice steady (card file, tip): 8.013, 8.037 s; all new 8.586 s (task 1814 wu1).
- Sources: /home/smarton/fasth3/data/split-voice/out/{sv1,sv2,sv5}/results.jsonl,
  /home/smarton/fasth3/data/split-voice-warmup/out1814/wu1/results.jsonl.

## Step 2 (one device job): launched 19:52 PST, waiting in the lock of yyz2-d30u08
- Launched: `ttp detach go1824 --idle-ok "waits on the yyz2-d30u08 lock" -- env TTP=<ttp> /home/smarton/fasth3/data/split-voice-newrefs/run/go1824.sh nr1 job.procs`
  (log and rc: tt-project/state/runs/7160/go1824.log, go1824.rc). At launch the lock was held by task 1809's job,
  2 more ahead. No start after 20:29 PST (guards in go1824.sh and chain1824.sh); then the answer comes from records.
- Scripts here are copies of task 1814's (branch ttp/t1814-warm-up-for-the-split-recipe-with-a-voic) with new names,
  folders and plan; stage1824.sh copies only the inputs (the tree of 9d749251aa44 is on the box).
- Plan (job.procs): card ref2va process: 1 all new, 2 steady, 3 new voice only, 4 steady, 5 new pictures only,
  6 steady, 7 new pictures only, 8 and 9 all kept. Plain process: warm-up, same pictures, new pictures, same, new.
- Results: /home/smarton/fasth3/data/split-voice-newrefs/out1824/nr1/ ; chain logs .../chain1824/ ;
  `python3 tt-project/t1824/read1824.py nr1` prints the rows and the differences.
- The chain adds the box-hours row itself and removes the job's lossless frames on the box when rc is 0.
- Code check done: the plain path (`_encode_keyframes`, pipeline_minimax_h3.py:2993 on ltx-rt) keeps nothing: it
  encodes 2 full + 2 small pictures on every clip (0.274 s).

## Step 2 result (job ended 19:59 PST, 291 s, rc 0; box-hours row added; frames removed on the box)
- Rows: /home/smarton/fasth3/data/split-voice-newrefs/out1824/nr1/read.txt ; write-up: .../README.md
- voice steady 8.063 s (n=3); new pictures + same voice 8.466 (n=2, encode 0.287); new voice 8.275 (encode 0.157);
  all new 8.640 (encode 0.395); plain twin 7.651 same pictures, 7.707 new pictures (encode 0.274 always).
- Stream clip: +0.40 s over steady (encode +0.28, between forwards +0.10), +0.76 s over its plain twin.
- ROWS note sent 20:02 PST.

## Next step
Write result.json (status done; gap / reconcile / conclusion lines; cells records-split, device-split; follow-up
proposal: the 0.10 s between forwards on a changed reference set). Nothing else is open.
