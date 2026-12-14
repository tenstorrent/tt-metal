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

## Step 2 (one device job): being built
- Box yyz2-d30u08 under its lock, tree-9d749251aa44 already there, label nr1, body 570 s, must end before 20:40 PST.
- Scripts here are copies of task 1814's (branch ttp/t1814-warm-up-for-the-split-recipe-with-a-voic) with new names
  and folders: go1824.sh, stage1824.sh, chain1824.sh, job1824.sh, drive1824.py, read1824.py, job.procs.
- Plan (job.procs): card ref2va process: 1 all new (c), 2 steady, 3 new voice same pictures (b), 4 steady,
  5 same voice new pictures (a), 6 steady, 7 (a) again, 8 and 9 controls (all kept). Plain process: warm-up,
  same pictures, new pictures (d), same, new pictures (d).
- Results: /home/smarton/fasth3/data/split-voice-newrefs/out1824/nr1/ ; chain logs .../chain1824/.

## Next step
Launch `ttp detach go1824 ... go1824.sh nr1 job.procs` from /home/smarton/fasth3/data/split-voice-newrefs/run/,
read rows with read1824.py, send the ROWS note, write result.json with gap / reconcile / conclusion lines.
If the box cannot take the job before 20:29 PST: report from records, device-split in cells_unrunnable
(blx04 fallback only as the spec words it).
