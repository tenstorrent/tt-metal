# Task 1466: head dip, which forward first leaves the authors' run

State at 19:35 PST 12-07 (run 5409). The task's answer is posted; read this only for a follow-up.

## Answer
- Verdict by Addendum 12 of /home/smarton/fasth3/private/head-dip/RULE.txt: (ii) drift, for the twin with every speed
  switch off. Fed the authors' input, each of our 11 forwards (8 small, 3 refine) returns the authors' result: head
  window of latent frame 1, PCC 0.9976 to 0.9997 (lowest at small forward 6, p1.5). Free-running it falls: 0.9868 at
  small forward 6, 0.9469 after the small pass, 0.9262 after the upscaler, 0.8136 final.
- As-served twin: fed 0.9958 to 0.9986; free-running 0.9760 after the small pass (the rule's line is 0.960), 0.9233
  final. The rule gives it no verdict: as measured.
- Step 6 (block search) not run: it is only for verdict (i).
- Rows: forwards1466.txt and forwards1466.json here (written 18:43 PST 12-07 by cmp1466.py full srv).
- Job: blx04 job 733, 18:15 to 18:43 PST 12-07, exit 0, four requests kept (full free, full fed, srv free, srv fed),
  no warnings. Chain c1466b (c1466b.log, c1466b.results, c1466b.post.log).
- Crops: /home/smarton/fasth3/data/t1466/look/look-head-f0-8.jpg and look-head-f0-4.jpg (x0 of small forward 7, p1.6,
  decoded with the authors' VAE on CPU: the authors' D 1, ours free-running D 4). look1466.json there and here.
- Notes: ROWS head-dip forwards, 3 parts, 19:26 PST 12-07 (tt-project/state/runs/5409/progress.md lines 2, 3, 10).

## Lever (task 1431's rows)
The gap is there before the upscaler, so rows that act on the small pass: P (one pass at full size), B1 and B6 (start
picture held in the small pass; repeated frames on the pan), A (5/6 size). Rows at full size (B2, hold in the refines)
cannot act.

## Lead, not tested
Free-running, the sound latent leaves before the picture (switches off, small forwards 4-8: sound x0 0.952 0.840
0.678 0.684 0.688; sound input 0.9998 0.9984 0.9865 0.921 0.813; picture input, head window of latent frame 1,
0.99999 0.99999 0.99996 0.9995 0.9954). At small forward 6 the picture input is still the authors' and only the sound
is off. On identical input at forward 1 our sound x0 is 0.9827 (switches off), 0.9885 (as served); fed, it reaches
0.9995 by small forward 8. A job with the authors' sound fed and the picture free-running, and the reverse, would test
whether the sound moves the head (follow-up in run 5409's result.json). It needs its own rule addendum first.

## Not known
Other seeds, 10 s clips, the card's 0.54 small size, whether the sound drift moves the head.

## Probe
probe1466.sh was fixed in run 5409: it now reads a chain whose jobs all have their result line as waiting on the CPU
step, not on the broker, and passes once the rows table is written after the last job.

## Ledger
blx04 change #8082: data folder /home/smarton/fasth3/data/t1466 (ends 2026-12-10 18:08 PST).
