# Task 1466: head dip, which forward first leaves the authors' run

State at 20:40 PST 12-07 (run 5435): finished. The first answer (verdict (ii) drift) is posted. The sound job
(coordinator's update of 19:33 PST 12-07) ran: blx04 job 770, 19:53 to 20:09 PST 12-07, exit 0, 4 requests kept. Its
rows are written (sound1466.txt, sound1466.json; the CPU step ended 20:32 PST) and posted: ROWS head-dip sound, 3
parts, 20:34 PST 12-07 (tt-project/state/runs/5435/progress.md). Outcome by Addendum 13: as measured, no verdict.
No further device job. Nothing of this task is running.

## Sound job (ran): rows
Order (coordinator, 19:33 PST 12-07): one blx04 job, switches-off twin, seed 44, one load: (a) the picture free with
the authors' sound fed into each forward (token sfed), (b) the authors' picture fed with the sound free (token vfed);
(a) again on the as-served twin if time allows (it ran: srv-sfed). No tree change. Never 1200.
- Rule: Addendum 13 of /home/smarton/fasth3/private/head-dip/RULE.txt (lines 381-419, written 19:39 PST 12-07, before
  the job). 'the sound moves the head': in (a) the fed sound counts (input PCC 0.9999 or more) at every small forward,
  the head-window PCC of latent frame 1 is 0.990 or more at p1.0-p1.7 and the decoded head shift D at small forward 7
  (p1.6) is within 1 px of the authors' (1 px; free-running read 4). 'it does not': the fed sound counts, the head
  window is under 0.960 after p1.7 and D is 2 px or more from the authors'. Anything else: as measured, no verdict.
- Rows (sound1466.txt; head window of latent frame 1, our x0 against the authors', small forwards 1-8 then refines 1-3):
  - (a) switches off: 0.9989 0.9989 0.9991 0.9980 0.9985 0.9933 0.9854 0.9741 | 0.9307 0.9371 0.9334; fed sound input
    1.000000 at every forward. Job 733 free: ... 0.9868 0.9754 0.9469 | 0.8363 0.8275 0.8136; fully fed 0.9976-0.9997.
  - (b) switches off: 0.9989 0.9957 0.9989 0.9993 0.9982 0.9899 0.9985 0.9991 | 0.9988 0.9993 0.9996 (the fully fed
    level; only p1.5 is 0.0077 under). Its sound x0 leaves by itself: 0.9827 0.9888 0.9740 0.8757 0.7829 0.6842 0.6672
    0.6711.
  - (a) as served: 0.9968 0.9976 0.9968 0.9961 0.9959 0.9913 0.9859 0.9744 | 0.9213 0.9247 0.9216: the same as its
    free-running row of job 733 (0.9760 after the small pass, 0.9233 final).
  - Exported clips, head dip D (row R1, px; c1466s.post.log): the authors' 0, full-free 10, full-fed 0, full-sfed 2,
    full-vfed 0, srv-free 2, srv-fed 0, srv-sfed 3.
- Decoded x0 of small forward 7 (p1.6, the authors' VAE on CPU; look-sound/look1466.json): head shift D the authors'
  1, free 4, fed 1, (a) 2 px.
- By Addendum 13 (a) lies between the two lines (0.990 or more only through p1.5, 0.9741 after p1.7, which is not
  under 0.960; D 2 px, within 1 px of the authors'): as measured, no verdict. Reading: with every switch off the
  drifting sound adds to the dip (clip D 10 -> 2 px with the authors' sound); as served the fed sound changes nothing.
  With the sound fed both twins sit at the same gap (0.974 after the small pass, 0.92-0.93 final, D 2-3 px): the
  picture's own drift over the small pass. The sound is not the lever for the served dip; no further job (the 'one
  more job' branch is only for 'the sound moves the head').
- Crops of the exported clips opened at 20:20 PST (/home/smarton/fasth3/data/t1466/dip/look-head-f0-8.jpg): the
  authors' head rises (dy -1 -3 -6 -10) with the arms out; full-free ducks (4, 9, 10); full-sfed, srv-free and
  srv-sfed move down 2-3 px and lower the arms from frame 3; full-fed, srv-fed and full-vfed look like the authors'.
- Crops of the decoded small forward 7 opened at 20:33 PST (/home/smarton/fasth3/data/t1466/look-sound/
  look-head-f0-8.jpg and look-head-f0-4.jpg): (a) sits 2 px low in frames 1-2, between free and the authors', and
  holds the arms slightly lower at frames 3-4.
- CPU step: the chain's post1466.sh ran on blx04 through fasth3-cpu at nice 19. Its last part, the decode of (a)'s
  x0 of p1.6, started 20:10 PST and ended 20:32 PST (1269 s; the three earlier decodes took about 950 s each; the
  host's load was 67). The coordinator's update of 20:17 PST 12-07 (a CPU step with more than 10 minutes left moves
  to yyz2-d26u02) was answered at 20:19 PST with 'under 10 minutes left', read from the earlier decodes. That was
  wrong by 2 minutes: it ran 12 more. Moving it then would have meant a restart on the other host.
- Disk: the lossless dumps are deleted (3 yuv, 350 x0 npy, 7 decoded-frame npy; 491 MB). `du -sh
  /home/smarton/fasth3/data/t1466`: 302M (793M before). Kept: the records, 7 mp4 clips, the crop sheets, the tree.

## First answer (posted)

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

## Lead (tested by the sound job above)
Free-running, the sound latent leaves before the picture (switches off, small forwards 4-8: sound x0 0.952 0.840
0.678 0.684 0.688; sound input 0.9998 0.9984 0.9865 0.921 0.813; picture input, head window of latent frame 1,
0.99999 0.99999 0.99996 0.9995 0.9954). At small forward 6 the picture input is still the authors' and only the sound
is off. On identical input at forward 1 our sound x0 is 0.9827 (switches off), 0.9885 (as served); fed, it reaches
0.9995 by small forward 8. The sound job above fed the authors' sound with the picture free-running, and the reverse.

## Not known
Other seeds, 10 s clips, the card's 0.54 small size, why the switches-off twin's picture follows the sound drift and the
as-served twin's does not (one seed), whether the sound's own drift (0.98 at forward 1 on identical input, 0.68
free-running) is heard.

## Probe
probe1466.sh was fixed in run 5409: it now reads a chain whose jobs all have their result line as waiting on the CPU
step, not on the broker, and passes once the rows table is written after the last job.

## Ledger
blx04 change #8082: data folder /home/smarton/fasth3/data/t1466 (ends 2026-12-10 18:08 PST).
