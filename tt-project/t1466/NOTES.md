# Task 1466: head dip, which forward first leaves the authors' run

State at 18:27 PST 12-07 (run 5374). Read this first at the next wake.

## Done
- Step 0: the authors' per-forward files are all there (/home/smarton/fasth3/data/t1342/ref/ex4-s44-f22-card, 115 files).
- Step 1 (cell rule): Addendum 12 of /home/smarton/fasth3/private/head-dip/RULE.txt, 17:46 PST 12-07. Lines: a fed forward
  counts when its input PCC against the authors' x-in is 0.9999 or more; verdict (i) when latent frame 1's head-window
  PCC is under 0.980 and at least 0.010 under the lowest of frames 2-6 on a fed forward; verdict (ii) when no fed
  forward does that, every fed forward keeps frame 1 at 0.980 or more and the free-running request falls under 0.960
  after pass 1's last forward; anything else is reported as measured.
- Step 2 (cell row-map-test): drive_t1466.py (x0 and x-in saved per forward, the fed mode), cmp1466.py, rowmap1466.py;
  rowmap1466.txt holds the 17 ok lines (commit fb761e83d546).
- Step 3 submitted: chain c1466b (ttp detach, run folder tt-project/state/runs/5374) put blx04 job 733 in the broker's
  line at 18:15 PST 12-07: `run1466.sh full 570 free,fed srv`, 600 s, preemptable. One load of the switches-off twin,
  the free-running request, the fed request, then the as-served twin if the time left allows a second load.
  Still queued at 18:27 PST 12-07.

## What runs by itself when job 733 ends
chain1466.sh calls post1466.sh through harness/bin/fasth3-cpu:
1. cmp1466.py full srv -> forwards1466.txt and forwards1466.json here (per forward and latent frame, head window and
   whole frame, free-running and fed, the input PCC of each fed forward, the stage rows, the verdict by Addendum 12).
2. look1466.py auto /home/smarton/fasth3/data/t1466/look -> the authors' VAE on CPU decodes the x0 of the first
   forward that leaves (the authors', ours of the request that leaves, and for a pass-1 forward ours of the other
   request); look-head-f0-8.jpg and look-head-f0-4.jpg there, look1466.json there and here. About 10-20 min a small
   decode, 20-50 min a full-size one. The chain writes c1466b.done only after this ends.
Probe: `bash tt-project/t1466/probe1466.sh c1466b` (exit 0 once the chain ended and its post step wrote its line).

## Next step at the wake
1. Read c1466b.log, c1466b.post.log, forwards1466.txt. A failed job: quote its last 20 log lines and first error line
   (broker log /var/log/tt-device-broker/2026-12-08_021512_733.log). Exit 7 with one request kept: the rows of that
   request are still written; a second job needs T1466_CAP=2 and is the spec's "one job" already used, so say so.
2. Check each request's warnings and the fed forwards' input PCC (0.9999 to count).
3. Open /home/smarton/fasth3/data/t1466/look/look-head-f0-8.jpg before quoting a number of the forward that leaves.
   If the look did not run (memory, an error in c1466b.post.log): run it by hand through fasth3-cpu as post1466.sh does.
4. Verdict by Addendum 12. (ii): name the recipe rows of task 1431 that are the lever (read tt-project/t1431 narrowly).
   (i): step 6 if the budget carries it (the authors' one forward on CPU with each block's output saved, about 24 min
   for a pass-1 forward and about an hour for a pass-2 forward, then one more blx04 job with T1466_CAP=2).
5. Post ROWS head-dip forwards (at most 3 parts under 1,100 characters), ttp obligation receipt o569, delete the
   per-forward dumps no longer needed, du -sh /home/smarton/fasth3/data/t1466, result.json with the full answer.

## To say with the rows
- The start-picture rows (keyframe) and the text embeddings are ours in both requests, never fed (the twin's keyframe
  rows against the authors': head 0.9996, whole 0.9993).
- Fed mode: pass 2's last step returns our own result; the fed request's upscaled rows are our upscaler on the authors'
  pass-1 latent; forward p1.0 sees the same input in both requests.
- PCC rows locate a difference; the picture verdict stays measure D with its crops. The dy and D of look1466.json are the
  measure's search on decoded x0 frames, not row R1's D of an exported clip.
- Not known: other seeds, 10 s clips, the card's 0.54 small size.

## Ledger
blx04 change #8082: data folder /home/smarton/fasth3/data/t1466 (ends 2026-12-10 18:08 PST).
