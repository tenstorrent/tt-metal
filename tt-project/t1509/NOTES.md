# Task 1509: Flash text request, speed defaults against dense (S, O, O2)
Rule (written before any clip): /home/smarton/fasth3/private/flash/RULE-1509.txt, sha256 71986e746150ff8fa5251a960c4a39cb92f5e75360a5a63e40b85597ef2b026e
(.sha256 beside it). O2 = the author's padded lengths: arm O's keys with the ladder rung 76800 dropped (O lands on 76800: packed
sequence 73475 in task 1465's flasho61 log), so the request pads to 82688. Decision seeds 45 and 46; seed 42 (43, 44) O2 as support.
Step 1 done: notes `FIRST: flash S keys` and the sulphur keys note (outbox 2, 9c8bfea36e7039f3) are out.
Step 3: land head 297e7379abb5, tree copy data/t1509/port/tree-297e7379abb5 (prepp1509.sh), build = task 1445's port build in place.
Deviation from the spec's "one job": a model load per arm (keys are load-time), a cold first clip ~95 s: three broker jobs, one per arm
(o251, o51, s51), run one at a time by seq1509.sh (starts 06:25 PST 12-08, the coordinator's update), each <= 600 s.
  detached: ttp detach seq1509b --idle-ok "waits on the blx04 broker" -- bash tt-project/t1509/seq1509.sh   (reruns skip done chains)
  results: tt-project/t1509/{o251,o51,s51}.results/.done, seq1509.log; clips data/t1509/out/{flasho251,flasho51,flashs51}/
Detached run name: seq1509b (rc file in the run dir of attempt 1: state/runs/5621/seq1509b.rc); log tt-project/t1509/seq1509.log.
Next: when seq1509b.rc exists is in seq1509.log: post step (copy post1465.sh pattern for t1509, difference videos, stills 40/120/200),
fasth3-score --list (subject, background, imaging), swim rows with the same step as BG-SvO, look, table, ROWS note, sulphur note, result.json.
## Run 5661 (12-08 10:25 EST)
All three arms done. post step: tt-project/t1509/post1509.sh detached as post1509 (run dir 5661; log post1509.log). Outputs data/t1509/post/{clips,stills,BG.txt,vb/list}.
Next: read stills + diff videos; fasth3-score --list data/t1509/post/vb/list (detached, no route option); compare with 1465 O/S rows (seed 42 O2 vs 1465 O); apply RULE-1509; ROWS note; sulphur note; result.json.
