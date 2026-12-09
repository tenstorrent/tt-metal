# t1630: Flash text 10 s 1536x672 rung 73728: background row on scene sc1, and the seed-43 landmark track

Measurement and notes only (order o569). No code change, no push.

## State (05:35 EST 12-09)
- Step 1 chain: `ttp detach lane1630 ... -- bash tt-project/t1630/lane1630.sh` (waits on the yyz2-c21u08 lock, renders
  ON `flashon-t1630-sc1` and OFF `flashoff-t1630-sc1`, seeds 42, 43, 44, fetches to
  /home/smarton/fasth3/data/t1526/out/<label>/, then after1630.sh: rows, look rows and pairs on yyz2-c31u02 into
  /home/smarton/fasth3/private/flash/text-rung-shapes/t1630-sc1/). Last line of its log: `AFTER1630 DONE rc=<n>`.
- Lane check before the launch: yyz2-c21u08 READY, in/cases.json has ex4, mo, sc1; tree-6922546cce57/COMMIT is
  6922546cce577d660645746e0c2615bc3dc90017; bin/job1603.sh and tasks/t1603-{on,off}.env as task 1603 left them.
- Seeds: the spec says 42, 43, 44 (the rule's 15 s line names 43, 44, 45): the spec is followed.
- Step 3 (seed-43 tracking-shot landmark track, frames 100-170): track1630.py on yyz2-c31u02, see below.

## Next step
Read lane1630.log's last line; then means-sc1.txt, rows-sc1.txt, the pairs; step 4 (TABLE.txt section 6,
t1611/table1611.py entry ("text", 10, "1536x672"), ROWS note, note to sulphur, o569 receipt).
