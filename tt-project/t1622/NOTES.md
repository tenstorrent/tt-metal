# t1622 notes (Flash first + last rungs at 1536x672 and 768x1344, seed-44 on-against-off pairs)

## State, run 6121 (2026-12-09, 03:25 EST)
Done:
- Fitted pictures (fit1622.py): /home/smarton/fasth3/data/t1622/frames/ex4-{first,last}-z{1536x672,768x1344}.png + FIT.json.
  1536x672 = the tree's own cover crop (Lanczos 1536x878, rows 103..775). 768x1344 = Lanczos 2352x1344, columns 168..936
  (hedgehog side; rabbit and right-hand sign are out of both portrait pictures).
- Windows per canvas fixed from gridded previews (data/t1622/tmp/*-grid.png); they go into the rule file.
Not done yet (in order):
1. Rule file /home/smarton/fasth3/private/flash/RULE-add-1622.txt + .sha256 (copy in tt-project/t1622/), before any clip is opened.
2. drive_flash1622.py (copy of t1603/drive_flash1603.py, mode e allowed at the two sizes), box-side job1622.sh (copy of
   t1603/lane/job1603.sh; build-a29b7b89691c, tree-b3c81d4fdda5; fitted pictures per plan size), t1622-on.env / t1622-off.env,
   lanehold1622.sh, lane1622.sh; stage to yyz2-c21u08 (ledger entry), `ttp detach lane1622 --idle-ok ...`.
   The box build is usable only once DONE-build-a29b7b89691c and DONE-check-a29b7b89691c both exist (check was missing at 03:12 EST).
3. Measures off the device box (tool copies under tt-project/t1622/tools/ with a 1344x768 self-check), pairs folder, table.
4. table1611.py RENDERED + SHAPES-72.txt, ROWS note, note to sulphur, obligation o569 receipt, result.json.

## Box facts
yyz2-c21u08, folder /mnt/raid/smarton/fasth3-c21u08, lock `yyz2-c21u08`; job call:
`ttp lock yyz2-c21u08 -- ssh -o BatchMode=yes yyz2-c21u08 /mnt/raid/smarton/fasth3-c21u08/bin/job<N>.sh flash <tag> <budget 150..570> <label> <plan> [<env under tasks/>]`
exit 0 done, 7 send again, 75 busy, 4 chips missing (tell Quad), 6 failed, 3 input missing.
Plan token: `(w)?ex4s-z<size>-n<243|362>-f6-e-s44` (w = warm clip). COLD_S 243: 110 s, 362: 170 s; WARM_S 30 / 50 s.
