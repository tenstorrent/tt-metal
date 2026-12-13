# Task 1732: FastH3's folder on yyz2-d26u08 removed on Quad's request (done, run 6796)

- Asked by Quad's note 97ccc2a24e4af2a0 (21:05 PST 12-12): the box's faults on tray 1 match task 1730's proof result, the
  repair (a new tray 1 board) has no date, and the lane folder held about 270 G on the root disk.
- Before: /home/smarton/fasth3-d26u08 was a real folder of 271 G, no process of ours used it, the lock yyz2-d26u08 was
  free, root disk 273 G free. The proof evidence is kept on the project host: /home/smarton/fasth3/data/t1730/ and
  tt-project/t1730/.
- Removed at 21:19 PST 12-12 (05:19:23 UTC 12-13) under `ttp lock yyz2-d26u08`:
  `ionice -c3 nice -n 19 timeout 110 rm -rf --one-file-system /home/smarton/fasth3-d26u08`, rc 0, `test ! -e` passed.
  Root disk after: 879 G, 291 G used, 544 G free (35%). Nothing else on the box was touched; no device run, no sudo.
- Ledger: machine changes 9775 (task 1730) and 8475 (task 1594, the same folder) closed.
- Box list: harness commit 426a8ff7 turns the box's line in bin/fasth3-lanes.txt into a comment (and the lanes test no
  longer requires the row). `machines.allowed` in project.json still names the box: a later set-up needs it.
- Quad told: reply to 97ccc2a24e4af2a0, queued as number 9 in the outbox, filed as 9297193887c6f041.
- A new set-up starts fresh (tree, venv, weights, caches) only after Quad's note of a repair and a clean tray-test run,
  under the box rules the owner gives then. tt-project/t1730/lane1730.sh and ready1730.sh expect the removed folder.
