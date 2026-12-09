# Task 1585 notes (exabox lane for tonight's device jobs)

Run 6006, started 00:04 EST 12-09. Coordinator update 00:13 EST narrows the task: staged list as written; step 3
only for HyperFlow Flash and the ltx-rt tip ba296b215de6 as the shared build; other boxes without yyz2-d30u08 and
yyz2-c21u08; no note to sulphur (the coordinator sent it 21:12 PST); no device job of our own.

## Done

- Read of exabox at 00:12 EST 12-09 (05:12:33 UTC): `exabox-read2.txt` (script `read2.remote.sh`).
- Nodes: only bh-glx-120-b05u08 is ours tonight (FastH3 job 266835 of task 1557 runs on it since 00:12 EST);
  5 drained, b04u02 held 5 d, b04u08 another user's job until about 05:58 EST.
- Sums compared: Flash 8 of 8, base H3 60 of 60, both adapters equal to blx04's. Nothing needs copying for a
  Flash job. blx04 upscaler sha256 e45171c8…e4e9 (computed 00:22 EST).
- Tip ba296b215de6 exabox build key 8dbf2bb0fb0881e50c0a3ea60dee997cb89d4640 (same as 632e733c626); on no
  exabox tree. Computed with a temp index: `GIT_INDEX_FILE=/tmp/x git read-tree <commit>`, then fh_build_key's pipeline.
- `tt-project/exabox/STAGED.md` written (node table, weights, trees, Flash job header and submit line, other boxes).

- Reads of 00:22:54 and 00:23:55 EST 12-09 (`exabox-read3.txt`, `exabox-read4.txt`): bh-glx-120-b05u08 is idle
  but out. Task 1557's stage job 266835 (00:12:26-00:13:53 EST) FAILED exit 77: "device open failed (Query
  mappings failed on device 0 (0000:01:00.0): No such device)"; in jobs 266829, 266833 and 266835 no chip
  answered a clock or firmware read. The toolkit wrote `nodes/bh-glx-120-b05u08.bad` at 00:21:59 EST; there is
  no `.ok`. So the guard admits no build or device job there (only `stage-check*`/`stage*`), and no other node
  of bh_wan_machines is free (5 drained, b04u02 held, b04u08 another user's job). Exabox takes no FastH3 job tonight.
- Upscaler on exabox sha256 e45171c8...e4e9 = blx04's. Tip tree `ltxrt-tip-ba296b2` not on exabox, no build
  with key 8dbf2bb0. Author's Flash script (19,169 B) not on exabox (only the CPU test needs it).
- Nothing submitted, nothing changed on exabox by this task so far; no ledger entry needed yet.

## Open

- Shared build of the tip: NOT submitted (no usable node). When a bh_wan_machines node has its `.ok`
  (`tt-project/exabox/submit.sh nodes` shows it usable and idle), from the project root:
  `git worktree add --detach /home/smarton/fasth3/data/t1585/ltxrt-tip-ba296b2 ba296b215de653fbed0076d0a75e3e1915e176db`
  (exists now; removed at hand-off if the build is not started), then
  `ttp detach build1585 --idle-ok "waits on the exabox broker" -- tt-project/exabox/submit.sh /home/smarton/fasth3/data/t1585/ltxrt-tip-ba296b2 --build-only --node <node> --name build-ltxrt-tip --purpose "shared build of ltx-rt tip ba296b215de6"`,
  then `ttp machines change add exabox "tree /data/smarton/fasth3/trees/ltxrt-tip-ba296b2: shared build of ltx-rt tip ba296b215de6" --undo "<rm -rf of that folder over fasth3-exabox-conn ssh>" --expires "2026-12-13 10:00 EST"`.
- STAGED.md: fill the placeholders (UPSCALER_EXA/EQ, FLASHPY_LINE, TIPTREE_ROW, TIPBUILD_LINE), add the 00:22 EST
  node state; commit; o634 progress; result.json (`no_push`, cells, cells_unrunnable, the continue follow-up).
