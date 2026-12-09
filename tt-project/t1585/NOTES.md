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

## Open

- STAGED.md placeholders UPSCALER_EXA / UPSCALER_EQ / FLASHPY_LINE / TIPTREE_ROW / TIPBUILD_LINE: fill from the
  next exabox call and the build.
- Shared build of the tip: own worktree `/home/smarton/fasth3/data/t1585/ltxrt-tip-ba296b2` (exabox tree name
  `ltxrt-tip-ba296b2`), then
  `ttp detach build1585 --idle-ok "waits on the exabox broker" -- tt-project/exabox/submit.sh /home/smarton/fasth3/data/t1585/ltxrt-tip-ba296b2 --build-only --node bh-glx-120-b05u08 --wait-node 180 --name build-ltxrt-tip --purpose "t1585 shared build of ltx-rt tip ba296b215de6"`.
  The guard admits it only once b05u08 has its `.ok` (task 1557's stage run ended rc 0) and is idle.
- Ledger: `ttp machines change add exabox` for the new tree folder `/data/smarton/fasth3/trees/ltxrt-tip-ba296b2`.
- Hand-off: result.json in the run folder, `no_push`, cells, o634 progress/receipt.
