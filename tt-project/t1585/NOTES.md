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
- 00:27 EST: copied the author's Flash script (19,169 B) into `/data/smarton/fasth3/t1451/flash/fl2va_bf16/`
  under `ttp lock exabox-stage,exabox` (one ssh, base64 in a here-document, sha256 checked before the rename:
  e03d0700...d8d8 = blx04's; output `exabox-copy5.txt`). Ledger entry #8456 (expires 12-13 10:00 EST). Flash is
  9 of 9 against blx04's `SHA256SUMS.fl2va_bf16`. This is the task's only change on exabox; no job submitted.
- Quad already knows of b05u08's chips: task 1557's note 46d491fb151d248e (`tt-project/t1516/NOTES.md` line 428).
- STAGED.md placeholders filled, node table brought to the 00:23 EST read. Local worktree for the tip removed
  (`git worktree remove`); the command below makes it again.

## Open

- Shared build of the tip: NOT submitted (no usable node). When a bh_wan_machines node has its `.ok`
  (`tt-project/exabox/submit.sh nodes` shows it usable and idle), from the project root:
  `git worktree add --detach /home/smarton/fasth3/data/t1585/ltxrt-tip-ba296b2 ba296b215de653fbed0076d0a75e3e1915e176db`
  then
  `ttp detach build1585 --idle-ok "waits on the exabox broker" -- tt-project/exabox/submit.sh /home/smarton/fasth3/data/t1585/ltxrt-tip-ba296b2 --build-only --node <node> --name build-ltxrt-tip --purpose "shared build of ltx-rt tip ba296b215de6"`,
  then `ttp machines change add exabox "tree /data/smarton/fasth3/trees/ltxrt-tip-ba296b2: shared build of ltx-rt tip ba296b215de6" --undo "<rm -rf of that folder over fasth3-exabox-conn ssh>" --expires 2026-12-13T10:00-05:00` (an ISO time: "2026-12-13 10:00 EST" is refused).
- Hand-off written 00:32 EST 12-09 (run 6006 `result.json`): `done` with the follow-up `continue: shared build of
  the ltx-rt tip on exabox`; o634 progress recorded twice, receipt still owed (no exabox node can take a FastH3
  job tonight).
