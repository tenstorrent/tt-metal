# Task 2026: room on /mnt/raid of yyz2-c21u08 (2026-12-16, times PST)

conclusion: 201.4 GiB free before, 208.1-208.2 GiB after; the lane's jobs can write again (start lines 201 and 202 GiB) with about 6 GiB of margin. 230 GiB is not reachable from finished-task data: about 22 GiB short, a decision on KEEP items is needed (table below).

State: all box work is done. Nothing of this task runs on the box or on the project host. No device job, no broker job, no sudo, no process killed.

## df of /mnt/raid (/dev/nvme5n1, 900,242 MiB)

| when | free MiB | free GiB | note |
|---|---|---|---|
| 17:05 | 206,188 | 201.36 | first read (`df -h`: 202G) |
| 17:13 | 206,233 | 201.40 | right before the first removal |
| 17:17 | 213,121 | 208.13 | right after the last removal |
| 17:18 | 213,059 | 208.07 | `df -h`: 880G 672G 209G 77% |
| 17:20 | 213,224 | 208.23 | after the du read |

Goal 230 GiB = 235,520 MiB: short by 21.8-22.4 GiB. Start lines of the open tasks' scripts: job guard 205,824 MiB (201 GiB, `tt-project/t1998/run1998-box.sh`), send guard 206,848 MiB (202 GiB, `chain1998-box.sh`): both pass, about 6.2 GiB over the send line.

## Removed: 29 folders of done tasks, 6,888 MiB (6.73 GiB)

Full table with the free space after each: `removed.md` (from `rm1.out`, `rm2.out`). Every folder: check passed right before the removal (only our files, no symlink or mount point leading out, no open file, no process, nothing written in the last 30 min), `rm -rf --one-file-system` at nice 19, rc=0, gone.

| owning task (done) | folders | MiB |
|---|---|---|
| 1823 | t1823 | 1,115 |
| 1693 | t1693 | 652 |
| 1713 | out/t1713-m2, -l4, -padw, -rungb, -floor, -pad, -rung | 1,680 |
| 1742 | out/t1742-h1 | 354 |
| 1637 (tree also 1653, 1666) | out/u1637, out/pt1637, out/pe1637, tree-e6b750851e27 | 537 |
| 924 | tree-606bbb2b9876, out/t924l | 404 |
| 1573 | tree-0d5718737a0f, out/flashld-f1d | 373 |
| 1603 | tree-6922546cce57, out/flashon/off-t1603-p10, -x10, -w10 | 749 |
| 1661 | tree-29a433ebbce3 | 264 |
| 1612 | tree-4d95a9387816 | 264 |
| 1630 | out/flashon-t1630-sc1, out/flashoff-t1630-sc1 | 496 |

Small rows, logs and notes of the 23 non-tree folders were copied first to `/home/smarton/fasth3/data/c21u08-kept/` on the project host (`keep1.out`: jsonl, log, md, tsv, csv, json, txt, rc files under 4 MB; rsync rc=0).

## Ledger (`ttp machines change`, yyz2-c21u08)

- Closed, undo not run again: #10164 (t1823), #8525 (t1603 w10), #8533 (t1603 x10), #8550 (t1630 sc1).
- Edited to say what is left: #8987 (task 924), #8507 (task 1573), #8513 (task 1603), #9777 (task 1713).
- Added: #11235 (record of this removal, undo none, expires in 1 h).
- Left open, untouched: #8470 (the lane), #9780, #9789, #9802, #9803 (task 1713's kit files, in/t1713, jobs), #8515, #9660, #9949, #10260, #10268, #10480, #10826 and the rest (`list-after.txt`).

## What is left on the lane (du at 17:20, MiB; `du-after.out`)

Lane total 523,821.

| item | MiB | who uses it | verdict |
|---|---|---|---|
| cache/dit LightX2V device cache | 63,578 | LightX2V jobs only (written 12-13) | KEEP; candidate 2 |
| cache/dit HyperFlow device cache | 63,578 | task 2019 now | KEEP |
| models/minimax-h3/text_encoder (raw weights) | 63,636 | cold cache builds; a 48 G device cache of it exists | KEEP; candidate 1 |
| models/minimax-h3/transformer | 63,211 | full H3, adapter folds (task 2003) | KEEP |
| cache/dit text_encoder device cache | 48,018 | every job | KEEP |
| cache/dit ErosMax device cache | 39,543 | tasks 1971, 1998, 2021, 2022 | KEEP |
| models/erosmax-v1 | 38,360 | same | KEEP |
| cache/dit Flash device cache | 36,706 | tasks 2003, 2011 | KEEP |
| cache/jit | 28,017 | every job (in use) | KEEP |
| models/flash | 26,164 | tasks 2003, 2011 | KEEP |
| t1758 (staged scorer; its cache/jit about 10,026) | 12,784 | scorer route | KEEP (spec) |
| models/minimax-h3/vae | 9,934 | every job | KEEP |
| t1895, t1847, build-a29b7b89691c | 6,538 + 265 + 2,065 | task 1895, until ltx-rt-mac's verdict | KEEP (spec) |
| models/lightx2v-h3-turbo, upscaler | 3,986 + 348 | LightX2V, two-pass | KEEP |
| uv-cache | 3,287 | regenerates | KEEP; small candidate |
| build-91b739f8f40b | 2,065 | shared build of the open tasks | KEEP |
| t2003 | 1,125 | task 2003 (open) | KEEP |
| t2019, t1999, t1998, t1971, t2010 | 334, 29, 22, 21, 16 | open tasks | KEEP |
| trees (6 x about 265), venv, in, hf-home, jobs, out (308) | about 2,400 | READY's trees, kit, lane proof clips | KEEP |

Open tasks on the box: 1971 (LCM cells: ErosMax, Mystic, upscaler, text_encoder), 1998 (Sol on the web default: ErosMax), 2003 (Flash sound: Flash, base transformer), 2011 (Flash sparse schedule: Flash), 2019 (HyperFlow 8: HyperFlow cache), 2021 and 2022 (ErosMax), 2024 (CPU only). The redo of the mallow set on Harry's clip (user msg 6912) needs LightX2V, HyperFlow, Flash, old 10Eros, full H3 and ErosMax fast wherever it runs.

## For the coordinator's decision: about 22.3 GiB more for 230 GiB

One of the first two alone covers it.
1. models/minimax-h3/text_encoder, raw weights, 63.6 G. A copy is on the project host (`/home/smarton/models/minimax-h3`). Not checked: whether a job with a warm device cache still opens the raw file. A cache miss on a new key would need it back (about 250 KiB/s over the shared queue is too slow: it would be re-fetched from the public source).
2. LightX2V device cache, 63.6 G. Rebuilds from the weights at a cold-build cost. Not a candidate if the Harry's-clip set runs LightX2V on this box.
3. Not candidates today: the HyperFlow cache (task 2019), the Flash cache and models/flash (tasks 2003, 2011), the base transformer.
4. Small: uv-cache 3.3 G, t1758/cache/jit about 10 G (both regenerate; the scorer's was in use at 17:05).
5. FastH3 folders outside the lane and outside this task's scope: /mnt/raid/smarton/fasth3-checks 3.8 G (#10075), fasth3-score (#8497), fasth3-t1932 (#10791), fasth3-t1895.

My pick: item 1 after a one-job check that a warm ErosMax or Flash job does not open the raw text_encoder file; else item 2 once the Harry's-clip set is placed elsewhere.

## Seen, not mine

Folder t2022 and tree-02218692c3c6 were on the lane at 17:05 and gone at 17:18. `rm2026.sh` cannot accept either name (its list is fixed): another task removed its own staging.

## Tools (this folder)

- `run2026.sh check|keep|rm`: one ssh login per call, pipes `chk2026.sh` or `rm2026.sh` to the box.
- `chk2026.sh`: read-only check of message id 5106 (owner, links out, mount points, open files, processes, fresh files).
- `rm2026.sh`: accepts only the fixed list of 29 names, repeats the check right before each removal, refuses anything with 1895 in its name.
- `look2026.sh`: read-only sizes and listings.
- Outputs: `check1.out`, `look1.out`, `keep1.out`, `rm1.out`, `rm2.out`, `after1.out`, `du-after.out`, `list-after.txt`, `removed.md`.
