# Task 1451: exabox lane for picture jobs (order o569, message id 3833)

State at 17:35 PST 12-07 (run 5371). Times are PST. Handed off `blocked`: no exabox node passes the charter's
pre-check, so no smoke clip exists.

## Done
- State, weights (run 5291): under `/data/smarton/fasth3/t1451` on exabox (26G): `v1/v1t.safetensors` (ErosMax v1.0
  low-step, link to the existing copy, sha256 = blx04's), `upscaler/upscaler.safetensors` (sha256 = blx04's),
  HyperFlow Flash `fl2va_bf16` (8 files, sha256 = blx04's). Tree `trees/t1451` synced at ltx-rt 9ef37adb150f, not built.
- Toolkit changes (committed): fallback node may be the third (3d3a95dd50ec), `LINT_ROOT_MAX=97` for the login node
  (d549da5c31ef).
- Smoke job `exa-smoke1451.sh` with driver `drive_t1451.py` (t1422's driver + `T1451_CONVERT=1`: the node converts
  the leaves itself into `/data/smarton/fasth3/t1451/dit_cache`; blx04's leaves are not copied, fingerprints differ).
  Clips: `srv-ex4fl-10-f4-eu-s44` (4 Euler forwards) and `srv-ex4fl-10-f3r1-2e-s44` (fast recipe), start noise and
  load switches of blx04 job 454 (twins in `/home/smarton/fasth3/data/t1422/out/srv`). The twins were rendered at
  74d30a3909cd; the one later commit only drops a low-res default that both requests set themselves.

## Why it is blocked
The charter adds a node beyond bh-glx-120-a07u02 and a07u08 "only after a seconds-long CPU-only pre-check batch showed
free hugepages on it and a staging batch of ours ended clean there". `tt-project/exabox/jobs/node-check.sh` enforces it
(at least 1024 MiB of 2 MB hugepages free, else exit 33 and a line in `nodes/<node>.bad`). Every node read has the
cluster's standard set-up: HugePages_Total 1412, Free 0 (only root changes it). The one node that ever passed,
bh-glx-120-a06u08 (4236 pages, 2824 free on 11-27), is drained; a07u02 is down and drained, a07u08 is keep-off.

Nodes read in run 5371 (17:10-17:30; reads in `tmp/readT.txt` ... `readY.txt`):
- bh-glx-110-a09u20 (bh_110a_sc16): pre-check run `stage-check-a09u20-1207T224555`, Slurm job 262870, queued 15:02,
  ran 17:12:08 for 1 s, CPU only, exit 33: 0 MiB of hugepages free, 33 chips, clocks 32x800 (chips fine). Busy with
  another user's job 263023 until 18:42 at the latest; four jobs of others pend on the partition.
- bh-glx-120-b04u08 (bh_wan_machines, idle): pre-check run `stage-check-b04u08-1208T012111`, Slurm job 263087,
  17:21:27-17:21:38, CPU only, exit 30: 8 of 33 chips read 0xffffffff (24x800, 8 unreadable); also 0 of 1412 hugepages
  free. Needs a reset by the cluster's admins. `.bad` renewed. Run cancelled (it would have tried other nodes).
- bh-glx-120-b05u08 (bh_wan_machines, idle): run `stage-check-b05u08-1208T005027`, job 263043, 16:50:41-16:50:42,
  CPU only: the same chip fault.
- bh-glx-110-a10u02/08/14/20 (bh_110a_quad9, fallbacks): held by another user's 6 h job 262771 until 22:56 at the
  latest; three jobs of others pend there. No job of ours ever ran there (the charter's pre-check applies to them too).
- Smoke run `stage-a09u20-1207T225943`: cancelled through `submit.sh cancel` at 17:22 (RUN_RC=143); no Slurm job of it
  was ever queued, no build, no converted leaves.
- Quad (exabox's recovery owner) told with two notes: b05u08 (fp 135e1a693e59f887) and b04u08 (fp 3bdf4a8d5691948c).
  The first says "the other 24 chips read their clocks normally"; the exact count is in the second (33 entries: 24 at
  800 MHz, 8 unreadable).
- Nothing of this task is queued or running on exabox at 17:26 (`tmp/readY.txt`). Ledger entries 7997, 8006 and 8066
  closed; 7943 (tree and weights folder), 7950 and 7984 (toolkit changes) stay open.

What is known about a device job without free hugepages: the weights' 1024 MiB pin-staging ring is not available and
the upload takes the slow path. 11-27, bh-glx-120-a09u02 (cold node, 0 free): stage job 240694 read the transformer's
weights in 262 s and ended exit 124 in the weight load; job 240759 (rc 0, 210 s) was a cold-start step without device
use. No device job of ours has run to its end without free hugepages.

## Next (after a yes to "nodes without free hugepages may take picture jobs")
1. Give `tt-project/exabox/jobs/node-check.sh` a switch for it (e.g. `FH_HUGEPAGES_OPTIONAL=1`: fit when memory and
   chips pass, the hugepage line stays in the log), commit with tp-commit, ledger entry.
2. Pre-check bh-glx-110-a09u20 again (`tmp/callV.sh` shows the call), then the staging batch and smoke in one run:
   `submit.sh <worktree> tt-project/t1451/exa-smoke1451.sh --node bh-glx-110-a09u20 --time 30 --repeat 4 --share-build
   --wait-node <min> --name stage-a09u20 ...` (`tmp/callK.sh` is the pattern). Run `jobs/warm-node.sh` first (no
   device use: reads the weights into the page cache), as `tt-project/t800/stage.sh` does.
3. Smoke run rc 0: check `exa-smoke1451.log` and the node's health, then write `nodes/bh-glx-110-a09u20.ok`
   (t849's pattern: `.ok`, a line in `alloc.log`, ledger entry, note).
4. `ttp detach fetch1451 --idle-ok "waits on the exabox tunnel" -- tt-project/exabox/submit.sh fetch <run>`
   (about 752 MB at 2 MB/s); join `parts/*.part*`, check `clips.sha256`.
5. Compare with the twins through `fasth3-cpu`: crc32, latent_sha256, noise sha256 from the json records, then PSNR,
   largest difference, fur-window and sign-text rows (t1422's measure script), one 3x crop pair looked at.
6. Notes `ROWS lane exabox smoke` and `ROWS lane exabox ready` (submit line, where clips land, how they come back,
   limits); `ttp obligation receipt o569`.
- `probe1451.sh` is the probe of the old wait (it reads `tmp/stage.run` and `tmp/chk.run` and exits 0 now): write a
  new one for a new wait.

## For the hand-off
- The 333M on the login node's root: 304 MB pip cache, 22 MB `~/.local`, 7 MB `~/.tt-project`, small files of other
  projects; none written by FastH3 jobs. Nothing new is written there.
- Slurm jobs of this task (cluster exabox, all CPU only, no device use): 262870 (pre-check, bh-glx-110-a09u20, queued
  15:02, ran 17:12:08 for 1 s, exit 33); 263043 (pre-check, bh-glx-120-b05u08, 16:50:41-16:50:42, failed on the chip
  read); 263087 (pre-check, bh-glx-120-b04u08, 17:21:27-17:21:38, exit 30).
- du -sh at 17:26: 26G `/data/smarton/fasth3/t1451`; `/data` 80T, 69T used, 12T free.
- No speed number from exabox is a result.
