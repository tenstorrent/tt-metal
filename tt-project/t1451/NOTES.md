# Task 1451: exabox lane for picture jobs (order o569, message id 3833)

State at 16:55 PST 12-07 (run 5362). Times are PST.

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

## Running on exabox
- Pre-check run `stage-check-a09u20-1207T224555` (node-check.sh, 2 min): Slurm job 262870, queued 15:02 on
  bh-glx-110-a09u20, still PENDING (Priority) at 16:52. Another user's job 261815 holds the node (started 14:47, ends
  18:02 at the latest); one 5 min job of another user (262864) waits there ahead of ours. A pass writes
  `nodes/bh-glx-110-a09u20.fit`.
- Smoke run `stage-a09u20-1207T225943` (name in `tmp/stage.run`): `--time 30 --repeat 4 --share-build --wait-node 300`.
  Its driver retries every 2 min until the `.fit` file exists and our jobs hold under 4 nodes, then: build job,
  then the device job (exit 75 = clips left, repeats on the same node). Gives up at 20:00 if nothing could be queued.
  Not started at 16:52 (driver alive, no Slurm job yet).
- Probe: `tt-project/t1451/probe1451.sh` (exit 0 when the smoke run ended, or the pre-check ended without a pass).
- Estimate (16:55): first smoke clips about 19:00-19:45 (node free by 18:02, pre-check seconds, build up to 30 min,
  device job 30 min).

## Other nodes read at 16:45-16:55 (run 5362; reads in `tmp/readL.txt` ... `readS.txt`)
- bh-glx-120-b05u08 (user's partition bh_wan_machines, idle): pre-check run `stage-check-b05u08-1208T005027`, job 263043
  at 16:50, FAILED: 8 of 33 chips read 0xffffffff (clocks 24x800, 8 unreadable): the board needs a reset by the
  cluster's admins. `.bad` renewed; the run's driver cancelled (it would have tried other nodes); ledger 8049 closed.
- Fallbacks bh-glx-110-a10u02/08/14/20: all held by another user's job 262628 until 19:33 at the latest, a 6 h job
  pending behind it. bh-glx-120-a06u08: `.fit` and `.ok` but drained. a07u02 down, a07u08 keep-off.
- `exabox-automove` moves only jobs submitted for node "auto" to a cleared free node: ours are pinned, none is free.
- The account's jobs count 3 nodes: a08u14 (4 scoring jobs pending), a09u20, and job 263001 `t9145ref` running on
  bh-glx-120-c07u08 in bh_sc36_2 since 16:39 (4 h limit; not a FastH3 job, not touched).

## Next
1. Pre-check without a pass: `tt-project/exabox/submit.sh cancel stage-a09u20-1207T225943`, read
   `submit.sh nodes`, pick the next node (bh-glx-110-a10u02/08/14/20 are usable fallbacks) and submit again.
2. Smoke run rc 0: check `exa-smoke1451.log` and the node's health, then write `nodes/bh-glx-110-a09u20.ok`
   (t849's pattern: `.ok`, a line in `alloc.log`, ledger entry, note).
3. `ttp detach fetch1451 --idle-ok "waits on the exabox tunnel" -- tt-project/exabox/submit.sh fetch <run>`
   (about 752 MB at 2 MB/s); join `parts/*.part*`, check `clips.sha256`.
4. Compare with the twins through `fasth3-cpu`: crc32, latent_sha256, noise sha256 from the json records, then PSNR,
   largest difference, fur-window and sign-text rows (t1422's measure script), one 3x crop pair looked at.
5. Notes `ROWS lane exabox smoke` and `ROWS lane exabox ready` (submit line, where clips land, how they come back,
   limits); `ttp obligation receipt o569`.

## For the hand-off
- The 333M on the login node's root: 304 MB pip cache, 22 MB `~/.local`, 7 MB `~/.tt-project`, small files of other
  projects; none written by FastH3 jobs. Nothing new is written there.
- Slurm jobs of this task: 262870 (pre-check, bh-glx-110-a09u20, queued 15:02 12-07, pending); 263043 (pre-check,
  bh-glx-120-b05u08, 16:50:41-16:50:42 12-07, CPU only, failed on the chip read).
- No speed number from exabox is a result.
