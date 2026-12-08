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

## State at 18:00 PST 12-07 (run 5378): queued, waiting on bh-glx-110-a09u20
- The coordinator's decision of 17:40 PST (update of 17:45 PST): free hugepages are no condition for a new node. A node
  is added after a pre-check that read every chip and the host memory fine and a staging batch that ended clean with
  the node still healthy. Picture rows only; seconds from exabox are that node's, never set beside blx04 rows.
  One step per run, a note after each. bh-glx-120-b04u08 and b05u08 stay out (8 of 33 chips read 0xffffffff).
- `tt-project/exabox/jobs/node-check.sh` changed for it (commit 45ef0b177a68, ledger 8074): reaching the script in
  device mode is the pass (the wrapper reads chips and memory: exit 30, 32); it writes `nodes/<node>.fit`.
- Step 0 (17:52 PST, `tmp/nodesC.txt`): bh-glx-120-a07u02 DOWN+DRAIN, bh-glx-120-a07u08 on the keep-off list: not used.
- Step 1 (`tmp/callW.sh`, 17:55 PST): bh-glx-110-a09u20 ran other jobs since its 17:12 PST pre-check (263023, 263045,
  263061 of tcheda, running, limit ends 18:58 PST), so the pre-check is queued again: run
  `stage-check-a09u20-1208T015516`, Slurm job 263168 (2 min), name in `tmp/chk.run`. The staging batch with the smoke
  clips: run `stage-a09u20-1208T015537` (`tmp/stage.run`), `--time 30 --repeat 4 --share-build --wait-node 600`: its
  driver on the login node tries every 2 min and sbatches the build of tree t1451, then the device job, once
  `nodes/bh-glx-110-a09u20.fit` exists; it gives up at 03:55 PST 12-08 (then submit it again with `tmp/callW.sh`'s
  second half).
- `exa-smoke1451.sh` now ends with exit 77 (no repeat) when a job ran out of time having added no clip, forward,
  leaf or kernel: then post the load seconds by stage (`T1422 transformer weights` lines and the timestamps in
  `exa-smoke1451.log` / `run.log`) and hand back; no second node without the coordinator.
- Earlier, for the record: pre-checks 262870 (a09u20, failed on hugepages only, 17:12 PST), 263087 (b04u08) and 263043
  (b05u08) (chips unreadable; Quad told, fp 3bdf4a8d5691948c and 135e1a693e59f887); smoke run
  `stage-a09u20-1207T225943` cancelled at 17:22 PST with no Slurm job.

## Next
- Wait: `tt-project/t1451/probe1451.sh` (exit 0 once the staging run has ended, or the pre-check ended without a
  pass). The hand-off carries no on_pass_cmd (the daemon takes one only when it writes a done hand-off itself, and
  the next step, the match against blx04, needs a model run). The woken run starts the fetch of both run folders
  to `/home/smarton/fasth3/data/exabox/<run>` itself, detached:
  `ttp detach fetch1451 --idle-ok "waits on the exabox tunnel" -- tt-project/t1451/onpass1451.sh`
  (log: `/home/smarton/fasth3/data/t1451/probe/fetch.log`).
- Pre-check without a pass (exit 30 chips, 32 memory): stop, no reset, `ttp note --to Quad` for a chip that does not
  read, cancel the staging run (`submit.sh cancel`), hand back.
- Staging run rc 0: read `exa-smoke1451.log` (last lines: crc32, latent and noise sha256 of both clips), the wrapper's
  `aiclk now` line and `aiclk-<job>.txt` (chips after), `submit.sh nodes` for the node's state. Healthy: write
  `nodes/bh-glx-110-a09u20.ok` with a line in `alloc.log` (pattern: `tt-project/t800/stage.sh`), ledger entry, note.
  A chip that does not read after: stop, no reset, tell Quad.
- Compare with the blx04 twins (`/home/smarton/fasth3/data/t1422/out/srv`, blx04 job 454; clips
  `srv-ex4fl-10-f4-eu-s44` and `srv-ex4fl-10-f3r1-2e-s44`): join `parts/*.part*`, check `clips.sha256`, then through
  `fasth3-cpu`: crc32 and the noise and latent sha256 of the json records, PSNR and largest difference, the fur-window
  and sign-text rows with t1422's measure script, one 3x crop pair looked at. Notes `ROWS lane exabox smoke` and
  `ROWS lane exabox ready` (exact submit line, where clips land, how they come back, the limits);
  `ttp obligation receipt o569`.
- Staging run rc 75 after 4 jobs, 77, or another code: quote the last 20 log lines and the first error line; post the
  load seconds by stage; hand back.

## For the hand-off
- The 333M on the login node's root: 304 MB pip cache, 22 MB `~/.local`, 7 MB `~/.tt-project`, small files of other
  projects; none written by FastH3 jobs. Nothing new is written there.
- Slurm jobs of this task (cluster exabox, all CPU only, no device use): 262870 (pre-check, bh-glx-110-a09u20, queued
  15:02, ran 17:12:08 for 1 s, exit 33); 263043 (pre-check, bh-glx-120-b05u08, 16:50:41-16:50:42, failed on the chip
  read); 263087 (pre-check, bh-glx-120-b04u08, 17:21:27-17:21:38, exit 30); 263168 (pre-check again, bh-glx-110-a09u20, queued 17:55:29 PST, run stage-check-a09u20-1208T015516).
  The staging run stage-a09u20-1208T015537 has no Slurm job until the pre-check passes: read its job ids from
  `submit.sh status` and `tt-project/exabox/JOBS.md`.
- du -sh at 17:26: 26G `/data/smarton/fasth3/t1451`; `/data` 80T, 69T used, 12T free.
- No speed number from exabox is a result.
