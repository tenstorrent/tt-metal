# Task 1659: CPU reference of HyperFlow 8 steps on the references transformer (twin of device arm hfr-fl)

Continues task 1542 (the LightX2V twin, arm lxr-fl). Obligation o569, due 2026-12-10 15:00 EST.

## The rule, written before the clip is opened

The CPU clip of the authors' code passes as "the same as ours" when its brightness offset against the
start picture is within 2 levels of the device arm hfr-fl's at frames 0, 8 and 24 (measure: `read1659.py`,
mean of Y - (0.859 P + 16) less a 16 px border, over 0.859). The device arm (task 1524) reads -3.1, -4.3,
-5.0, -5.7 and stays flat at -5.8. Within 2 levels at all three frames: those 3 to 6 levels are the
authors' too. Outside at any of the three: ours differs from the authors' code, and `cmp1659.py` (latents
per forward) says from which forward on.

## Decisions (2026-12-09)

- The urgent block of the spec (leave yyz2-d26u02) was already carried out by task 1542 and task 1548:
  chain stopped 18:19 EST 12-08, folder removed, ledger entry 8278 closed. Nothing of ours runs there.
- "Only if the per-forward compare leaves it open": that device compare of arm lxr-fl was proposed by task
  1542 but never queued, so the question is open and this render starts now. It costs no model time while
  it runs (about 18 h: 8 forwards x 125 min plus load and decode).
- HyperFlow is loaded the authors' way, not as a plain adapter: their repo at commit 1dd2f342aba5
  (`/home/smarton/fasth3/data/t1124/src-gh-hyperflow/repo`, clean tree), `hyperflow_blocks("ref2va")` and
  `load_hyperflow_lora(pipe, weights)`: unmerged adapter on transformer_ref, two-time embedder with gate
  0.25, the file's 9-point grid shifted by the pipeline's schedulers (12 video, 3 sound), no
  `num_inference_steps`. Task 1420's records prove this path on fl2va and give the same sigma grids as
  `/home/smarton/fasth3/data/t1524/hfr-fl/arm.json`. The adapter file's header lists transformer_ref and
  ref2va as compatible. Adapter sha256 9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447.
- `ref1659.py` stops before forward 1 if the sigma grids differ from arm.json's by more than 2e-5, and
  saves each forward's endpoint timesteps in `forwardNN.pt`.

## Files

- `ref1659.py`, `anchor1659.py`: the render (from task 1542's, HyperFlow part as task 1420's).
- `bean/`: stage, job, chain, status, look, guard scripts for a Beanfield CPU host.
- `read1659.py`, `cmp1659.py`: the read against `/home/smarton/fasth3/data/t1524/hfr-fl/`.

## State

See the bottom section; it is rewritten at each step.

## Now

- Done (11:10 EST 12-09): `ref1659.py`, the six `bean/` scripts and `cmp1659.py` are adapted to HyperFlow
  (arm hfr-fl, 8 forwards, output `ref-hfr-fl-s44`, the authors' repo staged as `src-hyperflow/repo`, the
  adapter fetched from VideoRebirthAI/hyperflow when the lane has no copy). All pass `bash -n`,
  `ttp killscan` and `py_compile`. `hyperflow_blocks("ref2va")` builds in venv-ref on blx04 (no weights).
- Host: yyz2-c21u08 (a FastH3 lane; Quad's row free, look at about 11:05 EST: raid=1 mem=497 disk=320 otherref=0
  soak=0 chip=0 load=11; `ttp occupancy` free). Box folder `/mnt/raid/smarton/fasth3-c21u08/cpu1659`, CPUs
  40-63, 24 threads, nice 19. yyz2-c31u02 holds three other renders; yyz2-d26u08 holds one.
- Launched 11:12 EST 12-09: stage built (`/home/smarton/fasth3/data/t1659/stage/fasth3-t1659`, 41 files in
  the manifest), then `ttp detach bean1659 --resumable --idle-ok "waits on the CPU host and the render" --
  env LOOK_GAP_S=60 bash tt-project/t1659/bean/go1659.sh` from run 6325 (pid 2424067; rc file
  `tt-project/state/runs/6325/bean1659.rc`). Chain log `/home/smarton/fasth3/data/t1659/go1659.log`,
  markers `/home/smarton/fasth3/data/t1659/started/` (host, told, ledger, staged, launched, noted, fetched,
  FAILED, DEADLINE). The chain tells Quad, records the ledger entry (undo: remove the box folder), stages,
  launches, notes each forward and fetches to `/home/smarton/fasth3/data/t1659/ref-hfr-fl-s44`.
  Wake check: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/6325/bean1659.rc`.
  Expected end about 06:00-08:00 EST 12-10 (weights fetch about 140 G, 8 forwards x 125 min, decode 1 h).
- After the fetch: `read1659.py <clip> --out ...` for the offsets at frames 0, 8, 24 against the rule above,
  `cmp1659.py /home/smarton/fasth3/data/t1659/ref-hfr-fl-s44 /home/smarton/fasth3/data/t1524/hfr-fl
  /home/smarton/fasth3/data/t1542/layout/layout-tree-<N>.pt` (N = the text rows the box's layout.pt
  shows), then the ledger's undo on the box folder and its close, o569 progress, the hand-off.
- 11:14 EST 12-09: the chain took yyz2-c21u08 after two free looks, queued the note to Quad
  (52c4d963be21f8aa), recorded ledger entry 8728 (undo: remove `/mnt/raid/smarton/fasth3-c21u08/cpu1659`),
  staged and launched. 11:16 EST: the job on the box is fetching the 60 weight files (tokenless).
  Run 6325 handed off `waiting` on the chain's rc file, standard tier for the read.
- At the wake: if `started/fetched` exists, do the "After the fetch" step above; if `started/FAILED` or
  `DEADLINE` exists, read the last lines of `go1659.log` and of the job log in `go1659.status` first.

## The bf16 row of arm lxr-fl, forward 1 (coordinator update 14:10 EST 12-09; run 6368)

Rule, written first: `RULE-BF16.md` (commit a6e5f65dda83). Driver: `bf16/bf16ref1542.py` (task 1542's
`ref1542.py` plus `--bf16 1`; commit da7a3528bb6b).

- Size (done, `size_bf16.py` on blx04 through fasth3-cpu, 4 threads): torch bf16 ops on this CPU kind take 0.3 to
  1.0 times their fp32 time. The fp32 forward 1 took 125.44 min on 24 threads, so one bf16 forward is about
  2.1 h or less: under 8 hours, no `FIRST: over 8 hours` line.
- What `--bf16 1` loads: the authors' own mode for bf16 (`dtype={"transformer_ref": bfloat16, "default": float32}`):
  the block stack and the stream in bf16, their `_keep_in_fp32_modules` (in/out projections, time embedder, rope)
  in fp32, the loop's latents fp32. The LightX2V adapter stays an unmerged adapter, as in the fp32 reference.
  Not the device: the device folds the adapter into the weights before rounding, and its kernels differ.
- Host: yyz2-c31u02 is out (14:20 EST: two other FastH3 renders and a soak there), yyz2-d26u08 holds another
  FastH3 render. So the forward runs on yyz2-c21u08, in its own folder `/mnt/raid/smarton/fasth3-c21u08/cpubf16`,
  when Quad frees the host, BEFORE the HyperFlow render starts again (never both at once). That costs the
  HyperFlow twin about 2 h; the coordinator's "(A) First, and now" is read as the bf16 row first. If chain
  bean1659 starts HyperFlow first, the bf16 chain waits for that render to end.
- Trap: `look1659.sh` skips every process whose command line holds `cpu1659` or `fasth3-t1659`, and counts one
  whose command line matches `ref1[0-9]{3}\.py` as another render. So no command line of the bf16 job may hold
  `cpu1659` (`$T/venv` and `$T/model/*` are links into cpu1659), and its job script carries the tag
  `bf16ref1542.py`: then go1659 reads `otherref=1` and waits for the bf16 job by itself.
- The HyperFlow render and Quad's take of yyz2-c21u08 (from 13:00 EST 12-09): forward 1 of 8 is kept; the job left
  at forward 2 after a saved state at 13:55 EST (its guard saw Quad's chip holder). No kept forward is lost, at
  most 4 blocks (about 12 min) plus the wait. Chain bean1659 still looks every 100 s and starts it again by
  itself once the host reads free twice.
- Next step (if not done below): write `bf16/{jobbf16,guardbf16,lookbf16,statusbf16,stagebf16,gobf16}.sh`, stage,
  launch `ttp detach bf16-1659 --idle-ok "waits on the CPU host" -- bash tt-project/t1659/bf16/gobf16.sh`.
- After the fetch to `/home/smarton/fasth3/data/t1659/bf16-lxr-fl-s44/`: the row with `cmp1663.py`'s functions
  (bf16 against fp32 `/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44/forward00.pt`, frames 12-42, pools 0-11 and
  43-71; device `/home/smarton/fasth3/data/t1663/lxr-fl/v00` against bf16), judged by RULE-BF16.md, a `FIRST:` line,
  and one line on a visible defect of our device clip against the reference's frames.
- The per-block compare (folded from task 1663) does not start before the coordinator's written go.

## Run 6368, 14:50 EST 12-09: state saved before the launch

- Scripts of the bf16 forward (commit e84c6a1f9179 and the next one): `bf16/jobbf16.sh` (on the box), `statusbf16.sh`,
  `guardbf16.sh`, `lookbf16.sh`, `stagebf16.sh` (builds the local stage on blx04), `gobf16.sh` (the ONE chain on blx04),
  `gohf1659.sh` (waits for the bf16 chain's end, then runs `bean/go1659.sh` with `DISK_GB=20`). All pass `bash -n` and
  `ttp killscan`.
- Finding: the HyperFlow chain bean1659 of run 6325 is stuck. It was launched as `env LOOK_GAP_S=60 bash
  tt-project/t1659/bean/go1659.sh`, so its disk floor is the default 260 GB (meant for the first start, weights still to
  fetch). The box has 177 GB free since the weights are there, so `free()` fails silently at the disk check: the log reads
  `free looks 0` beside a fully free look (19:33:26Z `mem=499 disk=177 otherref=0 soak=0 chip=0 load=7 big=[]`). After its
  yield to Quad at 13:58 EST it can never start the render again. Kept: forward 1 of 8 (13:25 EST) and a block state of
  forward 2; lost: at most 4 blocks (about 12 min) and the wait since 13:58 EST.
- Plan (order taken: the bf16 forward first, then the HyperFlow render; never both at once on yyz2-c21u08):
  1. `tt-project/harness/bin/fasth3-cpu bash tt-project/t1659/bf16/stagebf16.sh` (stage in `/home/smarton/fasth3/data/t1659/stage/fasth3-bf16`).
  2. `ttp detach --stop` on chain bean1659 (rc file `tt-project/state/runs/6325/bean1659.rc`, pid in `bean1659.started`).
  3. From the project root: `ttp detach bf16-1659 --idle-ok "waits on the CPU host" -- bash tt-project/t1659/bf16/gobf16.sh`
     and `ttp detach hf1659 --idle-ok "waits on the CPU host" -- bash tt-project/t1659/bf16/gohf1659.sh <run dir>/bf16-1659.rc`.
  4. gobf16.sh starts nothing before 17:00 EST 12-09 (Quad's tray test window, its note 2acc6f239058ab01), then needs two
     free looks 3 min apart. Markers: `/home/smarton/fasth3/data/t1659/bf16-started/{told,ledger,staged,launched,fetched,FAILED,DEADLINE}`,
     log `/home/smarton/fasth3/data/t1659/gobf16.log`, fetched forward in `/home/smarton/fasth3/data/t1659/bf16-lxr-fl-s44/`.
  5. At the fetch (next wake): the row by RULE-BF16.md with the functions of `tt-project/t1663/cmp1663.py`, through `fasth3-cpu`.

## Run 6368, 14:48 EST 12-09: launched, hand-off `waiting`

- Stage built: `/home/smarton/fasth3/data/t1659/stage/fasth3-bf16` (13 files, adapter sha e470d304...).
- Chain bean1659 (run 6325) stopped with `ttp detach --stop` (rc 137). Nothing of ours runs on yyz2-c21u08.
- Two detached chains of run 6368 (commit 391863256f91):
  - `bf16-1659` = `bash tt-project/t1659/bf16/gobf16.sh`; rc file `tt-project/state/runs/6368/bf16-1659.rc`; log
    `/home/smarton/fasth3/data/t1659/gobf16.log`. Gate: the file `/home/smarton/fasth3/data/t1659/box-back-yyz2-c21u08`
    (the coordinator's word that the box is back; then two free looks 3 min apart), or 18:00 EST 12-09 and 30 minutes of
    unbroken free looks. Then: note to Quad, ledger entry, stage to the box folder `cpubf16` beside `cpu1659`, job, watch,
    fetch to `/home/smarton/fasth3/data/t1659/bf16-lxr-fl-s44/` (marker `bf16-started/fetched`).
  - `hf1659` = `bash tt-project/t1659/bf16/gohf1659.sh <bf16 rc file>`; rc file `tt-project/state/runs/6368/hf1659.rc`.
    Waits for the bf16 chain's end, then `env YIELD_TOLD=1 LOOK_GAP_S=600 DISK_GB=20 HOST_WAIT_S=172800 bash
    tt-project/t1659/bean/go1659.sh` (the HyperFlow render from its saved state: forward 1 of 8 kept; log go1659.log).
    Never stop `bf16-1659` with `ttp detach --stop` while `hf1659` waits: its rc file would start the HyperFlow chain.
- Order taken: bf16 first, then the HyperFlow render (the update's "First, and now"; its literal "after that render
  ends" would put the row about 15 h later). To reverse: stop `hf1659` first, then `bf16-1659`, start go1659.sh with
  `DISK_GB=20`.
- Next wake (bf16 chain ended):
  1. `ls /home/smarton/fasth3/data/t1659/bf16-started/`; on FAILED or DEADLINE read that file and `gobf16.status`.
  2. On `fetched`: the row through `tt-project/harness/bin/fasth3-cpu` with the functions of `tt-project/t1663/cmp1663.py`:
     bf16 `forward00.pt` v against fp32 `/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44/forward00.pt` v (latent frames
     12-42, and the 0-11 and 43-71 pools), and device `/home/smarton/fasth3/data/t1663/lxr-fl/v00*` against bf16; first
     check that the bf16 run's x equals the fp32 run's x (same start noise). Judge by RULE-BF16.md; write the `FIRST:` line.
  3. One line on our device clip `/home/smarton/fasth3/data/t1524/lxr-fl/` against the reference's frames
     `/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44/frames/`: a visible defect (frames, what, crops) or numbers only.
  4. Remove the box folder `cpubf16` and close its ledger entry (id in `bf16-started/ledger`). Run the removal as a `cd`
     into the lane folder followed by a removal of `cpubf16` by its bare name: the tool hook reads the entry's undo text
     as the undo of the lane folder's own entry 8470 (it matches by the start of the path) and refuses it. Only `cpubf16`
     goes: `cpu1659` stays until the HyperFlow fetch (ledger entry 8728), the lane folder stays (entry 8470).
  5. Hand off `waiting` on `hf1659.rc` for the HyperFlow read (rule and steps in the sections above).
- The per-block compare does not start here: it waits for the coordinator's written go (named as a follow-up).

## Run 6398, 16:50 EST 12-09: the bf16 forward moved to yyz2-c31u02

Order: the coordinator's correction of 16:34 EST 12-09 wins over its 16:28 EST word: start NO work on
yyz2-c21u08 (no CPU or file work, no ssh look) until the coordinator passes Quad's word that the box is
back at 32 chips; run the bf16 forward on yyz2-c31u02 if no other FastH3 render runs there.

Done (all EST 12-09):
- 16:35 both old chains stopped before anything started on yyz2-c21u08: `hf1659` (HyperFlow twin) and
  `bf16-1659` (the bf16 forward on that box). Quad told in reply note b636d0be7932346a.
  `/home/smarton/fasth3/data/t1659/gobf16.free` is stale: remove it before any relaunch of
  `bf16/gobf16.sh`.
- 16:41 look at yyz2-c31u02 (host bh-glx-803-c31u02): 64 CPUs, load 119 (Quad's check bursts at nice
  19), 496 GB memory free, 745 GB free on /mnt/raid, no other FastH3 render; occupancy free.
- 16:45 note to Quad 0f9206399e9e680c (what runs, CPUs 40-63 at nice 19, up to 200 GB, the pause file).
  Change ledger entry #8772 on yyz2-c31u02 (undo: `ssh yyz2-c31u02 rm -rf /mnt/raid/smarton/fasth3-t1659`).
- 16:47 chain `bf16c31-1659` launched (`ttp detach`, run 6398): `c31/gobf16c31.sh` on blx04 stages
  `/home/smarton/fasth3/data/t1659/stage/fasth3-bf16c31/` to
  `yyz2-c31u02:/mnt/raid/smarton/fasth3-t1659/cpubf16`, starts `bin/jobbf16c31.sh` there (venv by uv,
  tokenless fetch of the H3 parts and the LightX2V adapter with sha256 checks, a load gate of at most
  45 min, then the forward at nice 19 on CPUs 40-63, 24 threads, a saved state every 5 blocks), polls
  every 300 s and fetches `forward00.pt` + `DONE` into `/home/smarton/fasth3/data/t1659/bf16-lxr-fl-s44/`.
  16:49: staged, launch 1, venv built, 79 GB of about 140 GB fetched, job alive.
- Scripts: commit c539df7aaac5 (`c31/gobf16c31.sh`, `c31/jobbf16c31.sh`, `c31/statusbf16c31.sh`).
  If the job script changes, rebuild the stage copy and its `MANIFEST.sha256`.

Where to look:
- chain log `/home/smarton/fasth3/data/t1659/gobf16c31.log`, last status `.../gobf16c31.last`,
  markers `.../bf16c31-started/` (`told ledger staged launches launched`, at the end `fetched`, or
  `FAILED` / `DEADLINE`); detach rc `tt-project/state/runs/6398/bf16c31-1659.rc`.
- on the box: `$T/detach/bf16.log`, `$T/bf16-lxr-fl-s44/{run.log,progress.jsonl}`; an owner pauses the
  job with `touch $T/stop` (the job leaves with 75 after its next saved state; the chain waits while the
  file is there).
- one status read: `ttp lock --shared yyz2-c31u02 -- timeout 100 ssh yyz2-c31u02 bash
  /mnt/raid/smarton/fasth3-t1659/cpubf16/bin/statusbf16c31.sh`.

Next step at the wake (rc file exists):
1. rc 0 and marker `fetched`: `tt-project/harness/bin/fasth3-cpu
   /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t1659/bf16/rowbf16.py` (the row by
   RULE-BF16.md: bf16 against fp32 over latent frames 12-42 beside the device's 0.7363, device against
   bf16, the 0-11 and 43-71 pools). Write the `FIRST:` line and the one line on a visible defect of the
   device clip `/home/smarton/fasth3/data/t1524/lxr-fl/` against the reference's frames
   `/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44/frames/` (frames, what, crops).
2. Then remove the box folder (undo of ledger #8772, under `ttp lock --shared yyz2-c31u02 --`) and
   `ttp machines change close 8772`.
3. rc 3 (`DEADLINE`) or 4 (`FAILED`): read the chain log and the last status, quote the job log's last
   20 lines and its first error line, fix or move.
4. HyperFlow twin render: only on yyz2-c21u08, after the coordinator passes Quad's word that it is back
   at 32 chips: `env YIELD_TOLD=1 LOOK_GAP_S=600 DISK_GB=20 HOST_WAIT_S=172800 bash
   tt-project/t1659/bean/go1659.sh` under `ttp detach ... --idle-ok ...`; then the read (rule within 2
   levels at frames 0, 8, 24), undo ledger #8728.
5. The per-block compare of forward 1 does not start before the coordinator's written go.

Erratum found about 16:51 EST 12-09 (rule text untouched): RULE-BF16.md names its side pools "frames 0-11 and
43-71" with the device at 0.9873 and 0.9985. Those two numbers are CMP-1663b.txt's pools of frames 0-3 and
68-71. The device's true pools are 0.9042 (frames 0-11) and 0.9386 (43-71). The rule's own measure (frames
12-42, 0.7363) is not affected. `bf16/rowbf16.py` reports both sets; its `--self-check` reproduces 0.7363.

## Run 6398, 16:55 EST 12-09: the device clip beside the reference's frames (the "visible defect" line)

Done ahead of the bf16 row, it does not depend on it. Scripts `bf16/defect1659.py` and `bf16/flick1659.py`
(run through `fasth3-cpu`), results in `/home/smarton/fasth3/data/t1659/defect/` (`ROWS-defect.txt`,
`ROWS-flicker.txt`, `sheet-ref-ours-lxr-fl.png`: frames 8, 24, 47, 120, whole frame and a 1:1 centre crop,
reference | ours). Device clip `/home/smarton/fasth3/data/t1524/lxr-fl/frames.yuv`, reference frames
`/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44/frames/`.
- Sharpness: hair-scale detail of ours is 102-104% of the reference's at frames 0-24 and 200-242, 87-95% at
  frames 47-144 (64: 87%, 120: 92%); edge-scale 94-102% everywhere. No blur seen in the crops.
- Brightness: ours 2-4.5 levels darker at frames 4-24 (8: 112.4 against 115.7; 24: 87.0 against 90.9), 4.5-5.5
  levels brighter at frames 47-144 (120: 87.3 against 82.5). Both fall from 124 to the 80s: the recipe's own.
- Flicker: none by measure. Second difference of the frame's mean luma over frames 24-144: 0.118 ours against
  0.092 (largest 0.45 against 0.84). The pixel second difference is 3.48 against 1.38, but the frame
  difference is 5.41 against 1.71: ours moves 3.2 times as much, and its second difference is a smaller share
  of its motion (64% against 81%). No phase of frame number modulo 8 stands out (3.23 to 3.69).
- What is visible: content, not an artifact. Ours pushes in to a close two-shot (seen at frames 47 and 120,
  back to the wide framing by 200); the reference keeps the pictures' wide framing all through. Same finding
  as task #1542's sheet. No tearing, grid, colour error or smear seen in frames 8, 24, 47, 120.
Line for the hand-off: "our device clip shows no picture defect against the reference's frames (sharpness
87-104% of the reference's, no flicker, no artifact in frames 8, 24, 47, 120); the visible difference is the
motion: ours pushes in to a close two-shot in the middle of the clip (frames 47 and 120 on the sheet) and
moves 3.2 times as much, the reference stays wide; ours is 3-4 levels darker at frames 8-24 and 5 brighter
at 47-144".

## Run 6408, 17:07 EST 12-09: the chain relaunched after the project host's reboot

- The project host (blx04) rebooted at 17:02 EST 12-09 and killed the local chain driver `bf16c31-1659`
  of run 6398 (no rc file). The job on yyz2-c31u02 was not touched: it ran on through the reboot.
- 17:06 EST relaunched with the same command (`ttp detach bf16c31-1659 --idle-ok "waits on the CPU host
  yyz2-c31u02" -- bash tt-project/t1659/c31/gobf16c31.sh`, pid 94925). Its markers made it repeat nothing
  (no new stage, no new launch). rc: `tt-project/state/runs/6408/bf16c31-1659.rc`.
- Status at 17:06 EST (`/home/smarton/fasth3/data/t1659/gobf16c31.last`): weights fetched (135 GB), the
  forward started at 16:58 EST as bfloat16 (rows 1 x 77690 x 5376), block 3 of 50 done, about 116 s a block
  on 24 threads at host load 30. Forward 1 is expected about 18:35 EST, by 20:30 EST if the host is loaded.
- Nothing lost by the reboot. Next step at the wake: as in section 'Run 6398' (steps 1-5), with the rc of
  run 6408.

## Run 6417, 17:20 EST 12-09: the forward's expected end, and the guard for Quad's 19:25 EST window

Order: coordinator's update of 17:10 EST 12-09 with Quad's answer (its note 9a7802e0d17737fe, data): the forward on
yyz2-c31u02 is fine now; Quad's soak there ends about 19:25 EST, then its diagnose comparison runs until about
22:00 EST (device resets, maybe a power cycle); the forward is done or paused by 19:25 EST; no other CPU job of ours
on that host in that window; Quad never touches our stop file.

- Survived the reboot: checked at 17:12 EST. Chain `bf16c31-1659` (run 6408, pid 94925) alive; the job on the box
  alive (`alive: 1` at 17:11 EST), no stop file.
- Expected end of forward 1: block 5 of 50 done at 17:09:00 EST; 122 s a block over blocks 2-5, 142.5 s for block 5
  (host load 50-62). 45 more blocks: about 18:41 EST at 122 s, 18:56 EST at 142 s; then the chain's next look (every
  300 s) and the fetch: the rc file about 19:00 EST. Only at 180 s a block or more would it pass 19:25 EST.
  So it ends inside Quad's limit: it goes on.
- Guard, in case the soak slows it: `c31/guard1925.sh` (commit 0951410b5b53), detached as `guard1925-1659` in run
  6417 (pid 886548). One look at 19:08 EST: if forward 1 is not kept and the end worked out from the last two block
  lines is after 19:25 EST, it sets our empty stop file `$T/stop` on the box; the job leaves with 75 after its next
  saved state (every 5 blocks) and the chain waits while the file is there. From block 45 on no stop check is left, so
  it sets none then. Verdict in `/home/smarton/fasth3/data/t1659/guard1925.out` (`DONE`, `SKIP`, `RUNS-ON`,
  `STOPPED`, `STOP-FAILED`), log `guard1925.log` beside it. `touch /home/smarton/fasth3/data/t1659/guard1925.skip`
  before 19:08 EST turns it off (only if Quad answers that the extra minutes are fine).
- Quad told at 17:17 EST in reply note 2c5eff9ed9958859 (expected end, the guard, nothing else of ours in its window).

Next step at the wake:
1. `guard1925.out` starts with `STOPPED`: the forward is paused at a saved block state on the box's disk (it survives a
   power cycle). Do nothing on the box until the coordinator passes Quad's word that its comparison ended (about
   22:00 EST). Then, under `ttp lock --shared yyz2-c31u02 --`, `ssh yyz2-c31u02 rm -f
   /mnt/raid/smarton/fasth3-t1659/cpubf16/stop`; the chain (if alive: `ps -p 94925`; else relaunch it with the same
   `ttp detach bf16c31-1659 ...` command) starts the job again from the saved state. Say in the hand-off how many
   blocks were kept.
2. Marker `bf16c31-started/fetched` is there: the row and the `FIRST:` line as in section 'Run 6398', step 1.
3. Clean-up of the box folder (undo of ledger #8772) only outside Quad's window: before 19:25 EST, or after the
   coordinator passes Quad's word that the comparison ended. Not during it. If it has to wait, hand off `waiting` for
   that and keep ledger #8772 open.
4. Steps 4 and 5 of section 'Run 6398' unchanged (HyperFlow twin only on yyz2-c21u08 after Quad's word; no per-block
   compare before the coordinator's written go). Nothing on f201.

## Run 6420, 17:32 EST 12-09: yyz2-c21u08 read after Quad's word, HyperFlow twin chain started

Coordinator update of 17:25 EST: Quad's word on yyz2-c21u08 has come (32 of 32 chips, power cycle done 17:15 EST, Quad
off the box); the HyperFlow twin may start there now beside the wait on the bf16 forward; read the box first.

- 17:28 EST: ssh to yyz2-c21u08 and to yyz2-c31u02 failed with `connect to host 127.0.0.1 port 2244: Connection
  refused` (the loopback forwards on the project host, which rebooted at 17:02 EST, were not up yet: `ss -ltn` showed
  neither 2244 nor 2247). The bf16 chain's looks of 17:21 and 17:26 EST read `no status from yyz2-c31u02` for the same
  reason. By 17:29 EST both forwards listened again without a step of mine. Nothing was lost by it: the jobs on the
  boxes do not need the route.
- The read of yyz2-c21u08 at 17:29 EST: it answers (`bh-glx-803-c21u08`, up 15 min, load 4.3), `lspci -d 1e52: | wc -l`
  = 32, `/mnt/raid` mounted with 176 GB free, 509 GB memory free. Our folder
  `/mnt/raid/smarton/fasth3-c21u08/cpu1659` is whole: `model/`, `venv/`, `weights.safetensors`, and in
  `ref-hfr-fl-s44/`: `forward00.pt` (13:22 EST), `block-ckpt.pt` (13:55 EST; forward 2, block 15 of 50, 136 s a block,
  peak 167.4 GB), `layout.pt`, the noise files, `text-state.pt`. `detach/bean-ref.rc` = 75. The stop file is the
  guard's own (one line, `chip held by others: 1235263:... traytest ...`, written 13:50 EST); `job1659.sh` removes it
  at its start (an empty one, an owner's pause, it never removes). No process of task 1659 ran there. Processes under
  our user at that moment: Quad's CPU-only check shards (`/dev/shm/qp.*/.../reliability.sh`, nice 19), no chip holder
  outside FastH3's folders (`chip=0`), `soak=0`. Quad's row at 17:26 EST: `quad=free; what=no Quad run; free: FastH3
  device jobs`.
- Started at 17:30 EST: `ttp detach hf1659 --idle-ok "waits on the CPU host" -- env YIELD_TOLD=1 DISK_GB=20
  HOST_WAIT_S=172800 bash tt-project/t1659/bean/go1659.sh` (pid 2707707; rc file
  `tt-project/state/runs/6420/hf1659.rc`; log `/home/smarton/fasth3/data/t1659/go1659.log`). `LOOK_GAP_S` is left at
  the chain's 180 s (the 600 s of the earlier plan was for a start without Quad's word). Before it the stale
  `/home/smarton/fasth3/data/t1659/go1659.host-deadline` (written 11:12 EST with the 18 h default) was removed, so the
  48 h of this start count. First look 17:30:54 EST: `mem=509 disk=176 otherref=0 soak=0 chip=0 load=3 big=[]`, free
  look 1 of 2; the second needs a new write of Quad's row at least 3 minutes later, then the job starts from the saved
  state.
- Task 1668's picture-only device jobs share this box from now (coordinator). They run from the lane folder
  `/mnt/raid/smarton/fasth3-c21u08`, which the guard and the look count as FastH3's own (`mine()` in `guard1659.sh`,
  the `chip` and `big` tests in `look1659.sh`), so they neither stop the render nor hold the chain back.
- Left to render: 35 blocks of forward 2 and forwards 3-8 (335 blocks at about 135 s, about 12.6 h alone on the box,
  longer beside device jobs), then the decode: an end at about 06:30-08:00 EST 12-10 if nothing yields. Lost in all:
  no saved block (block 15 was the last saved one), and the wait from 13:58 to 17:30 EST.
- The bf16 forward on yyz2-c31u02: block 8 of 50 at 17:16 EST (132.7 s a block), expected end 18:41-18:56 EST; chain
  `bf16c31-1659` (pid 94925) and guard `guard1925-1659` (pid 886548, look at 19:08 EST) both run.

Next steps (a wake):
1. `ttp detach --check tt-project/state/runs/6408/bf16c31-1659.rc`: on 0 with
   `/home/smarton/fasth3/data/t1659/bf16c31-started/fetched`, steps 1-3 of section 'Run 6417' (the row with
   `rowbf16.py` through `fasth3-cpu`, the `FIRST:` line, the visible-defect line of section 'Run 6398, 16:55 EST').
2. `ttp detach --check tt-project/state/runs/6420/hf1659.rc`: on 0 with `started/fetched`, read with `read1659.py`
   and `cmp1659.py` against `/home/smarton/fasth3/data/t1524/hfr-fl/` by the rule at the top of this file; on 4 read
   `started/FAILED` or `started/DEADLINE` and the job log's last 20 lines and first error line.
3. Ledger #8772 (yyz2-c31u02) and #8728 (yyz2-c21u08) as before. No per-block compare before the coordinator's
   written go. Nothing on f201. Nothing on yyz2-c31u02 between 19:25 and about 22:00 EST.
- Wake check after this run: `bash tt-project/t1659/wake6420.sh` (exit 0 when chain bf16c31-1659 or chain hf1659 has
  ended, or the 19:25 EST guard set the stop file). Once a wake has read the bf16 result (row and `FIRST:` line
  written), it runs `touch /home/smarton/fasth3/data/t1659/wake6420.bf16-read`, and the check then waits on hf1659 only.

### Run 6420, after 17:34 EST 12-09: render restarted, route-down rule (update of 17:36 EST)

- HyperFlow twin render restarted on yyz2-c21u08 at 17:34:15 EST from its saved state: forward 1 of 8 kept, forward 2
  goes on from block 15 of 50. On the box: job shell 634438, render 634439 (nice 19), our folder's guard 634447.
  No saved block was lost; the time lost is the wait 13:58-17:30 EST. 335 blocks are left at about 135 s: end about
  06:30-08:00 EST 12-10.
- Chain `hf1659` died right after that launch (`go1659.sh: line 170: y: unbound variable`, started with
  `YIELD_TOLD=1`). Fixed (a default from the yields file); chain `hf1659b` replaces it and only watches and fetches:
  rc `tt-project/state/runs/6420/hf1659b.rc`.
- Coordinator's update of 17:36 EST (ssh to yyz2-* runs through tunnels on the user's Mac; an ssh failure is a route
  question first). Done for it:
  - `c31/guardhost1925.sh` runs on yyz2-c31u02 itself (pid 3887697, nice 19; copy in
    `/mnt/raid/smarton/fasth3-t1659/cpubf16/bin/`): one look at 19:08 EST, same rule as `guard1925.sh`, sets only our
    own empty stop file, kills nothing, ends after the look. Verdict on the box:
    `/mnt/raid/smarton/fasth3-t1659/cpubf16/guardhost1925.out`. Change ledger #8779 (ends by itself). Its dry run at
    17:40 EST: `RUNS-ON: block 15 of 50 at 17:30 EST, 136 s a block, end expected 18:50 EST`.
  - The blx04 guard `guard1925-1659` (run 6417) still runs; with the route down at 19:08 EST it ends `STOP-FAILED`.
    That verdict is then superseded by the host guard's: read it on the box once the route answers.
  - `bean/go1659.sh` and `c31/gobf16c31.sh`: a status or fetch that fails while a reach test
    (`ssh <host> true`) fails counts no try and no deadline, and writes no failed record. `gobf16c31.sh` also holds
    launches and fetches between 19:25 and 22:10 EST 12-09 (Quad's window on yyz2-c31u02).
  - bf16 chain restarted with the patched script as `bf16c31b-1659`: rc
    `tt-project/state/runs/6420/bf16c31b-1659.rc` (the job on the box was not touched: block 17 of 50 at 17:36 EST,
    127 s a block).
- Wake check: `bash tt-project/t1659/wake6420.sh` now reads `bf16c31b-1659.rc` and `hf1659b.rc` (the paths of the
  'Next steps' list above are replaced by these two); a `STOP-FAILED` of the blx04 guard wakes only once the box
  answers again.

Next steps (a wake), in this order:
1. bf16: `ls /home/smarton/fasth3/data/t1659/bf16c31-started/` for `fetched`, `FAILED`, `DEADLINE`. On `fetched`:
   `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t1659/bf16/rowbf16.py`,
   judge by `RULE-BF16.md`, write the one `FIRST:` line (with the side-pool erratum) and the visible-defect line of
   section 'Run 6398, 16:55 EST', `ttp note` it, `ttp obligation progress o569 ... --task 1659`, then
   `touch /home/smarton/fasth3/data/t1659/wake6420.bf16-read`. If the forward ended inside Quad's window, the chain
   fetches after 22:10 EST by itself.
2. If `/home/smarton/fasth3/data/t1659/guard1925.out` starts with STOPPED or STOP-FAILED: read
   `ssh yyz2-c31u02 cat /mnt/raid/smarton/fasth3-t1659/cpubf16/guardhost1925.out`; do nothing on yyz2-c31u02 until
   the coordinator passes Quad's word; then remove our stop file under `ttp lock --shared yyz2-c31u02 --` and the
   chain relaunches from the saved state.
3. HyperFlow twin: on `/home/smarton/fasth3/data/t1659/started/fetched` read with `read1659.py` and `cmp1659.py`
   against `/home/smarton/fasth3/data/t1524/hfr-fl/` by the rule at the top of this file. On rc 4 of `hf1659b.rc`
   read `started/FAILED` or `started/DEADLINE` and quote the job log's last 20 lines and first error line.
4. Ledger: #8772 (yyz2-c31u02 folder, only outside Quad's window, after the row), #8728 (yyz2-c21u08 folder, after
   the HyperFlow fetch and read). Held: per-block compare (coordinator's written go), nothing on f201.

### Run 6437, 18:50 EST 12-09: the bf16 row is read; the HyperFlow twin still renders

- bf16 forward 1 of arm lxr-fl ended on yyz2-c31u02 at 18:45 EST (107.4 min, 24 threads) and was fetched at 18:46 EST
  to `/home/smarton/fasth3/data/t1659/bf16-lxr-fl-s44/` (11 files; `forward00.pt`, `record.json`, `run.log`). It was a
  bf16 run by its own log: 626 transformer tensors in bf16 (blocks, token refiner, context embedder, norm_out), 12 in
  fp32 (the in/out projections and the time embedder), and the stream entering block 1 is bf16. Its x equals the fp32
  run's x (PCC 1.000000, largest difference 0).
- Row (`bf16/rowbf16.py` through `fasth3-cpu`; file `/home/smarton/fasth3/data/t1659/rowbf16.json`), velocity PCC of
  forward 1 over the 72576 target rows:

  | pool (latent frames) | device / fp32 | bf16 / fp32 | device / bf16 |
  |---|---|---|---|
  | 12-42 (the rule's)   | 0.7363 | 0.9605 | 0.7233 |
  | 0-11                 | 0.9042 | 0.9829 | 0.8926 |
  | 43-71                | 0.9386 | 0.9953 | 0.9347 |
  | 0-3                  | 0.9873 | 0.9993 | 0.9861 |
  | 68-71                | 0.9985 | 0.9997 | 0.9982 |
  | relative rms, 12-42  | 0.728  | 0.280  | 0.746  |

  Single frames, bf16 / fp32: 0: 1.0000, 4: 0.9946, 8: 0.9687, 12: 0.9526, 24: 0.9483, 36: 0.9851, 42: 0.9928,
  54: 0.9952, 71: 0.9999. The script reproduces the device's recorded 0.7363 first.
- Verdict by RULE-BF16.md (written before the run): 0.9605 is 0.95 or more, so bf16 arithmetic does not explain the
  device's gap. The margin over the line is 0.0105 and frame 24 alone reads 0.948; by the rule's share formula the
  bf16 run has 15% of the device's shortfall ((1 - 0.9605) / (1 - 0.7363)). The device is not nearer to the bf16 run
  than to the fp32 run (0.7233 against 0.7363).
- What it also shows: the middle of the clip is sensitive in forward 1. bf16 rounding alone moves v there by 28%
  relative rms (4% in PCC), against under 2% in frames 0-11 and under 0.5% in 43-71. The device's difference has the
  same shape over the frames and is 2.6 times as large. So a small numeric difference inside our forward can grow
  there; which one is not known (the per-block compare would say where it starts).
- FIRST: forward 1 of arm lxr-fl (seed 44), v over latent frames 12-42, PCC: device against fp32 0.7363, bf16 against
  fp32 0.9605, device against bf16 0.7233: by the rule written before the run, bf16 arithmetic does not explain the
  device's gap (0.95 or more; margin 0.0105, frame 24 alone 0.948). Side pools (device/fp32, bf16/fp32, device/bf16):
  frames 0-11 0.9042 / 0.9829 / 0.8926; frames 43-71 0.9386 / 0.9953 / 0.9347 (erratum: the rule file's 0.9873 and
  0.9985 are the device's pools of frames 0-3 and 68-71). Not known: one seed, one case, forward 1 only; the CPU's
  bf16 kernels are not the device's.
- Visible-defect line (from run 6398, unchanged): our device clip shows no picture defect against the reference's
  frames (sharpness 87-104% of the reference's, no flicker, no artifact in frames 8, 24, 47, 120); the visible
  difference is the motion: ours pushes in to a close two-shot in the middle of the clip and moves 3.2 times as much,
  the reference stays wide; ours is 3-4 levels darker at frames 8-24 and 5 brighter at 47-144. Sheet:
  `/home/smarton/fasth3/data/t1659/defect/sheet-ref-ours-lxr-fl.png`.
- Sent: `ttp note` with the row at 18:49 EST; `ttp obligation progress o569`; `wake6420.bf16-read` touched.
- yyz2-c31u02 at 18:50 EST: no process of ours (`pgrep` for our folder, guard and job names: none). The blx04 guard
  ended `DONE: forward 1 was fetched before the look`, the host guard `DONE: forward 1 was kept before the look`
  (18:46 EST; ledger #8779 ends by itself). No stop file. Nothing of ours runs there in Quad's 19:25-22:10 EST window.
- Folder `/mnt/raid/smarton/fasth3-t1659` on yyz2-c31u02 (139 GB, ledger #8772, ends 12-12 16:45 EST) is KEPT, a
  change of the plan above: the row says bf16 does not explain the gap, so the held per-block compare is the likely
  next check, and its CPU side (fp32 forward 1 of arm lxr-fl with block saves) needs exactly this set-up (the venv,
  the H3 parts, the LightX2V adapter; a restage is 13 min plus a 139 GB fetch). Remove it (undo of #8772, under
  `ttp lock --shared yyz2-c31u02 --`, outside Quad's window) at the HyperFlow wake if the coordinator has given no go
  for the per-block compare by then, or at the end of the task that uses it.
- HyperFlow twin on yyz2-c21u08: chain `hf1659b` runs; forward 2, block 42 of 50 at 18:47 EST, 127-167 s a block
  beside task 1668's device jobs (load 25-32), rss 139 GB. Left 308 blocks: about 11.5 h at 135 s, 13.7 h at 160 s,
  then the decode and the fetch: likely about 07:00 EST 12-10, conservative 09:30 EST.

Next steps (a wake), in this order:
1. Wake check `bash tt-project/t1659/wake6437.sh` (exit 0 once chain hf1659b has ended either way).
2. On `/home/smarton/fasth3/data/t1659/started/fetched`: read with `read1659.py` and `cmp1659.py` against
   `/home/smarton/fasth3/data/t1524/hfr-fl/` by the rule at the top of this file (within 2 levels at frames 0, 8, 24;
   written before the clip is opened), through `fasth3-cpu`. On rc 4 of `tt-project/state/runs/6420/hf1659b.rc` read
   `started/FAILED` or `started/DEADLINE`, quote the job log's last 20 lines and first error line; if the chain died
   with the project host (no FAILED, job alive on the box), relaunch the chain only (`go1659.sh` adopts the job).
3. Ledger: #8728 (yyz2-c21u08 folder) after the fetch and read; #8772 (yyz2-c31u02 folder) as said above.
4. Held: the per-block compare (coordinator's written go), nothing on f201.

## Run 6587, about 10:00 EST 12-10: the HyperFlow reference is read; the rule PASSES

- Chain `hf1659b` ended rc 0: the render on yyz2-c21u08 ended 08:40 EST 12-10, the fetch 09:44 EST (several rsync
  route breaks, retried by the route rule). Reference: `/home/smarton/fasth3/data/t1659/ref-hfr-fl-s44/` (8 forwards,
  final latent, 243 PNG frames, authors' export with sound, record.json: sigma grids equal to the device arm's,
  `our_noise.equals_device_arm: true`, peak 167.7 GB). No `cpu.mp4` (no ffmpeg on the box; the PNG frames are the record).
- RULE (written before the clip was opened: within 2 levels at frames 0, 8, 24): PASS. Brightness under the first
  picture, authors' code on CPU / our device arm hfr-fl: frame 0 -2.19 / -3.05 (0.86 apart), frame 8 -5.78 / -5.82
  (0.04), frame 24 -6.35 / -6.49 (0.14); frame 1 -3.82 / -4.27, 2 -4.87 / -5.02, 4 -5.66 / -5.75, 120 -7.68 / -8.00,
  242 -3.74 / -4.05 (under the last picture -2.64 / -2.94). So the 3 to 6 levels of HyperFlow 8 steps with references
  are the authors' recipe too, not a loss of our pipeline. File: `/home/smarton/fasth3/data/t1659/read/READ.txt`.
- Latents (`cmp1659.py`, file `/home/smarton/fasth3/data/t1659/CMP-ours-authors-hfr.txt`): position ids equal by
  tensor; pictures' clean rows PCC 0.99994 / 0.99995; final latent, all target rows, PCC 0.9939 (rms difference 0.1166
  at std 1.0547); per latent frame 0.9998 at 0, 0.9994 at 71, 0.993-0.998 through the middle, weakest 0.9748 at latent
  frame 36. The reference's forward-8 prediction against our final: 0.999 / 0.991 / 0.998 over latent frames 0-3 /
  12-42 / 68-71 (the LightX2V twin read about 0.5 in 12-42).
- Frames, ours against the reference's: RGB PSNR 42.8 dB at frame 0, 36-39 dB at 1-16, 34.7 at 24, 34.8 at 47, 29.4 at
  64, 33.8 at 96, 23.1 at 120 (weakest), 27.8 at 144, 26.5 at 200, 31.3 at 236, 42.5 at 242. PSNR against the pictures:
  frame 47 against the first picture 22.18 dB (authors') / 22.06 (ours); frame 120 against the last 18.00 / 17.84.
- Sharpness and flicker (`bf16/defect1659.py`, `bf16/flick1659.py`, now with `DEFECT_REF/OURS/OUT/TAG`; files in
  `/home/smarton/fasth3/data/t1659/defect-hfr/`): hair-scale detail of ours 103-107% of the reference's at all 13 frames
  read, edge-scale 100-101%. Temporal second difference by span equal (1.68 / 1.66, 0.93 / 0.91, 1.81 / 1.77,
  1.54 / 1.54, 2.16 / 2.12, ours / reference). Frames 24-144: mean-luma second difference 0.094 ours / 0.100 reference
  (largest 0.519 / 0.689), frame difference 2.12 / 2.10, pixel second difference 1.72 / 1.67; no phase of frame mod 8
  stands out in either.
- Look (sheets `defect-hfr/sheet-ref-ours-hfr-fl.png`, `read/sheet-authors-hfr-ours-hfr-fl.png`): same scene, framing
  and motion at frames 0, 8, 24, 47, 200, 242; no artifact, seam or blur in ours. At frame 120 the rabbit's paw is
  already on the hose reel in ours and not yet in the reference's (a timing difference of the motion, the weakest
  PSNR row); both stay wide.
- Reading: with HyperFlow 8 steps on the references transformer our device clip is the authors' clip. So the
  references-transformer forward, the anchored layout, the pictures' rows and the noise are right on the device; the
  different middle of the LightX2V arm (task 1542: PCC about 0.5 in latent frames 12-42, forward 1 v PCC 0.7363) is
  particular to LightX2V at 4 steps on this transformer, not a general fault of the references path.
- Limits: one seed (44), one scene (ex4), one case. PCC and PSNR are a first pass; no VBench row was made (not in this
  task's rule).
- Also seen: the weakest latent frame of the HyperFlow pair (36, PCC 0.9748) lies in the same middle span (12-42)
  where the LightX2V arm leaves the reference; with HyperFlow the difference stays small there.
- Ledger #8728 (yyz2-c21u08): the fetch was checked complete by an rsync dry run (no file differs), no process of
  ours in the folder, `/mnt/raid/smarton/fasth3-c21u08/cpu1659` (138 GB) removed at 09:55 EST 12-10 under the box's
  shared lock at idle io class; entry closed.
- Ledger #8772 (yyz2-c31u02, `/mnt/raid/smarton/fasth3-t1659`, 139 GB, ends 12-12 16:45 EST): KEPT, by the
  coordinator's update of 18:45 PST 12-09 ("your folder on yyz2-c31u02 stays as it is"). Tasks 1678 and 1691 (both
  done) run its venv, model parts, adapter and inputs through links in `/mnt/raid/smarton/fasth3-t1678/lnk`; the
  LightX2V line is still open (task 1691: 'partly'), so a next CPU run there would need it. Nothing of ours runs in
  it (process list at 09:52 EST). Removal is a follow-up of the hand-off: at the end of that line, or by the entry's end.
- Nothing of task 1659 runs anywhere: chains `hf1659b` and `bf16c31b-1659` ended, the guards ended.
- The task is finished. Held, not this task's: the cause of the LightX2V arm's gap (tasks 1678, 1691).
