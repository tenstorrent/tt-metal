# t924 notes (run 6551, 2026-12-10)

## Done
- Rebased on origin/ltx-rt d9649bb06011; head 606bbb2b9876 (3 commits, 744 added lines); build key a29b7b89691c
  (`/home/smarton/fasth3/data/builds/a29b7b89691c`); 15 CPU tests of test_vae_sol_h3.py pass.
- Rule file `tt-project/t924/RULE-924.md` committed in the root as aad24fb1d070 before any device job.
- 0 of 6 device jobs used.

## Design of the device stage (files in /home/smarton/fasth3/tt-metal/tt-project/t924/)
- `stage924.sh` (project host): tree-606bbb2b9876 onto both lanes (git archive + rsync, --copy-dest tree-a29b7b89691c),
  Sol weights fetched on the box from public HF with no token (sha256 8658f1e8...e77a1, 6471256328 bytes),
  reduced CPU reference (float16, fixed seeded eighth of the tokens a layer) + c14_s0.pt, drivers, `bin/job924.sh`.
- `job924.sh` (lane, from t1675/job1675.sh): arms `v:<stages>` (drive924.py) and `l` (drive_ours1675.py unchanged:
  Flash 10 s text seeds 44, 42 from the stock path, dumps rows.npy + served yuv frames).
- `drive924.py` (from drive_t924.py): stages pcc | sol | time; latents from the Flash rows; today's VAE built as
  the pipeline serves it (float32, device_stitch, waves 2, HIFI4 attention, tile overlap of the clip's json).
- `chain924b.sh` (project host, detached): J1 c21u08 (pcc + Flash rows; falls to d30u08 after a 15 min lock wait),
  J2 Sol whole-clip decodes of both seeds (frames saved), J3 d30u08 seconds (alternating blocks), copy back, END file.
- Lanes: yyz2-c21u08 `/mnt/raid/smarton/fasth3-c21u08`, yyz2-d30u08 `/mnt/raid/smarton/fasth3-d30u08`; both have
  build-a29b7b89691c, venv, models/minimax-h3, models/flash.
- Today's decode as served (task 1675, d30u08): total 1.366 s = chips 0.67-0.68 + readback_join 0.56-0.58 + rest.

## Next step
See the bottom section "State" (kept current).

## State
- (26% of run, 6 compactions) In `tt-project/t924/`: `drive924.py` (stages pcc,sol,time; test `test_t924`; skips a
  stage whose `done.<stage>` exists), `drive_flash924.py` (= t1675's Flash driver, test `test_t1205`; writes
  `<clip>.rows.npy`, `<clip>.json`, `frames/<clip>.yuv`), `reduce924.py` (run: `/home/smarton/fasth3/data/t924/ref-small`,
  363 MB, 2688 of 21504 tokens a layer, float16), `job924.sh` REWRITTEN (arms `l?c?s?t?`: l = Flash arm, c/s/t =
  one drive924 process; `bash -n` ok; killscan not yet run).
- Plan of the chain (changed: no rows copy between boxes): flow A on yyz2-c21u08 = job arms `lcs` (rows + served yuv
  frames + PCC + Sol frames from one box; `ttp lock --timeout 900`, then it moves to yyz2-d30u08); flow B on
  yyz2-d30u08 = job arms `lt`; each flow at most 2 jobs (a second only after rc 7), 6 in all; END file
  `/home/smarton/fasth3/data/t924/chain/END`.
- Both lanes: venv has `hf`; no `t924` folder yet; occupancy `free - may run`; c21u08 load 26, d30u08 load 4.
- Still to do: `stage924.sh` + `box924.sh` (weights fetch on the box, no token), `chain924b.sh` (still t1675's copy),
  killscan, tp-commit, ledger entries (both lanes, 7 days), `ttp detach chain924b ...`, obligations o172/o167/o93,
  hand off waiting on the END file. Next wake: read pcc.json / results.jsonl, `ttp note FIRST:` and `ROWS`, look
  folder `/home/smarton/fasth3/private/sol-vae-1210` (pairs, difference videos, rows), result.json.
- (06:05 EST 12-10, 7 compactions) LAUNCHED: `ttp detach chain924b` (pid 2957488; log and rc in
  `tt-project/state/runs/6551/chain924b.{log,rc}`; chain state in `/home/smarton/fasth3/data/t924/chain/`: `stage-<lane>.log`,
  `staged-<lane>`, `job-<tag>.<lane>.try<n>.log`, `results.txt`, `started` (device opens, max 6), `A.end`, `B.end`, `END`).
  Scripts committed in the root: 126ec4f38b0a (`stage924.sh`, `box924.sh`, `job924.sh`, `chain924b.sh`, drivers). Ledger entries
  8987 (yyz2-c21u08) and 8988 (yyz2-d30u08); a ledger undo with `rm -rf` inside the lane folder is refused by the guard
  (it reads as the undo of the lane folder's own entries 8470 and 8450), so they say `none: ... change <id> covers`.
  job924.sh: the pcc stage runs even when the Flash arm stops on time (then rc 7 and the same arms go again).
  Weights fetch on both boxes: the file arrived (6.1G) although `hf download` exited 1 with `click.exceptions.Exit: 0`;
  box924.sh judges by sha256 only.
- Results land (copied back by the chain) in `/home/smarton/fasth3/data/t924/lane-yyz2-<lane>/out/t924v/{pcc.json,results.jsonl}`,
  `.../jobs/t924-<a|b><n>/{arms.txt,result,arm-*.log}`; frames for the look in `lane-yyz2-<A's lane>/look/` (yuv of
  today's decoder from the Flash arm, `s44.npy`/`s42.npy` of Sol).
- Next wake (END exists): read END, pcc.json (worst_x, worst_g, pixels), results.jsonl (`fasth3_ab.py table` does not know
  this format: medians of `wall_s` and of the profile parts over `timed` rows per arm); `ttp note "FIRST: ..."`, `ttp note
  "ROWS ..."`; look folder `/home/smarton/fasth3/private/sol-vae-1210` (ffmpeg pairs + difference videos through
  `fasth3-cpu`, rows: luma PSNR, frame PCC, still-pixel flicker, background-kept share by the tool's TOOL file) with its
  ledger entry; `fasth3-reconcile bucket` lines against task 894 / 915 / 1675; ponytail lane (opus) on
  `git diff d9649bb06011..606bbb2b9876`; `ttp checks --target origin/ltx-rt`; result.json with `message`, `no_push`.
  A job that failed (rc 6) is read from its arm log (last 20 lines + first error line) before any cause is named; the
  one fix try may use the spare jobs (6 minus the lines of `started`) with new tags through `run` of the chain.
- (06:28 EST 12-10, run 6557) CHAIN ENDED, both jobs rc 0, 2 of 6 device jobs used (`chain/started` has 2 lines; B try 1 was
  rc 75 with no device open). RESULTS:
  - PCC (job t924-a1, yyz2-c21u08, `lane-yyz2-c21u08/out/t924v/pcc.json`): all 24 layers pass 0.99: worst x 0.998554
    (layer 9), worst g 0.999609 (layer 20), pixels 0.99999 / 53.91 dB. Whole 243-frame clips fit the chips' memory.
  - Seconds (job t924-b1, yyz2-d30u08, `lane-yyz2-d30u08/out/t924v/results.jsonl`, 12 timed decodes an arm, 4 alternating
    blocks, first decodes left out; host load1 29-53): today's decoder median 1.390 s (1.378-1.475); Sol-H3-VAE median
    2.249 s (2.149-2.765) = upload 0.020 + mesh pass 0.681 (synced) + read-back 0.994 + host assembly 0.461 (sum 2.156,
    residue 0.09). SAVING = -0.86 s a clip (Sol is slower). RULE-924 stop line (saving under 0.5 s) is hit: stage ends
    with a report, no fix try, nothing lands.
  - `FIRST:` note sent. Still to do: look folder `/home/smarton/fasth3/private/sol-vae-1210` (driver `tt-project/t924/look924.py`:
    Sol RGB npy -> I420, arm folders, `t1667/measure1667.py` copy with labels, frame PCC, bgstab), `ROWS` note, served-requests
    answer from code, reconcile/gap lines, obligations o172/o167/o93, ponytail lane (opus), `ttp checks --target origin/ltx-rt`,
    `tp-commit --check`, result.json (`no_push`, `message`).
  - Frames: today's = `lane-yyz2-c21u08/look/t924l/frames/t924l-ex4s-n243-f6-t-s{44,42}.yuv` (I420 1344x768x243),
    Sol = `lane-yyz2-c21u08/look/t924v/sol/s{44,42}.npy` (uint8 (1,3,243,768,1344) RGB).
- (06:35 EST 12-10, run 6557, 2 compactions) Look job: first try `look924` failed in prep (Sol npy is (243,768,1344,3) uint8
  T,H,W,RGB, not (1,3,T,H,W) as written above); fixed in `tt-project/t924/look924.py` (root commit 0274cc4ed2e2) and
  relaunched as `ttp detach look924b` (log/rc `tt-project/state/runs/6557/look924b.{log,rc}`). Look folder
  `/home/smarton/fasth3/private/sol-vae-1210` (+ work folder `/home/smarton/fasth3/data/t924/look`), ledger #9007 on blx04.
  Seed 44 rows: luma PSNR mean 40.48 dB (min 37.28 at frame 242), frame PCC 0.99884 (min 0.99766), still-pixel flicker
  Sol/today 1.18. Left: seed 42 rows, README in the look folder, `ROWS` note, reconcile lines, obligations, ponytail (opus),
  `ttp checks --target origin/ltx-rt`, `tp-commit --check`, result.json.
- (06:45 EST 12-10, run 6557, 3 compactions) LOOK DONE for both seeds (`look924b.rc` = 0): `/home/smarton/fasth3/private/sol-vae-1210`
  has `s{44,42}-{pair.mp4,rows.json,measure.json,crops/}` and `README.txt` (rows table, seconds, reading).
  Rows s44 / s42: luma PSNR 40.48 / 40.40 dB (min 37.28 / 37.21 at frame 242); frame PCC 0.99884 / 0.99874; still-pixel flicker
  Sol/today 1.18 / 1.17; bgstab ratio_own 1.022 / 1.010 (pass, line 1.1); background kept equal (0.831 / 0.826 at the end);
  hair-scale detail Sol/today at frames 0/8/24: 0.85/0.87/0.90 and 0.83/0.85/0.89 (Sol is softer).
  `ttp checks --target origin/ltx-rt`: 4 checks passed on 606bbb2b9876 (`state/runs/6557/checks.log`).
  Ponytail lane (opus): verdict block, 1 finding (no repo test runs the ttnn decoder against the CPU reference; the check lives in
  `tt-project/t924/drive924.py` and ran in job t924-a1), 2 notes (device tables kept per clip shape, about 82 MB a chip; 41% of
  slots are padding on 4x8). Left open on purpose: the branch does not land (`no_push`, stop line hit), a device test would
  need a device job after the stop line. Reported in `self_check`.
  ab-check: `fasth3-reconcile bucket` passes for today's whole decode (1390 ms against task 1675's 1366 ms) and its chips part.
  LEFT: `ROWS` note, obligations o172/o167/o93, `tp-commit --check`, result.json (`done`, outcome shelved, `no_push`, `message`).
- (06:51 EST 12-10, run 6557, 4 compactions) result.json WRITTEN (done, shelved, no_push, message). Stop hook sent it back (1 of 2):
  (a) show the 5 new tests of `test_vae_sol_h3.py` failing on base d9649bb06011 (command + failing line into `self_check`);
  (b) answer the de-slop counts (models: magic +49, magic timing +1, longest function 3728 lines). Doing: a detached base
  worktree `/home/smarton/fasth3/data/t924/base-wt` with the test file copied in, same pytest command on base and head
  (logs `/home/smarton/fasth3/data/t924/{base,head}-test.log`); then patch `self_check` only and stop. No code change planned
  (checks and ponytail are recorded on 606bbb2b9876).
- (07:02 EST 12-10, run 6557) Send-back 1 answered, result.json written again (only `self_check`, `artifacts`, `machines` changed).
  New tests on base d9649bb06011 (`/home/smarton/fasth3/data/t924/newtests.sh <tree>`, the host checks' invocation; base export
  `/home/smarton/fasth3/data/t924/base-d9649bb06011`): rc 2, `ModuleNotFoundError: No module named 'models.tt_dit.models.vae.sol_h3'`,
  0 collected; on the head: `15 passed`. De-slop answer: 49 literals = 8 named already, 23 axis numbers, 7 "two grids / two blocks",
  6 maths constants, 5 to name if the port is taken up (tile 32 at layout line 55; 4 frames a latent frame at lines 149, 151);
  magic timing = false match (layout line 80); the 3728-line function is deepseek_v3_b1's, untouched. No code change: head stays
  606bbb2b9876. NEXT: nothing; if the hook sends back again, fix only what it names in result.json.
