# Task 1577: Flash seed 42, per-block read of forward 0, device against CPU

Order o569. Request: 4 s hedgehog ex4, 107 frames, 1344x768, seed 42, start noise of task 1445, 6 forwards.
Data folder: /home/smarton/fasth3/data/t1577 (blx04 change ledger entry 8428).

## Step 1 (done)
Task 1517 kept no per-block outputs (only whole-forward dumps), so both sides are new.

## Step 2, CPU (running since 23:02 EST 12-08)
- `ref1577.py` = `t1517/ref1517.py` + `--block-dump`: of forward 0 it keeps under `<out>/blocks/`
  `layout.pt` (the forward's index tensors, timesteps, text rows), `block-in.pt` (what enters the block list: hidden,
  temb, adaln_indices, rotary cos and sin), and per kept block NN (authors' numbering, 0-49, dropped ones skipped;
  `blocks.json` lists both): `blockNN.pt` (output), `blockNN-n1.pt` (norm1 with its AdaLN = attention input),
  `blockNN-attn.pt` (attention output before gate and residual), `blockNN-ares.pt` (residual + gate * attention =
  norm2 input), `blockNN-n2.pt` (norm2 with its AdaLN = feed-forward input), `blockNN-mod.pt` (the six AdaLN rows).
  All rows, float32.
- Launcher `cpu1577.sh`, started as
  `ttp detach cpu1577 --cores 8 -- env FASTH3_CPU_THREAD_CAP=8 OMP_NUM_THREADS=8 tt-project/harness/bin/fasth3-cpu bash tt-project/t1577/cpu1577.sh`
  (8 threads on CPUs 16-23 at nice 19, as task 1517 ran its forward for the same order).
- Output: /home/smarton/fasth3/data/t1577/f32-f0 (run.log, forward00.pt, blocks/). Done marker: the detach rc file
  `tt-project/state/runs/5976/cpu1577.rc` holds 0.

## Device side (run 5999, from 23:40 EST 12-08)
- Per-block device dump: `run1577.sh <commit> <label> <budget|check> <inside> [<force>]` (driver `drive_blocks1577.py`,
  pytest `test_t1577`), chain `chain1577.sh <name> <label> <inside> [<force>] [<max jobs>]`, submit `blx04-submit.sh`.
  Head 632e733c6260 on shared build /home/smarton/fasth3/data/builds/f1d42f712847, tree copy and kernel cache under
  /home/smarton/fasth3/data/t1577 (`tree-632e733c6260`, `jit`). Label `flashorefp` = arm O switches + the CPU run's
  prompt rows (t1517 `ref-prompt-s42.npz`), so the text encoder's own error is out.
- blx04 job 350 (queued 23:49 EST 12-08, preemptable, 600 s): chain `c1577a` detached as `chain1577`
  (`tt-project/state/runs/5999/chain1577.{log,rc}`; state `c1577a.state`; resubmits once on exit 7).
  Output: /home/smarton/fasth3/data/t1577/dev/flashorefp/blocks/ (`meta.json` complete = true when whole).
- CPU forward cpu1577 (run 5976's detach, pids 1012244/1012265): 23 block files at 23:53 EST, about 2 min a block;
  done marker `tt-project/state/runs/5976/cpu1577.rc`. It holds task 1577's fasth3-cpu lock: no other CPU batch of
  this task until it ends. Never start a second one.
- Sign-crop measure: `sway.py` here is a copy of /home/smarton/chat-run/flash1208/sway.py (that folder is another
  party's: read only). Not yet validated on the served clips (needs fasth3-cpu, so after cpu1577 ends):
  expect 0 px on `h3-hyperflow-i2v-s{44,42,43}.mp4`, Flash i2v seed 43 207 px (frames 131-133), seed 45 58 px.

## Check job (update of 20:13 PST 12-08): 10 s first-picture clips, seeds 42/43/45, as served against arm O
- Files: `drive_clips1577.py` (copy of `t1581/drive_flash1581.py`, seed 45 added to the plan token), `run1577c.sh`,
  `chain1577c.sh`; out /home/smarton/fasth3/data/t1577/clips/<label> (`flashs10` as served, `flasho10` arm O);
  plan `ex4s-n243-f6-a-s42,ex4s-n243-f6-a-s43,ex4s-n243-f6-a-s45`.
- Pass line: `PASSLINE.md` (written before any clip is opened; never rewritten).
- Pairs go under /home/smarton/fasth3/private/flash/camera-hold/ (record the folder with `ttp machines change add`).

## Next steps (in order)
1. When job 350 and cpu1577 are done: write `cmp1577.py` (per block rel L2 and PCC, video and audio rows apart;
   entry: hidden-in against `block-in.pt`, rope, `-mod` rows), table to `tt-project/t1577/blocks-table.md`,
   `ttp note "FIRST: ..."` naming the block or 'none jumps'. A jump: one inner dump job
   (`chain1577.sh c1577b flashorefp <block> - 1`). Even growth: report the curve and the fidelity lever, stop.
2. Check job clips: sway.py copy + difference video under each colour video; `FIRST:` line with the six shifts.
3. result.json with `message`, acceptance rows for the fix task, job ids, what was not checked.

## Check chain launched (run 5999, 23:58 EST 12-08)

- `ttp detach chain1577c` runs `chain1577c.sh c1577c ex4s-n243-f6-a-s42,ex4s-n243-f6-a-s43,ex4s-n243-f6-a-s45 2 <dump chain rc>`:
  it waits for `tt-project/state/runs/5999/chain1577.rc` (the dump chain), then submits one 600 s preemptable blx04 job
  (`run1577c.sh <head> 550 <plan>`: arm `flashs10` as served, then arm `flasho10` = arm O), a second one only on exit 7.
- rc file: `tt-project/state/runs/5999/chain1577c.rc`; logs `tt-project/state/runs/5999/chain1577c.log`, `tt-project/t1577/c1577c.log`;
  state `tt-project/t1577/c1577c.state`. Clips: `/home/smarton/fasth3/data/t1577/clips/{flashs10,flasho10}/<label>-ex4s-n243-f6-a-s<seed>.mp4`
  (+ `.json` with `noise_sha256`: must be equal per seed across the two arms).
- Pass line: `PASSLINE.md` (written before the submit; never rewrite).
- Wake check: `ttp detach --check tt-project/state/runs/5999/chain1577.rc` (dump), `... chain1577c.rc` (check),
  `test -e tt-project/state/runs/5976/cpu1577.rc` (CPU forward; 25 of 50 blocks at 23:59 EST).

## State at 00:20 EST 12-09 (run 5999) and the exact next step

- Device per-block dump: DONE. blx04 job 350 ended completed exit 0 at 00:03 EST; 193 files in
  `/home/smarton/fasth3/data/t1577/dev/flashorefp/blocks/` (label flashorefp = arm O + the CPU run's prompt rows). Job 1 of 4.
- Check job: blx04 job 357 (chain `c1577d`, detached as `chain1577d`, rc `tt-project/state/runs/5999/chain1577d.rc`), running since
  about 00:17 EST. The first chain (`c1577c`) was refused by the new last-resort guard (`bin/fasth3-blx04-last-resort`, needs
  `FASTH3_BLX04_REASON`); I stopped it (no job submitted) and relaunched with the reason from the coordinator's 00:13 EST update
  (exabox has no free node; this job stays on blx04). Job 2 of 4; a resume job on exit 7 would be job 3.
- Coordinator updates 00:03 / 00:13 EST: the move to exabox was ordered and then voided; nothing was taken out or staged.
  Rule from now: one FastH3 job in blx04's broker at a time; another owner's waiting job goes first.
- CPU forward cpu1577: 31 of 50 blocks at 00:15 EST; done marker `tt-project/state/runs/5976/cpu1577.rc`.
- Post reads: detached as `post1577` (`fasth3-cpu bash post1577.sh`; waits on the task's fasth3-cpu lock behind cpu1577), rc
  `tt-project/state/runs/5999/post1577.rc`. Writes `blocks-table.md`, `blocks-rows.json`, `cmp1577.log` (cmp1577.py: written by a
  subagent, self-test passes, NOT yet run on real data: check its mapping notes in the table header before trusting a row),
  `sway-served.txt` (the measure's check on the served clips), and, if the check clips exist by then, `sway-check.txt`,
  `noise-check.txt`, `pairs1577.log` and the pairs in `/home/smarton/fasth3/private/flash/camera-hold/` (ledger #8444).
  `pairs1577.sh` follows t1536/read1536.sh step 4: difference of each frame to the frame before it, x8, under the colour video.
- Next step at the wake: read `blocks-table.md` (verdict section), sanity-check the entry rows (hidden-in rel L2 must be small),
  write `FIRST: ...`; if a block jumps and a job is left, one inner dump (`chain1577.sh c1577b flashorefp <block> - 1`, with
  FASTH3_BLX04_REASON set); read `sway-served.txt` (0 px on HyperFlow 8-step seeds 44/42/43; Flash seed 43 207 px, seed 45 58 px),
  then `sway-check.txt` against PASSLINE.md; if the check clips came after post1577 ran: `fasth3-cpu bash post1577.sh check`.
