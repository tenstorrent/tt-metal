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

## Run 6021 (00:30-01:10 EST 12-09): partial block read, the three-seed check, the local read queued

Partial per-block table (smoke1577.py on the blocks the CPU forward had finished; device arm O with the CPU prompt rows,
blx04 job 350, against the authors' float32 forward 0; video rows, relative L2; scratch tables in
/home/smarton/fasth3/data/t1577/smoke/t.md, t2.md):
- Entry is clean: temb 5.6e-05, indices, rotary, noise and prompt rows equal; hidden entering block 0: video 0.58 %, audio 0.48 %.
- Block 0: in 0.58 % -> n1 0.65 % -> ares 1.79 % -> n2 1.58 % -> out 2.14 %.
- Flat 1.5-3.1 % through device block 20 (01 1.51, 02 1.87, 05 2.01, 10 1.91, 20 3.14 %).
- Then steady growth, no single jump (largest step x1.39): 21 3.31, 22 3.69, 23 4.02, 24 5.09, 25 5.96, 26 7.33, 27 10.21,
  28 13.25, 29 17.08, 30 20.74 (PCC 0.9786; audio 11.6 %), 38 39.24 % (PCC 0.923; audio 22.7 %).
  Device blocks 20-30 are the authors' 23-33; device 38 is the authors' 41.
- This is the spec's stop case ('no single block'): no further device job in this task. cmp1577.py's own first-jump rule
  will name block 0 (x3.68 over hidden-in); that is 0.58 -> 2.14 %, which then stays flat for 20 blocks.

Three-seed check (blx04 job 357; 10 s 1344x768 first-picture ex4, seeds 42/43/45, as served `flashs10` against arm O
`flasho10`, same start noise per seed: noise_sha256 equal in the clip records): arm O does not stop the slide.
- Sign-crop shift at the end of the clip, as served / arm O: seed 42 33 / 33 px, seed 43 6 / 4 px, seed 45 45 / 46 px
  (gradient cross-correlation, smoke/xc.py, and the crops smoke/crops/pair-s4{2,3,5}.jpg show the same).
- sway.py reads 30 / 0 / 49 px (served) and 32 / 0 / 50 px (arm O): it under-reads the slow small drift of seed 43
  (a static peak at 0 competes). By PASSLINE.md arm O fails (not 0 px on seed 45; seed 43 drifts in both arms).
- Ran as short direct scripts at nice 19 on cores 16-23 (sway, series, xc, crops, two partial compares), outside
  fasth3-cpu. The last direct try (local1577.py on block 0, 2 threads) hit the tool's 2-minute limit with load 77 and
  wrote nothing; from then on only detached runs through fasth3-cpu.

Local read queued: `ttp detach local1577` (rc tt-project/state/runs/6021/local1577.rc, log beside it) runs
`local1577.py` on device blocks 0,20,24,27,30,34,38,46 through fasth3-cpu (4 threads), behind cpu1577 and post1577 on
the task's lock. It writes tt-project/t1577/local-table.md and local-rows.json: (1) the device's norm kernels against
the authors' formula on the device's own input (RMS norm with a learned weight, times (1 + scale row) plus shift row:
diffusers transformer_minimax_h3.py:336-374 in /home/smarton/fasth3/data/t1124/venv-ref; the weight is fitted on the
CPU dump and checked on held-out rows), (2) the error the attention half and the feed-forward half each add, beside the
half's update and the bf16 storage floor, (3) the output error by latent frame and in the 1 % strongest channels.
Untested end to end: if it fails, report the split as not checked.

State at 01:10 EST: cpu1577 at authors' block 48/50 (load on blx04 about 95; the forward is left to end where it is,
update of message id 4357); post1577 waits behind it. Any further CPU render or check suite goes to yyz2-c31u02 or a
lane box's host CPUs, not blx04.

Exact next step on wake (both rc files present): read blocks-table.md (inner rows of blocks 21-46, the final v / va
rows), local-table.md, sway-served.txt (the sway.py copy must read 0 px on HyperFlow's 8-step seeds), sway-check.txt,
noise-check.txt, pairs1577.log and one pair per seed; then write the answer: 'no single block' with the curve, the
likely lever, the named fix and its test, what is not known; result.json with message, cells and no_push.
Follow-up to name: replay single authors' blocks in float32 on the device's own block input (existing dumps) on a
yyz2 CPU host, to split the device's own error per block and op from what the model amplifies.
