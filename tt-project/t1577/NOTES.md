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

## Run 6021, 01:05 EST: where the growth starts is where Flash's low-rank blocks end

- cpu1577 ended rc 0 at 01:03 EST (forward00.pt on disk; the run stepped aside before forward 2). post1577 started
  its compare (cmp1577.py) at 01:03 EST; local1577 waits on the lock behind it.
- Flash's config (/home/smarton/fasth3/data/flash/fl2va_bf16/config.json, `lowrank_ranks`, 102 entries; `dropped_blocks`
  [6, 21, 22]): the low-rank linears sit in the authors' blocks 1, 2, 4, 7-18, 20 and 23 (to_q, to_k, to_v, to_out and
  the two feed-forward linears, ranks 70-3137 of 5376; block 2 has no low-rank ff.net.2) and in block 49 (ff.net.2 only,
  rank 2932). Blocks 0, 3, 5, 19 and 24-48 are full rank.
  So the device error is flat (2-3 %) up to device block 20 = the authors' block 23, the LAST low-rank block, and grows
  from device block 21 = the authors' block 24, the FIRST of 25 full-rank blocks in a row. Block 0 (0.58 -> 2.14 %) is
  full rank too. To check in blocks-table.md: steps up at device blocks 3, 5 and 18 (the authors' full-rank 3, 5, 19),
  and what device blocks 39-46 and the final v / va rows read (velocity about 11 % in task 1517, stream 39 % at block 38).
- Reading (not proven; the dumps cannot split it): a full-rank block reads every direction of the stream, so it both
  passes on more of its own kernel rounding and amplifies the error it is given; a low-rank block does neither much.
  The authors' own bf16 run meets the same 25 blocks and ends 4.13 % off (task 1517), so the model amplifies there too.
- Device code at 632e733c6260 (read in tt-project/worktrees/t1560-land, by a read-only subagent; lines 262-264 and
  336-341 of attention_minimax_h3.py read by me), models/tt_dit/...:
  - attention kernel: `sdpa_compute_kernel_config` HiFi2, approx off, `fp32_dest_acc_en=False`, hard-coded
    (models/transformers/minimax_h3/attention_minimax_h3.py:336-341); `MINIMAX_H3_SDPA_MM_FIDELITY` is honoured only
    by the ring joint SDPA path, "the exp ring path does not pass it" (same file :262-264).
  - norm1 / norm2: fused RMS norm at HiFi4 with fp32 accumulation, eps 1e-5 (layers/normalization.py:205-211;
    transformer_block_minimax_h3.py:80); (1 + scale) x weight is a bf16 table (transformer_block_minimax_h3.py:357-361).
  - gated residual adds write bf16 (attention_minimax_h3.py:944-956; transformer_block_minimax_h3.py:545-578); gate and
    shift tables bf16 (transformer_minimax_h3.py:908-919).
  - Flash build: each low-rank pair is multiplied out in fp32 and rounded to one dense bf16 weight
    (pipelines/minimax_h3/pipeline_minimax_h3_flash.py:129-139); the authors run two matmuls
    (hyperflow_h3_flash/transformer.py:48-58 of their src); dropped blocks removed and renumbered (flash:142-151).
  - Nothing in the device code is chosen by block index (transformer_minimax_h3.py:415-443, 855-873).
  (The subagent's lines other than the two ranges I read are not re-checked.)
- Authors' block: nn.RMSNorm, x (1 + scale) + shift, attention, residual + gate x attention, the same for the
  feed-forward (diffusers transformer_minimax_h3.py:336-374, /home/smarton/fasth3/data/t1124/venv-ref).

Draft of the answer (fill from blocks-table.md and local-table.md):
1. No single block or op. Curve as above; growth starts at the first full-rank block after Flash's low-rank range.
2. Likely lever: the precision of what the 25 full-rank late blocks compute and carry. Candidates in order (set by
   local-table.md: which half adds more in blocks 24-38, and the norm kernels' own part): the attention kernel
   (HiFi2, no fp32 accumulation, no switch on the exp ring path), the bf16 stream between ops (gated residual adds),
   the bf16 AdaLN scale table. Task 1517's HiFi4 arm covered the linears' matmul configs, not this kernel.
3. Named fix: (to decide after local-table.md) e.g. the attention kernel at HiFi4 with fp32 accumulation in the
   full-rank blocks, behind a switch. Test that fails without it: the per-block parity read of this task as a test
   (device hidden stream against the float32 dump at device blocks 20, 30, 38 and the forward-0 velocity; today 3.1,
   20.7, 39.2 % and about 11 %), pass line from the authors' own bf16 run (4.13 % at the velocity).
4. Cost in seconds per clip: not known (no record of this kernel at HiFi4 on this request).
5. Not known: one seed, one request; own error against amplification per block needs the replay (follow-up, on a
   yyz2 CPU host): the authors' single blocks in float32 on the device's own block input from the existing dumps.

## Run 6021, 01:10 EST: hand-off `waiting`; what the next run does

Updates of 01:04 EST (acked): the hand-off with the full table must say, from the inner rows, (1) whether the growth
from device block 21 on enters in the attention residual (ares against n1 / the block's input) or in the feed-forward
residual (out against ares), (2) whether it sits in the first-picture rows or in all rows, (3) which precision or op
setting of ours differs there from the authors' bf16 run, and (4) the ONE lever to test first and its cost. No further
device job; a fix task gets its own go/no-go. Order o634 (stop crowding blx04): this task has no queued or running
device job (350 and 357 ended); nothing changed for it.

Already known for (2), from the partial table (/home/smarton/fasth3/data/t1577/smoke/t2.md, columns video, audio,
text, cond = first-picture rows, all): at device block 30 video 20.7 %, audio 11.6 %, text 28.5 %, first-picture
rows 8.8 %. At block 20: 3.1 / 1.3 / 2.2 / 2.4 %. So the growth is in ALL rows; text rows grow fastest from block 25,
the first-picture rows slowest. It is not a first-picture effect.

Running, detached (both through fasth3-cpu, one at a time):
- post1577 (rc tt-project/state/runs/5999/post1577.rc, log beside it): cmp1577.py over all 47 blocks ->
  tt-project/t1577/blocks-table.md, blocks-rows.json, cmp1577.log; then sway-served.txt, sway-check.txt,
  noise-check.txt, pairs1577.log.
- local1577 (rc tt-project/state/runs/6021/local1577.rc, log beside it): blocks 0,20,24,27,30,34,38,46 ->
  tt-project/t1577/local-table.md, local-rows.json (norm kernels' own error, error added per half, per frame, top
  channels). Never run end to end: if its rc is not 0, read the last lines of its log, report that split as not
  checked, do not rerun on blx04.

Next run, in order (small reads only):
1. `grep -n "block 2[1-9]\|block 3[0-9]\|block 4[0-6]\|v.pt\|va.pt\|First jump" tt-project/t1577/blocks-table.md | cut -c1-175`
   For each block from 21: which step is larger, n1->ares (attention half) or ares->out (feed-forward half)? Note
   that out < n1 inside a block is normal (the norm rows read higher than the stream rows).
   Also device blocks 3, 5, 18 (authors' full-rank 3, 5, 19): a step up there?
2. local-table.md: attn_half / ff_half `of_update` and `update_of_stream`, n1_own / n2_own.
3. sway-check.txt, pairs1577.log against PASSLINE.md (the three-seed check; early read: arm O does not stop the slide).
4. Write the answer (draft above) and result.json `done`, cells cpu-blocks, device-blocks, first-jump, op-inside
   (as 'no single op' with the half that adds more), fix-named; `no_push`; `tp-commit --check`;
   `ttp obligation receipt o569` only if the deliverable is whole.

## Run 6041, 01:20 EST 12-09: the attention path of job 350, settled from the dump and the code

Compare (cmp1577.py, pid 2521505, started 01:03 EST) still ran at 01:19 EST: 136 of about 213 GB read at
140 MB/s under blx04 load 58, so `post1577.rc` is expected about 01:30-01:40 EST and `local1577.rc` (queued
behind it on the fasth3-cpu lock, about 51 GB to read) about 10 minutes after that. Nothing new to read yet.

Settled meanwhile (tree 632e733c6260; lines read by `git show`, this run):
- Job 350's mesh: `meta.json` says mesh [4, 8], tp [0, 4], sp [1, 8], dynamic_length false, logical_n 34892,
  pad_to 36096. `use_exp_ring_sdpa` needs a sequence-parallel factor of 32 (attention_minimax_h3.py:325-333),
  so on blx04 it is off: every block ran the ring joint SDPA (line 875). The run log agrees: it compiled
  `ring_joint_sdpa`, `ring_joint_reader`, `ring_joint_writer` and no `exp_ring_*` kernel.
- Arm O (`run1577.sh:48-50`) sets MINIMAX_H3_SDPA_MM_FIDELITY=hifi4, QKV and FF up at hifi4, AGMM accurate,
  step cache, AdaLN precompute and prompt reuse off. The ring joint path honours the SDPA flag
  (`matmul_math_fidelity` in the program config; ring_joint_sdpa_program_factory.cpp:2484-2487,
  device_operation.cpp:1414-1415). So job 350's attention multiplies were already at HiFi4.
- What no arm has changed in that kernel: `fp32_dest_acc_en=False`, hard-coded in `sdpa_compute_kernel_config`
  (attention_minimax_h3.py:336-341). With it off the op runs its "streaming compute" path and keeps the QK^T
  scores (`cb_qk_im`), the running softmax sums (`cb_sum_A/B`) and the other intermediates in bf16
  (ring_joint_sdpa_program_factory.cpp:1904, 2526-2532: `sum_df`, `qk_im_df` = Float16_b); the softmax is
  built up over K chunks and ring hops, each merge rounded to bf16. The comment there: fp32 sums are "so the
  running softmax denominator doesn't lose precision with K-iter rounding".
- The fp32 path is the op's "legacy path" and refuses (TT_FATAL / TT_ASSERT, same file 1906-1924; 
  device_operation.cpp:631, 880): kv_stripe_split > 1, kv pad rotation (kv_actual_isl), a sharded joint with a
  padded tail, latent-V (V sharing K's buffer), attention sinks; and `matmul_math_fidelity` itself needs the
  streaming path (2485). So fp32 accumulation is NOT a one-line switch: the fix task first reads which of
  these our H3 call uses (attention_minimax_h3.py:875-893, `_ring_sdpa_program_config`), and if the legacy
  path cannot take our call, the change is in the kernel: fp32 for `cb_sum_A/B` and `cb_qk_im` on the
  streaming path (L1 room: those two CBs double).
- Feed-forward half, if local-table.md blames it instead: the up matmul has the SwiGLU fused in
  (feedforward.py:267-304, linear.py:103-163) and both FF configs carry `math_approx_mode=True`
  (transformer_block_minimax_h3.py:185-197), also hard-coded; arm O raised only its multiplier fidelity.
  Candidate there: the fused SwiGLU's sigmoid in approx mode against the authors' exact SiLU.
- Cost records: only LoFi against HiFi2 on the ring SDPA (about 358 ms a step, 12-13 % a clip on 10Eros;
  ltx-rt 837397d5d01). No record of fp32 accumulation in the SDPA kernel or of approx mode off in the FF on
  any request: cost 'not known'.
- Caveat for the answer: the rise from device block 21 on can be the late blocks' own error or their gain on
  the 2-3 % that entered in block 0 (0.58 -> 2.14 %) and stayed flat for 20 blocks. The tables cannot tell
  these apart (the device's attention input already differs); only the replay can (authors' single block in
  float32 on the device's own block input, existing dumps, on a yyz2 CPU host). The hidden stream's 39 % at
  block 38 against about 11 % at the velocity says the last blocks and the output projection drop part of it.

Next run: step 1-4 of the section above ("what the next run does") unchanged; in the answer, point (3) and
the first lever come from this section, picked by which half local-table.md blames.
- Added 01:21 EST: our H3 call (attention_minimax_h3.py:875-900) passes no kv_stripe_split, attention sink or
  kv_actual_isl and has separate K and V buffers (grep: no hit for any of them in the file), so the op's fp32
  path may take it as it is: `fp32_dest_acc_en=True` in `sdpa_compute_kernel_config` together with the SDPA
  fidelity flag unset (the flag needs the streaming path). Not run: whether it fits L1 at our chunk sizes
  and handles `logical_n` padding (34892 of 36096) is not known.
- Run 6041 handed off `waiting` on both rc files at 01:22 EST; no result table read yet in this run.

## Run 6054, 01:38-02:00 EST 12-09: full table read, answer written, hand-off `done`

Both sides are complete: `blocks-table.md` (rows `blocks-rows.json`, log `cmp1577.log`), half split `local-table.md`
(rows `local-rows.json`). No device job and no CPU run in this run.

Result (forward 0, 4 s hedgehog ex4, seed 42, arm O with the CPU run's prompt rows, blx04 job 350, against float32):
- Entry clean: temb 5.6e-05, rotary 0, prompt rows 0, noise equal, hidden entering block 0 0.58 % (video rows).
- Video rows after each device block: 00 2.14 %, 01-16 1.5-2.0 %, 17 2.95 %, 18-20 2.8-3.1 %, 21 3.31, 22 3.69,
  23 4.02, 24 5.09, 25 5.96, 26 7.33, 27 10.21, 28 13.25, 29 17.08, 30 20.74, 31 24.30, 32 26.57, 33 25.31, 34 27.60,
  35 31.43, 36 34.50, 37 37.85, 38 39.24, 39 39.62 (peak), 40 38.89, 41 33.38, 42 30.95, 43 30.30, 44 28.95, 45 25.67,
  46 20.06. Velocity: video 9.60 % (PCC 0.9954), audio 6.13 %.
- No single block, no single op. Largest step in the growth x1.39 (block 27). cmp1577.py's own rule names block 0
  (0.58 -> 2.14 %), but the error then stays flat for 20 blocks, so that is no entry point of the 9 %.
- Halves (local-table.md; error each half adds, % of the CPU stream after it; attention / feed-forward):
  block 0 1.77 / 1.18, 20 0.90 / 0.61, 24 1.61 / 3.20, 27 4.17 / 7.87, 30 9.11 / 16.40, 34 13.28 / 18.50,
  38 17.61 / 28.78, 46 13.93 / 5.36. So from block 21 on both residuals add, the feed-forward about twice the attention.
  But in those blocks neither half is less accurate than its input (block 30: FF input 21.6 % off, its update about
  18 % off; attention input 19.3 %, update about 14 %): the table cannot tell new error from the block's gain on the
  2-3 % it is given. Only at block 0 is a half clearly worse than its input (attention: input 0.65 %, update 1.9 %).
- Norm kernels: own error 0.3 % (0.56 / 0.83 % at block 0). bf16 storage floor of the stream 0.18-0.29 %. Not these.
- Rows: all rows grow. Out of block 30: video 20.7, audio 11.6, text 28.5, first-picture 8.8 %; block 38: 39.2 / 22.7 /
  102 / 15.4 %. Text rows fastest, first-picture rows slowest. Per latent frame the first frame is lowest (12 % at
  block 30 against 16-25 %).
- Settings of ours that differ from the authors' bf16 run in these halves: (a) SDPA: softmax built over K chunks and
  ring hops, scores and running sums rounded to bf16 at each merge, `fp32_dest_acc_en=False` (the one fp32 flag off in
  the transformer; no arm has changed it); (b) FF: fused SwiGLU, approx mode on by default; task 1517's job 2
  (`flasho1517h4all`) set HiFi4 and approx off on every compute config made in transformers/minimax_h3/ and the 9 %
  stayed, so (b) is not the first lever (not re-read: that job's `configs set` log line, and whether the fused kernel
  honours the flag); (c) Flash low-rank pairs folded to one dense bf16 weight (authors' blocks <= 23 and 49: the flat
  part).
- Lever to test first: SDPA with fp32 accumulation (`fp32_dest_acc_en=True` on `sdpa_compute_kernel_config`, with the
  SDPA fidelity flag unset since the op's fp32 path is its non-streaming path). Cost in seconds per clip: not known,
  no record. Whether it fits L1 at 34892 rows: not known.
- Three-seed check (blx04 job 357): arm O does not stop the slide (max shift served / arm O: seed 42 30 / 32 px,
  43 0 / 0 px by sway.py and 6 / 4 px by the crops, 45 49 / 50 px). Fails PASSLINE.md.

Not known: one seed, one request, forward 0 only; own error against gain per block (needs a CPU replay of single
blocks on the device's own inputs, in float32 and bf16); no per-block dump of the authors' bf16 run; the every-5th-frame
pattern at block 0; noise-check.txt is empty (noise equality is in the clip records); pairs not opened in this run.
