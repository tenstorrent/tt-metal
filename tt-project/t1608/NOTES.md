# Task 1608 notes (fp32 accumulation in the ring SDPA against the per-block read of Flash)

## 02:18 EST 12-09: files written, job not yet submitted
- Pass line (from the spec, written before the read, never rewritten): forward-0 velocity error at or below 4.13 %
  (device today 9.60 %), and device blocks 20, 30, 38 below 3.1, 20.7, 39.2 %.
- Arm: label `flashofp32refp` = task 1577's arm O (job 350, label flashorefp) with MINIMAX_H3_SDPA_MM_FIDELITY unset
  and `fp32_dest_acc_en=True` set on every block's `attn.sdpa_compute_kernel_config` by the driver. No model code change.
- Files here: `drive_blocks1608.py` (copy of t1577's driver; search "1608" for the changes), `run1608.sh`, `chain1608.sh`,
  `blx04-submit.sh` (template copy). Tree, build, jit cache and inputs are task 1577's. Output:
  `/home/smarton/fasth3/data/t1608/dev/flashofp32refp/blocks` (T1577_INSIDE=none: block outputs and v.pt only).
- Code read of the op (build f1d42f712847, ring_joint_sdpa_program_factory.cpp): fp32 is the non-streaming path
  (`use_streaming_compute = !fp32_dest_acc_en`, :1904); no validation refuses it without a matmul fidelity. On it each
  chunk's QK^T and P@V sums and the softmax denominator are fp32; the running output over K chunks, the ring-step merge
  and the matmul inputs (HiFi2, not arm O's HiFi4) stay bf16. L1 has no check in the op: estimated CB total at the
  model's own pair (256, 512) about 1.56 MiB (streaming today about 1.30 MiB) against about 1.4 MiB usable, so it may
  not fit. The driver logs the first error line (`T1608 ... FIRST ERROR LINE`) and tries (128, 512), then (128, 256), in
  the same job; what ran is in meta.json under `t1608` and in the log lines `T1608 ...`.
- The sparse ring and the plain SDPA call sites of the attention file are not reached in this arm (H3_SOL_ATTN=0, SP=8).
- Check mode and the CPU-only collect of the driver pass.

## Next step
1. Launch (after FastH3's blx04 pause for users ends, 02:20 EST):
   `FASTH3_BLX04_REASON="..." ttp detach chain1608 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1608/chain1608.sh fp32a flashofp32refp none`
2. When the chain ends 0: compare with
   `FASTH3_CPU_THREAD_CAP=8 tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t1577/cmp1577.py --cpu /home/smarton/fasth3/data/t1577/f32-f0 --dev /home/smarton/fasth3/data/t1608/dev/flashofp32refp/blocks --out tt-project/t1608/blocks-table.md --json tt-project/t1608/blocks-rows.json`
   then the arm beside the base (`tt-project/t1577/blocks-rows.json`), the verdict against the pass line, `ttp note "FIRST: ..."`.
3. Pass: the three-seed camera job (t1577 PASSLINE.md). Fail: the read of the 1517 job's 'configs set' line only.

## 02:19 EST: state before the launch
- Done: job files committed (043c6b3b3a60); `table1608.py` written and tried on the base file against itself (prints the
  arm-beside-base table and the PASS LINE verdict).
- blx04 at 02:18 EST: device lock free, no live stream, host load 45.
- Next step (at or after 02:20 EST): launch from the project root
  `FASTH3_BLX04_REASON="the per-block dump driver, its tree and the base arm's dumps (about 100 GB) are staged only on blx04" ttp detach chain1608 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1608/chain1608.sh fp32a flashofp32refp none`
  then: read `T1608` lines in `/home/smarton/fasth3/data/t1608/dev/flashofp32refp/run.last.log`, run the compare (command
  above), `python3 tt-project/t1608/table1608.py tt-project/t1577/blocks-rows.json tt-project/t1608/blocks-rows.json <arm meta.json>`.

## 02:25 EST: chain launched, waiting on the blx04 broker
- `chain1608` (detached 02:20 EST, pid 1425201; rc `tt-project/state/runs/6072/chain1608.rc`, chain log
  `tt-project/t1608/fp32a.log`, state `fp32a.state`, spec `spec-fp32a.txt`). Its first submit at 02:21 EST was refused:
  another FastH3 job waits on blx04 (broker job 389 of task 1603, behind job 388); one FastH3 job at a time there. The
  chain tries again every 120 s, up to 40 times. No job id yet.
- `post1608` (detached 02:23 EST, pid 1643249; rc `tt-project/state/runs/6072/post1608.rc`): `post1608.sh` waits for the
  chain's rc, then writes `fp32a-lines.txt` (the job's T1608 lines: which chunk pair ran, refusals with their first error
  line), `same-input.txt` (noise, hidden-in, entry of the arm against the base arm's), `blocks-table.md`,
  `blocks-rows.json`, `cmp1608.log` (cmp1577.py against the CPU f32 dump) and `fp32-vs-base.md` (table1608.py: arm
  beside base, PASS LINE verdict). Its own log: `tt-project/t1608/post1608.log`.
- On wake: `cut -c1-400 tt-project/t1608/post1608.log`, `cat tt-project/t1608/fp32-vs-base.md`,
  `cut -c1-500 tt-project/t1608/fp32a-lines.txt`, `tail -3 tt-project/t1608/fp32a.log`, job id in `fp32a.state`
  (seconds and wait: `tt-device-mcp status -j <id>`; host load: post1608.log's first line).
  - chain rc 12 (every submit refused): launch the chain again (same command, section above) and post1608 again.
  - chain rc 6 (the job failed): quote the last 20 lines and the first error line of
    `/home/smarton/fasth3/data/t1608/dev/flashofp32refp/run.last.log`; if every chunk pair was refused, that is the stop
    case: report the op's first error line, cells fp32-camera-3seeds and fp32-seconds unrunnable.
  - dump complete: `ttp note "FIRST: ..."` with the velocity error and blocks 20, 30, 38 beside today's, tp-commit the
    tables, `ttp obligation progress o639`.
    - PASS: second job, the three-seed camera check of `tt-project/t1577/PASSLINE.md` (t1577's `chain1577c.sh`,
      `run1577c.sh`, `drive_clips1577.py`, `arm1577c.sh` as the pattern; fp32 arm against arm O, seeds 42, 43, 45, same
      noise), sway rows, seconds per clip with the stage split and host load.
    - FAIL: only the second-lever read (task 1517's job log, 'configs set' line: fused SwiGLU approx mode, and whether
      the kernel honours it); no job; cells fp32-camera-3seeds and fp32-seconds unrunnable.
- Said openly in the hand-off: the one job tries the model's own chunk pair (256, 512) first and, when the op throws at
  it, (128, 512) and (128, 256) in the same job (the spec's stop case names a non-fit; a smaller chunk pair is the same
  arm, not a further arm). On the op's fp32 path the running output across K chunks, the ring merge and the matmul
  inputs stay bf16 and the matmuls run HiFi2 (arm O: HiFi4): a fail does not rule out every precision lever there.

## 03:15 EST 12-09: result, PASS LINE: FAIL (run 6115). Nothing of this task runs or waits any more.

- One device job: blx04 broker job 397 (label flashofp32refp, tree 632e733c6260), 02:49-02:51 EST, 125.6 s, exit 0,
  host load 64.8 (1 min) at 02:52 EST. 13 submits before it were refused (another FastH3 job or another owner's job
  ahead). Dump complete: 47 of 47 blocks. Inputs bit-equal to the base arm's (`same-input.txt`).
- The op refused the model's own chunk pair (256, 512) with fp32 accumulation: `TT_THROW @ .../program.cpp:2716 ...
  Statically allocated circular buffers on core range [0-0 - 10-9] grow to 1712128 B which is beyond max L1 size of
  1572864 B`. The same job then ran (128, 512): 47 calls, all fp32, HiFi2, matmul fidelity None (`fp32a-lines.txt`).
- Table `fp32-vs-base.md` (arm beside arm O of task 1577, job 350): forward-0 video velocity 9.60 -> 6.25 % (line:
  4.13 %, NOT met); block 20: 3.14 -> 2.35 %, block 30: 20.74 -> 13.58 %, block 38: 39.24 -> 31.52 % (all three met);
  peak block 39: 39.62 -> 32.08 %; blocks 4-16 slightly worse (2.03 -> 2.12 % at block 4, 1.96 -> 2.18 % at block 7);
  audio velocity 6.13 -> 6.23 %. Mean growth x1.05 per block, no jump (`cmp1608.log`).
- Stop condition applied: no camera job, no seconds, no further arm. Cells fp32-camera-3seeds and fp32-seconds
  unrunnable (the spec runs them only after a pass).
- Second lever, read only (no job): task 1517's device job 2 (blx04 broker job 185, label flasho1517h4all, tree
  10155687b2b4), line `T1517 hifi4-all True: 600 configs set` in `/home/smarton/fasth3/data/t1517/rows/h4all-log.txt`:
  sites `transformer_block_minimax_h3.py:181` (ff2 config) and `:189` (ff1, the fused SwiGLU's config) were
  `approx True`, 47 each, and the wrapper (`tt-project/t1517/drive_dump1517.py:113-138`) set them to HiFi4 and
  approx False. The ff1 pin copies the flag (`agmm_config.py` `_with_fp32_dest_acc`) and the op passes it to the
  kernel (`all_gather_minimal_matmul_async` program factory, `ComputeConfigDescriptor.math_approx_mode`). So yes, the
  configs ran with approx mode off. But the Blackhole kernel does not read the switch: `silu_tile_init()` ->
  `silu_init<APPROX>()` always calls `sigmoid_init<false>()`, and `calculate_silu` takes only `is_fp32_dest_acc_en`
  (`tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h`, `compute_kernel_api.h`). The fused
  SwiGLU's activation is the non-approximate one with approx on or off: not a lever. Its one accuracy choice is the
  exp path, picked by fp32 accumulation (on by default in the Blackhole ACCURATE ff1 pin; read from code, not from a
  run log).
- Not known: whether 6.25 % still slides the camera (no clip rendered); the arm's seconds; what makes the rest of the
  growth from block 21 on. On the op's fp32 path the matmuls ran HiFi2 (arm O: HiFi4) and the running output, the ring
  merge and the matmul inputs stay bf16, so this fail does not rule out every precision lever in the attention op.
