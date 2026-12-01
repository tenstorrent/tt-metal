# Task #1071: prompt-encode reuse (MINIMAX_H3_PROMPT_REUSE)

State at 2026-11-30 19:54 PST (run 3882).

- Premise holds: sulphur's reference stream client sends the same prompt and first/last pictures for every clip of a
  stream (`/home/smarton/sulphur/ltx-server` at d181c3f42: `tools/stream_live_client.py:213` and `:232`,
  `tools/stream_rtf.py:555-559`, `tools/ltx_cases.py:205-219`, `ltx_server/h3.py:1269-1326`). What the streams on
  f302 send was asked of sulphur in note f058ed39a429a5c5 (delivered, no answer read yet).
- Built and CPU-tested here: a798f72908fa on branch `ttp/t1071-ltx-rt-reuse-the-prompt-encoding-when-an`
  (base 4366b7002057; 194 added lines). The 4 new tests in `test_policy_minimax_h3.py` pass on it and fail on the
  base; the six-file H3 host suite passes (294 passed, 1 skipped).
- Duplicate: the same follow-up of task #1067 is folded into task #1070's spec. Task #1070 built it first
  (9e567e88e474), and its blx04 job 793 covers this task's device cells (rule: `tt-project/t1070/RULE-reuse.txt`).
  This task therefore ran no device job and landed nothing. Coordinator told by a high notify at 19:51 PST;
  upstream note 83475961444890a1.
- Fact relayed for task #1070: on 9e567e88e474 the push-check suite fails 3 tests
  (`test_decode_order_minimax_h3.py::test_a_base_10_s_text_request_hands_its_step_cache_default_only_to_a_whole_schedule`,
  AttributeError `_prompt_reuse`; log `tt-project/state/runs/3882/out/clip-5.log`), and its new test file
  `test_prompt_reuse_minimax_h3.py` is not one of the six files `harness/checks/h3-host-tests.sh` runs.
  a798f72908fa has the fix for that test.

## Run 3888, state at 2026-11-30 20:30 PST: the scope changed to the compile stalls (the spec's latest Update)

- The reuse is task #1070's alone and is on ltx-rt (9e567e88e474, aa4c97ba9e6b, a851b7656b8b). Its jobs
  (`/home/smarton/fasth3/data/t1070/out/aa4c97ba9e6b-reuse10` and `-reuse4`, `verdict-rejudged.json` pass): every
  off, first, second and hit clip the same bytes; a hit clip 9.42 s against 9.71 s at 10 s (encoder 0.02 against
  0.36 s) and 3.57 s against 3.92 s at 4 s. a798f72908fa stays an unlanded fallback. `wait-reuse.sh` is no longer
  anyone's `retry_when`.
- Compile stalls, read and sized (result note of 20:27 PST, its text says 20:50 by mistake; proposal to sulphur, note 372809d752e13194):
  - Both are kernel builds for programs tied to a row count, paid when the kernels are not in the on-disk kernel
    cache. Records: `/home/smarton/fasth3/data/t1065/out/9cf21b09f31b-s10/results.jsonl` and `-s4` (task #1065's
    jobs 787 and 790, one shared `TT_METAL_CACHE`).
  - New prompt length: the presentation (prompt + 12 label tokens + 2 x 1010 vision tokens at 1344x768) is padded
    to 256-row buckets in `_encode_prompt_device`: 2304 holds prompts up to 272 tokens, 2560 up to 528, 2816 up to
    784. First clip in a bucket: 20 encoder programs + 1 denoising (the transformer's pad of the prompt). Job 787:
    +4.9 s (13.89 against 9.0 s). Job 790, same bucket, kernels on disk from job 787: +0.5 s (4.39 against 3.90 s).
  - New rung: packed rows = 34628 (4 s) or 75402 (10 s) + presentation tokens, so on serving's 2048-row ladder the
    rung flips at 204/205 prompt tokens at 4 s (36864 / 38912) and at 390/391 at 10 s (77824 / 79872). First clip
    in a rung: 20 denoising programs, +6.0 s (9.89 against 3.9 s, job 790).
  - Serving (sulphur d181c3f42, read only): `h3_shape_warm` runs start + last frame at `H3_WARM_PROMPT` (49 tokens)
    and `H3_WARM_PROMPT_LONG` (379): buckets 2304 and 2560; 10 s both in rung 77824; 4 s one in each rung.
    `cache_warm.py` runs the kernels unit with `H3_WARM_PROMPT_ENCODER=1` (every prompt bucket to disk). A length
    turned to at a job's turn keeps one text-only gen (`keep = 1`), so the answer length's start + last frame rungs
    compile in the stream's warm-up render and in the first answer on the other side of 204 tokens. Nothing
    reaches rung 79872.
- Decision: no pipeline change. Every fix that keeps output identical is a warm-up, and when it runs is serving's
  choice (load time, which lengths a box holds, the audio trace guard). The tree already has what it needs
  (the warm prompts, `encode_prompt`, `_warm_prompt_encoder_envelope`). Coarser token padding is rejected: it
  removes no rung compile, slows every encode, and identical output is unproven. No device job ran in this task.
- Why task #1070's 10 s clips (9.71 s off, 9.42 s on a hit) are slower than task #1065's 9.06 s: its driver kept the
  tree's own ladder (`packed sequence 77527 -> bucket 82688`, run.log of `aa4c97ba9e6b-reuse10`), task #1065's used
  serving's 2048-row ladder (`77704 -> bucket 77824`). Forwards 2.19 / 2.09 / 2.09 / 1.44 against 1.98 / 1.86 / 1.86 /
  1.38 s. The reuse saving is the encoder's (0.36 -> 0.02 s) and does not depend on the rung.
- Decision "no device job ran in this task" above is superseded by the coordinator's update of 20:36 PST (below).

## Run 3888, state at 2026-11-30 20:55 PST: the before/after timing the coordinator ordered (update of 20:36 PST)

- The reuse is on ltx-rt as a851b7656b8b (task #1070, landed 20:17 PST; blx04 jobs 799 and 802). a798f72908fa on this
  task's branch is never pushed. The hand-off check asked for the 4 reuse tests failing on the base: run on
  4366b7002057's sources, 4 failed (AttributeError: policy has no PromptReuse / PROMPT_REUSE_KEEP / prompt_reuse_key),
  log `/tmp/t1071_out/base-fail.log`; 4 passed on a798f72908fa.
- Ordered: time a first-seen prompt length and a first-seen rung, before and after a fix, on a head that holds
  a851b7656b8b. Head: a851b7656b8b itself (snapshot `/home/smarton/fasth3/data/t1071/tree-a851b7656b8b`, binaries of
  task #889's built tree, kernel cache `/home/smarton/fasth3/data/t1030/jit`).
- Jobs (files in this folder, commit 1fec0ed4570b on fasth3-opt): `run1071.sh a851b7656b8b before|after` runs
  `drive_t1071.py`: 10 s, 1344x768, start + last frame, 4 forwards, Mystic 0.25, serving's 2048-row ladder, every clip
  a first-seen request (the kept encodings are cleared before each clip). Blocks by prompt tokens: short 60 x2 and
  long 350 x2 (what serving's load warm covers: buckets 2304 and 2560, rung 77824), then rung 460 x3 (bucket 2560,
  rung 79872: first clip = first-seen rung) and len 700 x3 (bucket 2816: first clip = first-seen prompt bucket).
  Arm `after` adds one warm clip `fix` (650 tokens: bucket 2816 and rung 79872) before `rung` and `len`: its wall time
  is the fix's load cost with kernels on disk, its DRAM delta the memory cost; the first `rung` and `len` clips should
  then add no programs.
- Chain: `chain1071.sh`, detached as chain1071 (pid 107374) at 20:52 PST; state `chain1071.state`, log
  `chain1071.log`, done marker `chain1071.done` (holds its exit code), table `chain1071.table.txt` and
  `/home/smarton/fasth3/data/t1071/out/a851b7656b8b-table.{json,md}` (from `measure1071.py`). Job `before` = blx04
  broker job 811 (queued at 20:52 PST); `after` is submitted by the chain when 811 ends. A job that ends 7 (out of
  time, preempted) is submitted once more.
- Next step when the chain is done: read `chain1071.table.txt` and both `results.jsonl`
  (`/home/smarton/fasth3/data/t1071/out/a851b7656b8b-before/` and `-after/`); check `as_planned`, bytes equal in each
  block and across arms, stall by section and per program (about 0.25-0.3 s a program = kernels built, about 0.024 s =
  kernels on disk); post the `result:` note with the PST time; update the proposal numbers for sulphur (note
  372809d752e13194 carried estimates) if they differ; write the final message. A failed job: quote its last 20 log
  lines and first error line (`/var/log/tt-device-broker/*_<job>.log`, `out/<sha>-<arm>/batch/run.log`).
- No pipeline change lands from this task: the fix is a warm clip at load, which serving's worker runs.
