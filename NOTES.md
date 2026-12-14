# Task 1856: no table rebuild cost on a changed prompt or voice length (split recipe)

## Design (decided 23:20 PST 12-13)
- The tip rebuilds the RoPE tables in `_device_metadata` whenever the shape key changes; the key holds
  `layout.digest()`, so every new prompt token count or voice length rebuilds.
- Kept tables (task 1850's mechanism) hit only on an exact repeat of the shape: rare in a stream.
  One table per rung with only the count updated is impossible: the prompt length shifts every media
  row and is added to every media row's time coordinate.
- Chosen: keep nothing; make the host build exact and fast. Run the trig once per distinct coordinate
  per axis (t, h, w) and gather the rows. In the prepared table columns [2F*a, 2F*(a+1)) depend only on
  axis a; columns [6F, 128) are 1 (cos) / 0 (sin).
- Composes with task 1850 (repeat shape: upload kept host tables; new shape: fast build).

## Numbers
- Box split from task 1850's job 025 (yyz2-c21u08, 23:10-23:16 PST, load 33, 1350 MHz, 77824 rows):
  `_device_metadata` 0.0665 s, of it from_torch 0.0086 + 0.0068 s; host trig about 0.051 s.
  Index tables under 0.001 s each: RoPE is the whole cost.
- blx04 CPU (scratch/rope_fast.py, 4 threads, nice 19): reference 0.076-0.108 s; fast 0.032-0.055 s
  first version; bit-equal at 40, 41, 333 tokens and at rung 36864. index_select [N,40] 0.0002 s,
  cat to [N,128] 0.0084 s.
- Estimate: about 0.04-0.05 s saved per changed clip (stop bar 0.03 s).

## Next step
1. CPU test in models/tt_dit/tests/unit/test_minimax_h3_shape_cache.py (fails on 721c4cfd08d2), helper
   in pipeline_minimax_h3.py used by `_device_metadata`; one code commit.
2. Device job, both arms in one job: yyz2-c21u08 or yyz2-d35u02 first (update 23:22 PST; tt-buddy's
   beanfield-pick), d30u08 only if both queues exceed about 10 min. Kit patterns: tt-project/t1833/,
   worktrees/t1850/tt-project/t1850/. Send with `ttp detach <name> --step none --idle-ok ...`.
3. ttp checks, ponytail lane (opus), land branch from origin/ltx-rt, `ttp push --detach`.

## State at 23:33 PST 12-13 (run 7242, after compaction 4)

Done:
- Code: `_rope_tables` helper in pipeline_minimax_h3.py (trig once per distinct coordinate per axis, rows
  gathered, constants concatenated); `_device_metadata` calls it. Keeps nothing on host or device, no off key.
- Test: `test_a_new_prompt_length_builds_its_rotary_tables_from_the_distinct_coordinates` in
  test_prompt_reuse_minimax_h3.py (that file runs in the push check). On the base it fails:
  `scratch/cputest.sh models/tt_dit/tests/models/minimax_h3/test_prompt_reuse_minimax_h3.py -k rotary`
  -> 2 failed (assert sum(trig_rows) < padded_len // 10). With the change: 87 passed, 5 skipped over
  test_prompt_reuse, test_trace_release, test_minimax_h3_shape_cache, test_packing.
- blx04 CPU timings (4 threads, nice 19, load about 33; min of 5), bit-equal True everywhere:
  F=16, 79872 rows: per-row 0.049-0.058 s -> 0.023-0.038 s; 36864 rows: 0.020 -> 0.007 s.
  F=20, 79872 rows: per-row 0.093-0.102 s -> 0.042-0.047 s; 36864 rows: 0.016 -> 0.006 s.
- What is left in the helper is the write of two fresh 40 MB tables (page faults; THP madvise):
  fresh `torch.ones(N,128)` 0.009 s (4 threads) / 0.018 s (1 thread) each, a warm fill 0.0002-0.0014 s,
  the trig on distinct coordinates 0.003-0.005 s. Variants (cat, embedding_bag, assign) all sit at 0.024-0.050 s.
  A reused host buffer would remove it but is state (and unsafe beside task 1850's kept host tables):
  not built. The device A/B decides by the stop rule (under 0.03 s saved on changed clips: no push).
- Box preference (coordinator update 23:22 PST): yyz2-c21u08 or yyz2-d35u02 first; yyz2-d30u08 only when
  both have a queue over about 10 min. Picker: python3 /home/smarton/tt-buddy-work/tt-project/harness/bin/beanfield-pick

Next step, exactly:
1. Build the two-arm job under tt-project/t1856/ from task 1850's kit
   (tt-project/worktrees/t1850/tt-project/t1850/: job1850.sh, run1850.sh, send1850.sh, patch1850.py, rows1850.py)
   and task 1833's split-recipe driver (tt-project/t1833/drive1833.py): arms tip 721c4cfd08d2 and my code commit,
   kinds steady / new prompt / new voice / new pictures, 3 measured clips each, first clip of each arm dropped.
2. device-lint, send detached (`ttp detach <name> --step none --idle-ok ...`), hand off waiting.

## State at 23:42 PST 12-13 (after compaction 5)

- Code + test committed: 106b669d162b (`_rope_tables` helper: trig once per distinct coordinate per axis,
  `index_select(out=)` straight into the final tables; nothing kept). Test fails on the base (2 failed at
  `sum(trig_rows) < padded_len // 10`), passes on the head (81 passed, 5 skipped over prompt_reuse + trace_release + packing).
- Helper timings on blx04 (4 threads, load 33), bit-equal everywhere: 79872 rows 0.04-0.10 s -> 0.010-0.029 s;
  36864 rows 0.016-0.019 -> 0.004-0.005 s. Estimate on the box: 0.03-0.05 s saved per changed clip.
- Box: picker at 23:37 PST says yyz2-c21u08 (0 s), d35u02 660 s, d30u08 303 s. But the 40 GB card file, its weight
  cache, the voices, build-a29b7b89691c and tree-721c4cfd08d2 are only on yyz2-d30u08. Reason line:
  "box yyz2-d30u08: the 40 GB card file, its weight cache, the voices and the staged tip tree are only there;
  yyz2-c21u08 (picker: 0 s) would need the 40 GB copy and a one-time weight build, over 10 minutes; yyz2-d35u02 has
  no build and no card and a busy serving worker (660 s)."
- Job design: ONE broker job, ONE process, both arms. Tree = the land commit (origin/ltx-rt tip + cherry-pick of
  106b669d162b), staged with --link-dest against $T/tree-721c4cfd08d2 (pattern: t1850's send1850.sh stage()).
  Driver = patched copy of tt-project/t1833/drive1833.py: token carries an arm letter, clip name differs per arm,
  before render() `pm._rope_tables` is set to the tip's two calls (arm t) or the committed helper (arm h).
  Rows: between_forwards_s, call_s, _device_metadata seconds, load1, aiclk, per kind and arm; sha compare across arms.
- Next step: build tt-project/t1856/{patch1856.py,job1856.sh,send1856.sh,job.procs,rows1856.py}, stage, device-lint,
  send detached (`ttp detach t1856-ab --step none --idle-ok "waits on the yyz2-d30u08 broker" -- ...`), hand off waiting.

## 23:50 PST 12-13: tip moved, land commit, kit (state after compaction 6)

- origin/ltx-rt is dc803793a692 (task 1850 landed, 0030bbca542e: `_device_metadata` returns host tensors; a NEW shape still
  builds from scratch, so this change still applies).
- Land branch `ttp/t1856-split-recipe-h3-base-pipeline-no-table-r-land` = dc803793a692 + cherry-pick = bd5ff4ccf50e (one
  commit, two files). Temp worktree `tmp/land` (remove before the hand-off). Its CPU tests: 90 passed, 5 skipped
  (`tmp/land-tests.log`).
- Coordinator update 23:45 PST: before `ttp push` send `ttp note --to ltx-rt-mac` (what, files, rows, push time; < 1000
  chars, `[Authored by AI]`), id in the hand-off; no job on yyz2-d35u02; pushed diff = pipeline file + its test only.
- Kit in `tt-project/t1856/`: `patch1856.py` (makes drive1856.py + job1856.sh from task 1833's kit), `job.procs` (36 clips,
  one process, blocks t:X h:X h:Y t:Y, token suffix -at/-ah picks the rope build; first clip of each block dropped),
  then `send1856.sh` (stage, lint, broker send, pull) and `rows1856.py` (rows per kind and arm, byte compare).
- Box: yyz2-d30u08 (the 40 GB card file, weight cache, voices and build are only there).
- Next: finish send1856.sh + rows1856.py, stage, lint, send detached (`ttp detach t1856-ab --step none --idle-ok ...`),
  hand off `waiting`; then rows -> stop rule (< 0.03 s: no push) -> checks, ponytail, note to ltx-rt-mac, `ttp push`.

## 23:56 PST 12-13: job sent (second try), checks queued

- First send (detach `t1856-ab`, 23:50 PST) ended with exit 75 before any broker job: my sender carried task 1833's
  `fasth3-checks-spill-pre` gate, and it refused on host load (73.1 on 64 cores; line 48). The spec says "no load bar",
  so the sender now treats the load line as a log line only (all other reasons still stop it). Nothing ran on the box.
- Second send: `ttp detach ... t1856-ab2 -- tt-project/t1856/send1856.sh` at 23:55 PST.
  log `tt-project/state/runs/7242/t1856-ab2.log`, rc `.../t1856-ab2.rc`
  retry_when: `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7242/t1856-ab2.rc`
  results land in `/home/smarton/fasth3/data/t1856/out/ab/` (`read.txt` has the ROWS lines; `sent` has "TAG ID").
- Picker at 23:51 PST picked yyz2-c21u08 (wait 0 s); I stay on yyz2-d30u08: the 40 GB card file, its weight cache, the
  voices and the build are only there (copy + weight build on c21u08 is over 10 minutes of queue time), and message
  5668 calls c21u08 rows suspect until tt-buddy's reset.
- `ttp checks --detach --target origin/ltx-rt` runs from `tmp/land` on bd5ff4ccf50e: `runs/7242/checks.out`, `checks.rc`
  (queued for a host slot at 23:53 PST). `ttp slop --diff`: one new duplicate name (`_rope_tables` also in
  models/demos/gemma4/tt/dflash_drafter.py, another model), magic +4.
- Next: ponytail lane (opus) on `tmp/land.diff`; when the rc file exists read `out/ab/read.txt`; stop rule (saved under
  0.03 s on changed clips, or a byte difference: no push); else note to ltx-rt-mac, then `ttp push --detach` from the
  land branch (switch only after the sender ended), serve line, note to sulphur, gap row, clean-up, result.json.

## 23:59 PST 12-13: hand-off `waiting` on broker job 066

- Broker job 066 on yyz2-d30u08 (tag t1856-ab-075512) was sent 23:55:13 PST and is queued third: behind job 059 (task
  1842, running), 062 (Quad's t15904) and 065 (task 1857), each up to 10 minutes. Expected start about 00:20 PST, end
  about 00:28 PST; the sender then pulls the rows and writes `/home/smarton/fasth3/data/t1856/out/ab/read.txt`.
- Done since the last block: ponytail lane (opus, fresh context): pass, no findings (`runs/7242/ponytail.json`);
  `ttp checks` on bd5ff4ccf50e: 4 checks passed; `ttp slop`: duplicate name `_rope_tables` (gemma4 demo, unrelated).
- Next run: read `tt-project/t1856/drafts.md` (note texts, landing steps), then `tail -5` of the sender log and
  `read.txt`. Stop rule first. A failed job: last 20 log lines + first error line from `out/ab/log/<tag>/`.
- `tmp/land` (detached worktree of the land commit) still exists: remove it before the switch to the land branch.

## 00:30 PST 12-14 (run 7272): job 066 read, decision to push

- Job 066 (yyz2-d30u08, 00:05-00:13 PST 12-14, 32 chips 1350 MHz, load 60-74) stopped at the driver's 500 s budget
  (code 7, broker saw 0, no reset) after 28 of 36 clips: block t:Y never ran, so the tip arm has 2 clips a kind.
- Rows (`/home/smarton/fasth3/data/t1856/out/ab/read.txt`): table calls a changed clip tip 0.132 s (n 6, median 0.111)
  -> head 0.070 s (n 10, median 0.066); full-pass call (between forwards) 0.075 -> 0.044 s, ranges do not overlap;
  small-pass call (before the first forward) 0.057 -> 0.027 s (median 0.036 -> 0.024). Steady 0 in both.
- Between forwards as a whole: changed tip 0.809 / head 0.882; steady tip 0.708 / head 0.732. Same code on steady
  clips, so this is drift of other host steps between blocks (StateTensor.update 0.33-0.38 s, _pad_host_rows
  0.04-0.06 s, upscale 0.35-0.56 s are higher in the head blocks on steady clips too). The row cannot resolve 0.03 s.
- 9 of 9 clip pairs byte-equal (frames, sound, latent sha256). No compile in a measured clip, no trace capture.
- Stop rule: saving by the timer on the changed call 0.062 s mean, 0.045 s median (>= 0.03 s): push. No second job
  (spec: ONE job; yyz2-d30u08 carries Quad's 12 h run; more clips at this load would not resolve the whole-gap row).
- Note to ltx-rt-mac before the push: id 8ac1bcd0f53e2395 (00:27 PST, route ltx-rt-mac@Steve-Martons-Mac).
- Next: `ttp push --detach` from the land branch (bd5ff4ccf50e on tip dc803793a692); after it lands: `ttp note
  "landed: ..."`, serve line 1 (only if the pushed sha is bd5ff4ccf50e), note to sulphur (drafts.md 2, with the
  table-call rows), `bin/fasth3-gap-row`, box hours, clean-up of my folders on yyz2-d30u08, result.json.

## 00:35 PST 12-14 (run 7272): landed, serve line moved, notes sent

- `ttp push` landed bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae on ltx-rt at 00:31 PST 12-14 (same sha as the device
  job's tree; marker `tt-project/state/pushes/t1856-20261214-082658-484778.json`).
- `tt-project/t1856/after-land.sh` ran (stamps in `/home/smarton/fasth3/data/t1856/after-land/`): landed note; line 1 of
  `/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt` moved dc803793a692 -> bd5ff4ccf50e at 00:32 PST (backup
  `.bak-1214-t1856`); note to sulphur 638467053194d2d9 (820 characters); my folders on yyz2-d30u08 removed
  (`t1856`, `in/t1856`, `bin/job1856.sh`; the shared tree-721c4cfd08d2 stays).
- Note to ltx-rt-mac before the push: 8ac1bcd0f53e2395 (to `ltx-rt-mac@Steve-Martons-Mac`).
- No gap-table row: `fasth3-gap-row` updates a row in place; the rows this could go under (ref2va-setup, task 966;
  beyond-list, task 1812) hold another task's landing.
- Read of job 066 beyond `read.txt` (28 clips; per clip windows from marks / forward_start_t / step_t / setup_calls):
  - table call between forwards (full pass), changed clips: tip 0.065-0.086 (mean 0.075, n 6), head 0.035-0.061
    (mean 0.044, n 10); ranges do not overlap. Small-pass call before the first forward: tip mean 0.057 (median 0.036,
    one 0.167 outlier), head mean 0.027 (median 0.024).
  - the whole gap between forwards did not resolve it: changed tip 0.809, head 0.882; steady tip 0.708, head 0.732
    (same code on steady clips: block drift at load 60-74). Named steps: StateTensor.update 0.33-0.38 s a clip,
    _pad_host_rows 0.04-0.06 s, prepare_static_sources 0.07 s; unnamed remainder 0.13-0.33 s a clip, no pattern by arm.
  - stage sums (residue 0): steady head 0.734 + 0.018 + 6.657 (small 1.416, full 4.011, upscale 0.497, between 0.732)
    + 1.311 + 0.789 + 0.153 = 9.662. Changed head 0.677 + 0.012 + 6.801 (1.433, 4.030, 0.455, 0.882) + 1.341 + 0.884
    + 0.156 = 9.871. Changed tip 0.670 + 0.155 + 6.707 (1.387, 4.002, 0.509, 0.809) + 1.329 + 0.919 + 0.156 = 9.936.
    Steady tip 0.728 + 0.012 + 6.688 + 1.365 + 0.814 + 0.148 = 9.756.
  - bucket check against task 1833 (+0.057 s between forwards): `fasth3-reconcile bucket` flags 132 ms against 57 ms;
    1833's number is the between-forwards part only (0.051 s full-pass call at load 31-40; here 0.075 s at load 60-74),
    the 0.132 s also holds the small-pass call (0.057 mean, 0.036 median).
- Shortfalls: job stopped at its 500 s budget after 28 of 36 clips; the tip arm has 2 clips a kind (spec: 3).
- Next step: none but the hand-off (result.json in run 7272).
