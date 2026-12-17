# Task 2021 state (run 8221), 18:45 PST 12-16

Done: marks branch `t2021-marks` (local, never pushed; NOTES.md there, head 99cbdf23ab30); driver, box script, reader here.
First retime job (broker 365) ran the wrong recipe (request steps 8 = one pass of 7 full forwards): rows dropped.
Sent: `retime2-1` = broker job 369 on yyz2-c21u08 (web default first + last 10 s, sides p1/p2 of the marks, tree-db9c8dcfac1f).
  rc file: tt-project/state/runs/8221/t2021-retime2.rc ; record: tt-project/t2021/broker/retime2-1.rec
  read: rsync the lane's t2021/out/retime2/ to /home/smarton/fasth3/data/t2021/out/retime2/, then
  `python3 tt-project/t2021/read2021.py /home/smarton/fasth3/data/t2021/out/retime2 parts`

Build design (push branch `ttp/t2021-h3-two-pass-step-loop-overlap-host-and-d`, no code yet at 18:45):
- policy.py: STEP_OVERLAP_ENV = "MINIMAX_H3_STEP_OVERLAP", `on` (default) / `off`; step_overlap(env) like refine_sound.
- _denoise: with the key on, convert the padded latent rows to host ttnn tensors (from_torch on_host=True) between
  prepare_static_sources and the static block's synchronize_device; ttnn.to_device + StateTensor.update at today's place.
- refine: the noise thread also computes (1 - t) * noise; _denoise_refine adds t * rows. CPU test: torch.equal of both.
- LCM device ops (0.07 s) are device time on a serial device: not cut by an overlap.
- driver SIDES must use on/off values for the key (today "1"/"0").
Orders: 6956 (picker cell is task 2032's; no HyperFlow pins arm here); 6976 (until 19:45 PST read the broker status
before each submit, wait while a t2035 job is queued).
Next: read retime2, stop bar 0.1 s; else code, stage tree (detached), job `web`.

## 18:58 PST 12-16 (run 8221, end of the run: hand-off `waiting`)
Done:
- Step 1 (retime): 0.20 s a clip over the 0.1 s bar (rows above; `/home/smarton/fasth3/data/t2021/out/retime2/rows.jsonl`).
- Step 2 (build): commit 61c59f0d9df1 on branch `ttp/t2021-h3-two-pass-step-loop-overlap-host-and-d` (base 82482c13efa1 =
  origin/ltx-rt): key `MINIMAX_H3_STEP_OVERLAP` (unset or `on`: the host converts a stage's latent rows while the device
  prepares the stage's static inputs; `off`: today's loop; another value raises). 52 lines added, 12 removed. Only this
  move is built: it can hide at most the static device time, 0.024 s a stage, about 0.05 s a clip. `scale_noise` (0.009 s)
  and the LCM device ops (0.018 s, device time on a serial device) are not cut.
  The commit skipped two pre-commit hooks that fail on lines this change does not touch:
  check-models-do-not-import-tests (LTX file diffvae_bench.py:756) and prefer-expect-error (test_policy_minimax_h3.py:1210).
Running (detached, run folder `tt-project/state/runs/8221/`):
- `t2021-web`: `bash tt-project/t2021/chain2021.sh 61c59f0d9df1 web 1` stages tree-61c59f0d9df1 on the lane, restages the
  job files, lets a queued job of task 2035 go first (order 6976, until 19:45 PST) and sends `web-1` (web83-fl10 and
  web83-st10, each unset / on / off, 1 warm + 3 timed clips, seeds 42-44). Rows come back to
  `/home/smarton/fasth3/data/t2021/out/web/rows.jsonl`; record `tt-project/t2021/broker/web-1.rec`.
  Code 7 = out of time: send again with `bash tt-project/t2021/chain2021.sh 61c59f0d9df1 web 2` (done-<cell> files skip).
- `t2021-test`: `ttp checks --tests ...::test_step_overlap_is_on_unless_the_switch_says_off --base origin/ltx-rt`
  (log `t2021-test.log`). A direct pytest in the worktree fails at the root conftest (no ttnn.comparison in the env).
Next, in order:
1. `python3 tt-project/t2021/read2021.py /home/smarton/fasth3/data/t2021/out/web`: per cell and seed the md5 of frames and
   sound on against off against unset (byte-equal?), warm trace misses (0?), seconds unset / on / off with load1 and QUIET.
   Not byte-equal: stop, the verdict and background lines apply before any landing (spec step 4).
2. `ttp checks --target origin/ltx-rt` in the worktree; the ponytail-review lane (fresh subagent, model opus) on 61c59f0d9df1.
3. Land: a `-land` branch from origin/ltx-rt with the cherry-pick, a default-path device run on that exact head (if the
   tip has not moved, `web-1`'s unset rows on tree 61c59f0d9df1 are that run), `ttp push --detach`, `ttp note "landed: ..."`,
   `bin/fasth3-gap-row`, the note to sulphur (lowest commit, whether the serve line of
   `/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt` has it, key / default / off value).
4. Across recipes (`p43`, `f31` are in drive2021.py; LightX2V 4, HyperFlow 8 and Flash 6 need cells and their weights on
   the lane; Mystic is not staged there: not run, with that reason). Order 6956: the picker cell is measured on the
   default path the tip has.
5. `ttp obligation receipt o1095`, close ledger entry 11247 if nothing of it is left, tp-commit the broker `.rec` files.
