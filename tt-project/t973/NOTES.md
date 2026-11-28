## State 09:30 PST 11-28 (run 3491)

- Landing head: 9956b802b076 (bb807aef180, 5be9440ac09, 4703176b0ec, 9956b802b07 on ltx-rt tip c4776d4f357).
  4703176b0ec: a ref2va pipeline warms no low-res cell (lean check block 1). 9956b802b07: each cell runs once, also
  on a traced denoise (lean check block 2). Lean verdict pass on 9956b802b076 (run 3491 ponytail.json; the same opus
  reviewer re-checked the fix of its own block). Host tests exit 0 on it (run 3491 out/clip-6.log).
- Proof jobs (the two allowed, one per model) ran on 4703176b0eca: eros job 145 (completed, exit 0), hyperflow job 146.
  Both ran an untraced denoise (load record: trace_denoise false), so one warm run per cell: the code path of
  9956b802b076. No job ran on 9956b802b076 itself: say so wherever the proof is cited.
- Job 142 (eros on 5be9440ac096) was cancelled while queued; chain973c was killed. Job 139 rebuilt the eros weights
  under data/t648/dit_cache (ledger 6574).
- Detached in run 3491: chain973d (the jobs), land973y (`land973y.sh d 9956b802b076 4703176b0eca`: proof from
  out/4703176b0eca, plain `ttp push` of 9956b802b076, notes, gap row, receipt, clean-up, e2e/final.json), go973y
  (writes e2e/go-9956b802b076 once checks.out says passed on 9956b802b076 and ponytail.json passes on it).
- Next, once run 3491's land973y.rc exists: 0 = landed, copy run 3491's e2e/final.json into the new run's
  result.json; 3 = proof failed or no go (read land973y.log; a proof failing on the change: stop, quote the job log,
  no third job); 4 = push refused: hand off needs_review with head 9956b802b076.
- Commits on this branch need `SKIP=check-models-do-not-import-tests`: that hook fails on
  models/tt_dit/tools/diffvae_bench.py:756, which this change does not touch.

# t973: land #962's low-res warm-up (device proof in a shape that fits 600 s, then push)

State 2026-11-28 07:30 PST (run 3463). Nothing is pushed. No note went to sulphur. The coordinator's stop condition
(06:56 PST: two more jobs, no third) is reached: jobs 093 and 095 both failed, neither on the change. The next device
job needs the coordinator's go (asked by `ttp notify --severity high` at 07:25 PST).

- Landing head: 109d681580024b161bf06bf0c38b42e011e3f319 on branch
  `ttp/t973-continue-land-962-low-res-warm-up-device-land` = #962's two code commits on origin/ltx-rt b8c2bb48649.
  Diff +57 -4 in 3 files. The worktree `tt-project/worktrees/t973` is checked out on it and must stay clean until the
  push (land973.sh checks it).
- On 109d68158002: host tests (`test_lowres_steps_minimax_h3.py`, `tests/unit/test_h3_audio_ccl_preparation.py`, env
  of worktree t889's build) 48 passed, 15 subtests; `ttp checks --target origin/ltx-rt` 4 checks passed (run 3463
  `checks973b.log`); lean check by one fresh opus subagent: pass, one note (run 3463 `ponytail.json`). A later run
  needs its own `ponytail.json` and checks in its own run folder before `ttp push` (same head: copy is not enough,
  rerun `ttp checks`; the lean verdict must name this head).

## Device jobs so far (all blx04, preemptable, 600 s)
| job | plan | head | result |
|---|---|---|---|
| 086 | eros | c3ea38345902 | failed 06:33 PST: audio raise in the served off cell (proof driver) |
| 089 | hyperflow | c3ea38345902 | failed 06:49 PST: audio raise in `base:hf-10s-8f` (proof driver) |
| 093 | eros | 109d68158002 | failed 07:10 PST, exit 3 in 0.3 s, device never opened: `[t973] missing .../dit_cache/minimax-h3/comfy_pruned_10Eros_Max_h3_8stepTURBO_beta7_fix1_40265608072_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16/cache_dict.json` |
| 095 | hyperflow | 109d68158002 | failed 07:23 PST: `Failed: Timeout (>555.0s) from pytest-timeout` inside the driver's audio row |

- 086/089: cause (a), the proof driver (it served a 10 s clip under a live 6 s audio trace with no audio warm;
  vocoder_ltx.py:485/497). Fixed in `drive_t973.py` (base requests decode audio untraced, then an `audio` row).
- 093: task #975's clean-up removed `/home/smarton/fasth3/data/t648/dit_cache` at 07:08 PST. It held the only
  converted 10Eros-Max transformer on blx04; the links of t772, t807, t884, t955 and t962 to it are dead. It also held
  the text encoder, VAE decoder and audio decoder leaves t828's folder linked to.
- 095: load 256.6 s (089: 91.4 s) because the text encoder was converted from the checkpoint again (113 s + write);
  base 6 s 23.6 s (+439 programs), base 10 s 29.4 s (+230 programs), no audio raise; then the audio row called
  `_warm_audio_decode()`, which warms all 12 served lengths: lengths 8, 9 and 10 took about 66 s each (kernel
  compiles), and pytest's limit hit at length 10. The broker reset the box after it (clean, health verified 07:25 PST).
  No `loop` or `served` row was reached, so the driver fix is shown only as far as "no raise at the 10 s base request".

## Fixes made after 095 (no device job run on them yet)
- `drive_t973.py`: the audio row warms and captures only the lengths the plan serves (`pipeline._audio_warm_inputs`
  replaced on the instance; the row records `frames`).
- `run973.sh`: a missing transformer cache is no longer exit 3 when the cache entry is a folder of this task: the
  load converts the checkpoint and writes it.
- `/home/smarton/fasth3/data/t962/dit_cache/minimax-h3/comfy_pruned_10Eros_Max_..._resident_adaln` is now an empty
  real folder (was a link into t772's folder, whose leaf link is dead).
- The 4 dead leaf links in `/home/smarton/fasth3/data/t828/dit_cache/minimax-h3/` (text encoder, 2 VAE decoder
  leaves, audio decoder) point at sulphur's copies in `/home/sulphur/tt_dit_cache/minimax-h3/minimax-h3/` (read
  only; blx04 ledger entry 6565).
- Run copies of the scripts: run 3463 `e2e/` (same bytes as this folder).

## Next step (needs the coordinator's go: the stop condition allowed two jobs)
1. `ttp occupancy blx04 --step test`; `tt-project/harness/bin/fasth3-box-health blx04`; `ttp machines change list blx04`.
2. Copy this folder's scripts to the new run's `e2e/`, create the go file `e2e/go-109d68158002`, then
   `ttp detach chain973c --idle-ok "waits on the blx04 broker" -- bash $TTP_RUN_DIR/e2e/chain973.sh c eros:109d68158002 hyperflow:109d68158002`
   and `ttp detach land973c --idle-ok "waits on the blx04 broker" -- bash $TTP_RUN_DIR/e2e/land973.sh c 109d68158002`
   (check how run 3463 started them: `chain973b.log`, `land973b.log` headers). Hand off `waiting` on `land973c.rc`.
   - The eros job converts the 40 GB checkpoint first (text encoder: 113 s for 50 GB, plus about 40 s to write), so
     its load is about 200 to 250 s instead of 63 s; the rest needs about 60 s. If it runs out of time it stops
     cleanly (`stopped`), and the chain's second try finds the cache.
   - hyperflow: load about 91 s (all its caches are alive), then about 150 s.
3. land973.sh then does the push and the posts. rc 0: landed; rc 3: proof failed (quote the last 20 log lines and
   the first error line of `out/109d68158002/<plan>/batch/run.last.log`); rc 4: push did not land.
4. At the end: the rebuilt 10Eros-Max cache sits in t962's folder. Before removing
   `/home/smarton/fasth3/data/t962` (ledger 6551), ask the hand-off's follow-up what to do with it: other tasks' links
   (t772, t807, t884, t955) point at the removed t648 path. Then `ttp machines change close 6551`.

## Answers the coordinator asked for (update 06:56 PST)
- Which request raised: 086 the served off cell `eros-b7-10s-4f-off`; 089 `base:hf-10s-8f:0` (before any low-res
  request). Cause (a), the proof driver. Not (b): `warmup()` runs its low-res requests after `_warm_audio_decode` and
  `_capture_audio` covered every served length.
- Can a served worker on b8c2bb48649 meet the raise without this change? No for sulphur's worker
  (`/home/smarton/sulphur/ltx-server/ltx_server/worker.py`, the checkout): `_h3_guard_audio_trace` is installed on
  every build (line 998); on a change of length alone its `keep_length` catches this raise, drops the trace and
  decodes (lines 2097-2103, 2119-2125). A bare tree pipeline with `warmup=False` and a traced audio decode does meet
  it at its first length switch.

## Not checked (say so in the hand-off)
- The served request of the proof uses the warm-up prompt (other seed). Whether a much longer prompt puts the low-res
  stage on another rung, and so still compiles, is not checked.
- The host test proves `lowres_default_requests()`; that `warmup()` calls it is shown by the audio unit test's stub
  and by job 078's warm-up line (head 41bf5c01dc20: loop 27.3 s, 2 requests, +23 programs).
- A request with no references on a ref2va worker.
- The deployed sulphur release against the checkout read above.
