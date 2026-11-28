# t973: land #962's low-res warm-up (device proof in a shape that fits 600 s, then push)

State 2026-11-28 07:12 PST (run 3463).

- Landing head: 109d681580024b161bf06bf0c38b42e011e3f319 on branch
  `ttp/t973-continue-land-962-low-res-warm-up-device-land` = #962's two code commits rebased onto origin/ltx-rt
  b8c2bb48649 (task 960's two Sol commits landed 06:44 PST); `git range-diff` against c3ea38345902 marks both '='.
  Diff +57 -4 in 3 files. The worktree `tt-project/worktrees/t973` is checked out on it and must stay clean until the
  push (land973.sh checks it).
- On 109d68158002: host tests (`test_lowres_steps_minimax_h3.py`, `tests/unit/test_h3_audio_ccl_preparation.py`, env
  of worktree t889's build) 48 passed, 15 subtests; `ttp checks --target origin/ltx-rt` 4 checks passed (run 3463
  `checks973b.log`); lean check by one fresh opus subagent: pass, one note (a ref2va worker that loads 10Eros-Max also
  runs the 6 s request with no references; left as is), run 3463 `ponytail.json`.
- First chain `chain973a` on c3ea38345902 failed both jobs, nothing pushed. Job 086 (eros, 06:33 PST) and job 089
  (hyperflow, 06:49 PST): `RuntimeError: audio CCL is not prepared for this decoder/shape; warm before capture`
  (vocoder_ltx.py:497). Cause (a), the proof driver: with `warmup=False` the first 6 s request took the audio capture
  inside the request, and the first 10 s request (086: the served off cell; 089: `base:hf-10s-8f`, before any low-res
  request) could not warm its audio under the live 6 s trace (vocoder_ltx.py:485 warms only with no trace live). The
  tree's `warmup()` warms (`_warm_audio_decode`) and captures (`_capture_audio`) every served length before its
  low-res requests, so the change is not the cause. Rows of 086 before the raise: loop 4.688 s, +20 programs, 0
  captures; served 6 s 3.929 s, +0 programs, 0 captures, low-res line; off cell no low-res line.
  Output kept in `/home/smarton/fasth3/data/t962/out/c3ea38345902/`.
- Driver fix (`drive_t973.py`): the `base` requests decode audio untraced (`trace_audio` off, `_warming_audio_trace`
  on, as warmup()'s generations), then an `audio` row: `_warm_audio_decode()` and `_capture_audio()` at every served
  length; then `loop` and `served` as before. This is warmup()'s own order.
- Chain `chain973b` (detached, run 3463 `chain973b.log/.rc`, scripts in run 3463 `e2e/`): plans `eros` then
  `hyperflow` on 109d68158002. Job 093 (eros) queued 07:10 PST behind ltx-host's job 092.
  Coordinator's stop condition (06:56 PST): if these two jobs do not give a pass, stop and hand off with the cause
  and the head; no third.
- Landing: detached `land973b` (run 3463 `land973b.log/.rc`; `land973.sh b 109d68158002`); go file
  `e2e/go-109d68158002` created 07:08 PST. It runs `proof973.py` (writes `chain973/proof-109d68158002.json`),
  `ttp push --detach`, then posts `ttp note "landed: ..."`, the note to sulphur (`note973.py`),
  `fasth3-gap-row low-res 0 <sha> 962` and the o176 receipt. What it did: `chain973/land973.posted`, the sha in
  `chain973/land973.sha`.
- Can a served worker on b8c2bb48649 meet the raise without this change? No for sulphur's worker
  (`/home/smarton/sulphur/ltx-server/ltx_server/worker.py`): `_h3_guard_audio_trace` is installed on every build
  (line 998); it releases the audio trace before a decode whose programs, shape or memory changed, and on a change of
  length alone its `keep_length` catches this raise and releases, then decodes (lines 2097-2103, 2119-2125). A bare
  tree pipeline with `warmup=False` and a traced audio decode does meet it at its first length switch.

## Next step (the wake after land973b ended)
1. `cat <run 3463>/land973b.rc; tail -30 <run 3463>/land973b.log; cat /home/smarton/fasth3/data/t962/chain973/land973.posted`.
   - rc 0: landed. Do what `land973.posted` lacks (note to sulphur, gap row, o176 receipt). Copy the proof numbers
     into the hand-off.
   - rc 3: a job failed or a cell compiled: quote the failed job's last 20 log lines and first error line
     (`out/109d68158002/<plan>/batch/run.last.log`), hand off with the cause and the head. No third job.
   - rc 4: the push did not land: read its output in land973b.log; rebase the -land branch if it conflicted (device
     jobs stand under the 05:00 PST rule unless a landing edits the warm-up functions).
2. Remove `/home/smarton/fasth3/data/t962` and `ttp machines change close 6551`.
3. Write the done hand-off.

## Not checked (say so in the hand-off)
- The served request of the proof uses the warm-up prompt (other seed). Whether a much longer prompt puts the low-res
  stage on another rung, and so still compiles, is not checked.
- The host test proves `lowres_default_requests()`; that `warmup()` calls it is shown by the audio unit test's stub
  and by job 078's warm-up line (head 41bf5c01dc20: loop 27.3 s, 2 requests, +23 programs).
- A request with no references on a ref2va worker.
