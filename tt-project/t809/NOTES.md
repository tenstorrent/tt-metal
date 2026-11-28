# t809: review of #791 (row-parallel to_out, MINIMAX_H3_TO_OUT_ROW_PARALLEL, default off)

## State (2026-11-28 04:45 PST)

- Landing head now 33316b3dd06c98efb3d6ac0671ebca9745f41ff6, branch `ttp/t809-land-791-to-out-rp-r2` in worktree
  `tt-project/worktrees/t791`: the same product commit picked onto origin/ltx-rt bc3430de84e (04:45 PST 11-28), no
  conflict. Not pushed. The first pick, e3cdf8f2589c on 006e48b30d37 (branch `ttp/t809-land-791-to-out-rp`), is what
  the device tree `/home/smarton/fasth3/data/t809/tree` holds; its build (worktree t764) does not fit the new head (ltx-rt changed C++ since).
- CPU on the new head 33316b3dd06c: `ttp checks --target origin/ltx-rt` exit 0, 4 checks passed (run 3434; a first
  run failed only on an extra command the checks' python cannot import numpy for). The flag test by exact id
  (`python_env/bin/python -m pytest --noconftest models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py::test_to_out_row_parallel_flag`,
  run in worktree t791) could not run on the new head: the import fails with ModuleNotFoundError: No module named 'ttnn.comparison' (new head's source: ttnn/ttnn/comparison.py; in the first pick's tree: 2 such files), so the only python env's ttnn is older than the new head, an environment gap and not a test failure; it needs the new head's build, as the device proof does. It passed on the first pick (5 passed, run 3303).
- Smoke job 976 (blx04, 21:54-22:33 PST 11-27) failed, exit 1, on the driver, not on the change. Its 243-frame part
  passed with the flag set at start: 50 to_out row-parallel with the pin, weight cache `..._resident_adaln_to_out_rp`
  written, warm and timed clip of seed 0 with equal hashes, anchor.json has "243" (timed clip 20.30 s wall: denoise
  14.19 s, VAE 5.80 s as the process's second decode). The 158-frame part then raised in the audio vocoder
  (`vocoder_ltx.py:497`, "audio CCL is not prepared for this decoder/shape; warm before capture"): with warm-up off, a
  second clip length in one process meets the first length's live audio trace. So there is no 158 anchor; the A/B
  jobs run one length a process and do not take that path.
- Chain `chain809` relaunched detached at 04:45 PST (run 3434, `relaunch809.sh`): `SETS="f243 f158 f243x" RAN=1` (job
  976 counts as the first of the 4 jobs), then `post809.sh` into `/home/smarton/fasth3/data/t809/post809.out`. End marker `/home/smarton/fasth3/data/t809/chain.done`.

## The jobs (run809.sh <set>)

| set | what | done file under /home/smarton/fasth3/data/t809/out |
|---|---|---|
| smoke | process starts with the flag set: the product builds row-parallel and writes its weight cache (`..._resident_adaln_to_out_rp`); one untimed and one kept clip of seed 0 at 243 and 158 frames; `anchor.json` | smoke/done |
| f243 | flag unset at start; blocks off, on, off, on with seeds 0 and 1 (2 untimed clips at the start, 1 after each switch) | f243/done |
| f158 | the same at 158 frames, plus seeds 2-4 in both arms when a clip is under 40 dB | f158/done-extras |
| f243x | seeds 2-4 in both arms at 243 frames, only when f243 was under 40 dB | f243/done-extras |

Between blocks the driver does on the loaded model what the attention constructor does under the flag (frees each
to_out weight, loads the other layout's from that mode's weight cache, sets the pin, releases the denoise traces).
The on clip of seed 0 is compared with the smoke job's clip (`anchor_match`): equal hashes show the in-process
switch gives the product's own flag-on output.

## Next step (the wake)

1. Read `/home/smarton/fasth3/data/t809/post809.out` (empty: `tt-project/harness/bin/fasth3-cpu bash tt-project/t809/post809.sh`): per arm
   per-step ms and clip s, each clip's PSNR, audio cosine, bit-identical, repeat and anchor fields, the fasth3_ab
   table and its reconcile line. The rows are on base 006e48b30d37 (dense 10Eros-Max), not on the served Sol preset.
2. A failed job: quote the last 20 lines and the first error line of `/home/smarton/fasth3/data/t809/out/batch-<set>/run.last.log`.
3. Reconcile with #791's per-operation numbers: 30 ms a step at 243 frames (0.24 s a clip), 22 ms at 158 (0.18 s):
   `tt-project/harness/bin/fasth3-reconcile bucket "to_out matmul + reduce-scatter + addcmul" 0.59 50 <measured ms a step> "#809 at 10 s"`.
4. Quality: not bit-identical by design. Under 40 dB: VBench on the 5 seeds x 2 arms with
   `tt-project/harness/bin/fasth3-score --list` (clips `out/f*/off_s<seed>.mp4`, `on_s<seed>.mp4`), stills and a
   side-by-side sheet under /home/smarton/fasth3/private/, audio judged on its own.
5. Pass: the new head needs its own device proof before the push: a tree and build of the current pick, one flag-on
   smoke (T809_LENGTHS=243 only, in run809.sh) and one standard H3 e2e through the broker. Then `ttp push --detach`
   in worktree t791 on `ttp/t809-land-791-to-out-rp-r2` (default off), `bin/fasth3-gap-row` if a row applies, and a
   follow-up naming the default-on change. Fail: changes_needed.

## Review findings so far

- Cuts (ponytail lens; the reviewer does not apply them):
  - attention_minimax_h3.py comment: "Measured 30 ms per step at 243 frames on a 4x8 Blackhole Galaxy." (run evidence);
  - mmrs_config.py `_K_TO_OUT`: "measured with ff2's pinned blocking on Blackhole", and the "untested" wording;
  - test_to_out_row_parallel_flag stubs the linears with a lambda and asserts the constructor's arguments (brittle).
- `_dit_weight_mode` adds `_to_out_rp` whenever the env is set, also where attention keeps the gathered matmul
  (non-Blackhole grid, line topology): a second 38.6 GiB weight cache for the same weights. Not blocking.
- The product commit depended on unlanded commit 8fc086b52ca; resolved as above. The flagged forward on the landing
  head is proven only by the smoke job.

## State (2026-11-28 05:45 PST, run 3444)

- chain809 ended rc=1: job 076 (f243) failed exit 3 at 05:21 PST, 576 s after submit; no `out/batch-f243` folder, cause unread (broker log of job 076 and `post809.out` not read). Not relaunched: the task budget ran out. Jobs used: 2 of 4. No verdict, nothing pushed. Next: the `continue:` follow-up in state/runs/3444/result.json.
