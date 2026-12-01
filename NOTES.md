# task #1106 notes (worker, written 13:58 PST 2026-12-01, run 4026)

Head: cfe513265367 = ltx-rt's tip 131ab76fe28e + three code commits (104 added lines) + one notes commit:
- 069ae7806ea3 the learned latent upscaler takes a first-pass height that does not split over the mesh rows
- 1e65a37d3ef8 the early refusal (task #1104's unlanded 3158c263a249, written my way)
- cfe513265367 the 13:20 PST update's lean cuts: no dtype argument, named blockings, mesh-composer readback; the
  fake-mesh refusal test deleted (the split check is tested directly in test_latent_upscaler_minimax_h3.py)
Land branch `ttp/t1106-h3-two-pass-the-device-latent-upscaler-a-land` = origin/ltx-rt + those three (no notes).

Done: rows job 990 on 1e65a37d3ef8 (parity pass at 30x40, 26x46, 32x56; `rows-parity:` note and notify sent 13:34
PST); shimmer measures (/home/smarton/fasth3/data/t1106/measures/shimmer-table.txt): hedgehog within the rule, alley
window 1.259x = miss, but those two alley clips do not share a first pass (PCC 0.902).
Host tests on cfe513265367: 79 passed. Commit needs `SKIP=check-models-do-not-import-tests` (pre-existing failure on
models/tt_dit/tools/diffvae_bench.py:756, same on ltx-rt).

Running detached (run 4026): chain1106-land = `tt-project/t1106/chain1106.sh cfe513265367 land` -> ONE blx04 job
(retry only after a preempt or kill; job limit: 990 + this + one retry). Results
/home/smarton/fasth3/data/t1106/land/results.jsonl; `python tt-project/t1106/gate1106.py land cfe513265367` judges:
every upscale bit-equal to job 990's (proves the composer readback), learned request under the audio trace (capture,
replay) bytes f393db19, default request a851c9e3 untraced and traced, net before/after the requests max abs 0.0.
If the upscales are not bit-equal: revert the readback hunk of cfe513265367, retry once with the new head.
Host-swapped alley clip `2ph-1024-fl-ca-s6` (host upscale of job 990's own alley first pass, prep-host.json: PCC
0.999908 against the device upscale): export + measure it via fasth3-cpu (cpu1106.sh / m1106.py) for the
like-for-like alley row of TABLE.txt, only if its first pass is bit-equal to job 990's.

Then: `ttp checks --target origin/ltx-rt` on the land head, `git diff --numstat origin/ltx-rt...HEAD` < 400,
`ttp push --detach`, `ttp note "landed: <sha> ..."`, ONE `ttp note --to sulphur` ([Authored by AI]; says the learned
kind ran under the worker's warm sequence with trace_audio True, not the tree's full warmup=True),
`ttp task FastH3 superseded 1104 <sha>`, `ttp obligation receipt o379`, result.json.
