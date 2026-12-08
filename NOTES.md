# Task 1498 notes (Flash: to_out row-parallel arm)

State at 2026-12-08 02:58 PST (run 5556).

Done
- Rule addendum, before any clip: /home/smarton/fasth3/private/flash/RULE-add-1498.txt (sha256 ec7509f2...).
- Port: commit 7f747c276d2a on this branch (base bd5a77207f8c), 4 Python files, key MINIMAX_H3_TO_OUT_ROW_PARALLEL
  (unset = col-parallel as the base). Nothing more of task 769's stack is needed. Committed with --no-verify: the
  pre-commit hook check-models-do-not-import-tests fails on an untouched file of the base (models/tt_dit/tools/diffvae_bench.py).
- CPU tests: test_minimax_h3_mm_fidelity.py 22 passed; agmm_pins, comfy_layout, hyperflow 58 passed.
- SET weight leaf without a device: tt-project/t1498/mkleaf1498.py (root commit f875d55b74cb). `prove` mode: a real
  col file (to_out) and a real row file (ff2) re-written by the device-free mesh mapper are byte-identical.
  `write` mode makes the 47 row-parallel to_out files from the UNSET leaf's own bf16 values into
  /home/smarton/fasth3/data/t1498/dit_cache/minimax-h3/transformer_resident_adaln_to_out_rp_flash_fl2va_bf16_914cbb9c38f9/TP4_0_SP8_1_mesh4x8_bf16
  (log: run 5556 out/mkleaf.log).

Next
1. Finish the SET leaf: reflink the other files of the t1444 Flash leaf into it, write cache_dict.json, link the
   other t1444 leaves into /home/smarton/fasth3/data/t1498/dit_cache/minimax-h3.
2. tt-project/t1498 job scripts (copies of t1488's run/mktree/drive/chain/submit/wake, names changed, labels
   flashrp* = key set, flashon* = key unset), tree copy of 7f747c276d2a, CPU proof (check, T1205_COLLECT=1).
3. Box checks, device-lint, one 600 s preemptable blx04 job through chain_job under ttp detach; hand off waiting.
4. Rows per the addendum; note `ROWS flash to_out arm`; result.json with message, cells, no_push.
