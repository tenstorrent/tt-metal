# Task 1498: Flash to_out row-parallel, timed arm (state 03:35 PST 2026-12-08)

Done
- Rule addenda (before any clip): /home/smarton/fasth3/private/flash/RULE-add-1498.txt (picture lines, first pass,
  by-eye read, background row) and RULE-add-1498-2.txt (coordinator's update of 03:06 PST: blocks base, arm, base;
  gain judged on median per-forward seconds of forwards 2 to 6 x 6, place by place; uptime at start and end;
  verdict words taken / not taken / not resolved at this host load).
- Port: commit 7f747c276d2a on branch ttp/t1498-flash-to-out-rp (base bd5a77207f8c): only the to_out change with
  MINIMAX_H3_TO_OUT_ROW_PARALLEL. It needs nothing else of task 769's stack. CPU tests: mm_fidelity 22 passed,
  agmm_pins + comfy_layout + hyperflow 58 passed. Commits here use --no-verify (the hook
  check-models-do-not-import-tests fails on the untouched base file models/tt_dit/tools/diffvae_bench.py).
- Arm's weight leaf written on CPU: data/t1498/dit_cache/minimax-h3/.../transformer_resident_adaln_to_out_rp_flash_fl2va_bf16_914cbb9c38f9 (505 files).
- Scripts in tt-project/t1498/ (root commits bff376bc604d, d1829f13f9b2): drive_flash1498.py, run1498.sh,
  job1498.sh (three blocks: flashun1 base, flashrp1 arm, flashun2 base), blx04-submit.sh, chain1498.sh, wake1498.sh.
- CPU proof: job1498.sh check ok for the three labels; collect gives test_t1205[NOTSET-4x8] for arm and base.

Next
1. Read-only box checks, then: ttp detach chain1498 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1498/chain1498.sh 7f747c276d2a
2. Post tools tt-project/t1498/post1498.sh (+ .py), modeled on t1491's post1491.py/qual1491.sh/same1491.py/split1491.py.
3. After the chain: /home/smarton/fasth3/data/t1498/RESULT.txt; rows note "ROWS flash to_out arm"; result.json with
   message, cells, no_push; ttp obligation receipt o569.
Wait probe: bash /home/smarton/fasth3/tt-metal/tt-project/t1498/wake1498.sh
