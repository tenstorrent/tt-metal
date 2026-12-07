# Decode hang (qwen4-ab, "hang" agent)

Defect (run A, REPORT "Open defect: traced decode hangs"): ~1 hang per 227-250K uninterrupted B=8 decode steps; two
complete dumps, both chip 0 core 5-2 BRISC in the GR S7 x-feed leader's multicast write barrier, NOC0: one multicast to
30 cores never left the NIU (SW issued 1 more non-posted write than HW sent).

## Fix candidate: QMK_MCAST_SAFE (opt-in, default off)
The pattern of tt-metal's own dispatcher for its "mcast path reservation hangs" (cq_dispatch.cpp, write_packed /
write_packed_large: "always wait for a write barrier before doing an mcast that isn't linked to a previous mcast"):
`qmk::mcast_write_safe` / `qmk::mcast_sem_set_safe` (kernels/mk/qmk_common.hpp) wait until every earlier write of the
RISC's NoC is acked, then issue the multicast's packets as one linked chain (every packet but the last linked).
Plain `noc_async_write_multicast` of more than NOC_MAX_BURST_SIZE (16 KB) issues back-to-back UNLINKED packets with path
reservation, and the GR leader issued one multicast per rectangle with no barrier between: exactly the pattern the
dispatcher avoids. Sites: every GR feed multicast (gr.hpp rect_write / rect_sem_set: x / n / h feeds and epoch sets,
incl. the XL path) and the XFeed broadcast (bcast.hpp). Not covered (no hang localized there): far_mk consumer
deliveries, fabric_ar lane_recv (already linked data + sem set), qsa_dm mcast_all.

Checks (tools/mcast_safe_check.sh):
- Bitwise (msafe_smoke, snapshot fa4df9c7ad4, 12-07 10:23Z): test_mk_layer L2 / L3, B 1 / 8, row 0 and every
  intermediate, 4 steps: bitwise equal to the plain multicast path. In-program layer program (plain -> safe, us):
  L2 B1 120.5 -> 120.6, B8 198.8 -> 197.5; L3 B1 161.2 -> 162.3, B8 238.6 -> 239.8 (within noise, <= +0.7 %).
  Kernel cache confirms both variants compiled (MSAFE = 0u / 1u).
- Traced cost (msafe_cost, snapshot de9db6bef9e, 12-07 12:13Z; test_decode_stack 40 layers + head, --fill, ctx 4096,
  --distinct for B > 1, 20 iters, one run per cell): B1 6037 -> 6049 us/step (+0.2 %), B8 12366 -> 12340 (-0.2 %);
  both within run-to-run noise (1.1-1.5 %). B32 (msafe_cost32, snapshot 1a4d0cf3622, 14:22Z): 29776 -> 29134 us/step
  (-2.2 %; the plain cell matches msafe_cost's 29769). No cost at B 1 / 8 / 32.
- Default on: 1a4d0cf3622 (QMK_MCAST_SAFE=0 restores the plain multicasts).
- CI GPQA-198 hang (agentic-models run 47818208647, B=16, image before the flip): triage check_cb_inactive shows core
  5-2 NOC0 write cmd buf active (the GR S7 leader, same as A's dumps), 15-7 / 11-10 NOC0 read cmd buf active. The
  hung step is a plain decode (16 x 1 token); the last prefill was ~7 s (~350 decode steps) before the stuck wait, so
  the hang is not at the prefill -> decode handoff. CI sets TT_METAL_OPERATION_TIMEOUT_SECONDS=5: any device wait
  > 5 s is declared a hang (a risk for long-context prefill chunks).

## Watchdog (survivability): serve_run.sh SERVE_WATCHDOG_S (opt-in)
See the comment above watchdog() in tools/serve_run.sh. Progress = new lines in the adapter step log
(QWEN4_STEP_LOG); the adapter now also logs prefill_start (before each prefill chunk) and read (a decode output on the
host). Work in flight comes from the last line (prefill_start: prefill limit; decode: a dispatched step not yet read);
after a finished step (read / prefill) from /metrics running + waiting. On a stall: kill the server's process group,
tt-smi -r, 60 s, restart with the same args, wait healthy, append a watchdog_restart line.
- wd_test (12-07 13:04Z, de9db6bef9e): FAIL. The serve probe passed; the engine was SIGSTOPped right after a
  prefill_start line and the watchdog never fired: the first version took "work" from /metrics only, and vLLM's
  running / waiting gauges are published after a step finishes, so during the stuck step (its request newly added)
  they read 0 = idle. Fixed in c8e33398de1 (work in flight from the step lines; read lines; restart marker, without
  which the dead server's last unread decode line would restart an idle new server every SERVE_WATCHDOG_S).
  Checked off-board with a harness (fake server / metrics / tt-smi): idle after a read with metrics 0 -> no restart;
  prefill_start -> no restart at 12 s, restart at 20 s (prefill limit 20, stall 6); unread decode -> restart at 6 s;
  idle after a restart -> no restart; read + metrics running 2 -> restart.
- wd_test2 (12-07 14:58Z, snapshot 299e2a757fd, B=8 server, SERVE_WATCHDOG_S=60, PREFILL_S=180): WDTEST ALL PASS.
  No restart while idle 100 s; engine SIGSTOPped after a prefill_start: "in flight: a prefill chunk" note at 60 s, restart
  at 182 s (not before the prefill limit); client retried and got a reply after 361 s; engine SIGSTOPped in decode:
  restart after 70 s; reply after 331 s; short request after; idle 100 s: still exactly 2 restarts. One restart = kill
  ~20 s + tt-smi -r + 60 s + server load ~215-250 s, i.e. ~6 min of lost service per hang.
  Use: SERVE_WATCHDOG_S=300 (decode, > any decode step incl. a recapture) and SERVE_WATCHDOG_PREFILL_S above the longest
  prefill chunk (default 3600); the eval client must retry connection errors (lm_eval's local-chat-completions does).

## Note: test_decode_stack CB clash (cb_bisect, 12-07 16:54Z)
Decode-stack A/Bs at B=1 need --tiny on both legs. Without it, B=1 builds 32-row tiles and the static CBs clash with
L1 buffers on cores 4-7..6-9; the clash is already there at 6eaacd40835, so it is not a regression. With --tiny,
19dab245412 traces fine (5777 us/step).

## Hang loop with QMK_MCAST_SAFE=1
hang_safe2 (12-07 17:0xZ-17:39Z, snapshot of the hang worktree with the flip, tools/hang_repro.sh LOOP_B8: B=8, 3 active
rows from 4096, traced, page-table reloads on): 136,214 uninterrupted steps clean (positions to ~140K, every cross check
passed, ~13.1 ms/step incl. syncs). At A's flag-off rate (4 hangs in ~908K, ~1 per 227K), P(clean | fix ineffective)
= exp(-136214 / 227018) = 0.55: consistent with the fix, not evidence for it yet. About 680K clean steps would bring that
to ~0.05, or 5 more 38-min chunks. The CI soak (GPQA-198 at B=16 on the flipped image passed) adds served evidence.
