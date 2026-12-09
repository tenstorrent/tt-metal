# Task 1551 notes (scoring and CPU hosts after the Beanfield withdrawal)

State at 19:24 EST 12-08 (run 5888, after the 3rd compaction).

## Done
- Survey note `FIRST: hosts` written about 19:15 EST.
- Coordinator update of 19:17 EST (acked): yyz2-c31u02 counts as usable for CPU-only work; stage push-check
  overflow and VBench scoring there, ahead of the wait for yyz2-d30u08.
- c31u02 read (look files here: look-yyz2-c31u02.txt 19:13 EST, look2-yyz2-c31u02.txt 19:18 EST):
  64 CPUs, load 2.8, 490 G memory free, 774 G free on /mnt/raid, weka on cores 1 and 2, no FastH3 folders,
  no outage or pause in `ttp machines status`, ssh answers. `delivery.checks_spill_hosts` = ["yyz2-c31u02"].
- New fact: since 19:11 EST Quad's row for c31u02 reads `busy` (Quad task 15422, 24 h reliability soak,
  until 19:11 EST 12-09). Quad's soak spec says CPU-only check shards there do not block it.

## Open problem
Both tools refuse a host whose Quad row is not exactly `free`:
- `fasth3-checks-spill-pre` (line ~78) and so `fasth3-checks-stage` sends nothing;
- `fasth3-score-bean` `quad_ok()` so the route is not usable and copies with leave=True stop.
The coordinator's decision needs a recorded per-host CPU-only allowance in both tools, or the wait.

## Nothing changed on any box yet
bean-off still in place; no ledger entry, no FYI notes, no staging started.

## Exact next step
1. `ttp note` the line `c31u02: usable for CPU-only work` with the evidence and the busy row.
2. Settle the gate (smallest allowance in both tools, with their tests), then:
   ledger entries, FYI notes to Quad, tt-buddy, sulphur; `ttp detach` fasth3-checks-stage yyz2-c31u02;
   scoring chain (stage, parity clip, parity file, bean-off removed).
3. Hand-off with HOSTS / SCORING / CHECKS-OVERFLOW lines.
