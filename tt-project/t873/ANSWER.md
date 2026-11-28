Sync waits, measured with the cross-chip row swap on and off (exabox job 242186 on bh-glx-120-a06u08, 17:00-17:14 PST 11-27; 10 s shape, real Sol mask, 21.8% kept).

**No: starting compute while the swapped row blocks travel is not worth a design.** The swap costs 0.11 ms a call (5 ms a sparse step, 0.04 s a 10 s clip), not the 1.40 ms task #840 estimated, and no core waits for the travelling blocks (0.000 ms).

| ms a call | swap on | swap off |
|---|---|---|
| total, unprofiled | 11.65 | 12.29 |
| compute | 6.12 | 6.11 |
| ring K/V | 0.011 | 0.008 |
| mask pass | 2.28 | 2.17 |
| - of it: pre-pass on the balance core | 1.13 | 1.01 |
| sync waits | 2.91 | 3.69 |
| - wait for K/Q | 0.97 | 0.97 |
| - popping K/V pieces | 0.25 | 0.26 |
| - a chip's last core after its mean core | 1.05 | 1.09 |
| - slowest chip after the mean chip | 0.63 | 1.36 |
| rest | 0.33 | 0.32 |
| profiler cost (already taken out) | 0.37 | 0.46 |

- **Net of the swap:** it buys 0.77 ms a call (the slowest chip ends 0.73 ms sooner) for 0.11 ms, so it saves 0.65 ms a call = 31 ms a sparse step (x48) = 0.25 s a 10 s clip (x384). It stays on. blx04 gave the same unprofiled: 11.61 against 12.26 ms (job 897).
- **Which barrier:** before its first row a core waits 1.01 ms for the unit tables (0.72 ms planning them on one core a chip, 0.21 ms collecting every core's costs), then 0.97 ms for its reader's first K/Q. Both are the same with the swap off. On a random mask they are 0.44 and 0.25 ms: that 1.40 ms difference is the real mask's own planning and reader time, not the swap. The planning is what the plan cache and the member-table cut target (up to 1.5 ms a call). The reader's 0.97 ms has no marks inside it yet; one more profile job names it.
- **Gather writers after their last slice:** they wait for the chip to finish the imported rows (1.6 ms mean, 7.0 ms on the slowest chip), then send the results home in 0.015 ms. With the swap off they close in 0.002 ms. It is part of the swap, not a separate loss.
- The same mask at tau 1.00: the swap is a small net loss there (0.13 ms a call, 6 ms a step).

Gap: the Sol clip is 13.15 s against NVIDIA's 3.7 s, the sparse step 1414 ms against the 1217 ms that 1.55x needs; this result adds no new cut. All cuts with seconds: /home/smarton/fasth3/private/gap-table/index.html. Full table: tt-project/t873/ANSWER.md.
<!-- end of chat answer -->

## Record (task #873)
- Exabox: Slurm job 242186, bh-glx-120-a06u08, 17:00:29-17:13:41 PST 11-27 (13.2 box-minutes, 1 job), run t873-swap-1128T002217, units cut nsw sprof nprof nswb cutb, all rc 0. Data: /home/smarton/fasth3/data/exabox/t873-swap-1128T002217/ (table873.txt and table873.json copied here).
- Control: swap on 11.645 ms against #840's 11.608 (+0.3%); after the profiles 11.627 / 12.276 (no drift).
- blx04: broker job 897, unprofiled, 16:45-16:55 PST: 11.612 against 12.262 (+0.651).
- ab-check: no swap on/off A/B on record before this task. Bucket net 0.655 ms a call x 48 = 31.4 ms a step against the unprofiled A/B's 31.0: `fasth3-reconcile bucket` passes. #840's 1.40 ms a call (67 ms a step) was an estimate from the real mask against the random-mask line, "likely cause, not isolated"; measured swap cost is 0.112 ms a call (5.4 ms a step; reconcile flags the 61.6 ms gap): #840's attribution to the swap was wrong, the 1.40 ms stays with the swap off (pre-pass 1.014 - 0.341, K/Q 0.974 - 0.254 against rand0.4 with the swap off).
- Balance core, swap on (off): unit costs in 0.210, pages 0.251, flag 2 at 0.389 (0.282), unit tables out 1.122 (1.009), imports in 1.123, outputs done 3.379 mean / 10.791 slowest chip, kernel life 3.529 / 10.913 (1.010). Row copy + sort 0.120 (0.016), plan_unit_tables 0.721 (0.716). 8 of 32 chips swap, 2.8 slots a chip mean, 11 max.
- Calls: the spec's x48 / x384; with #872's 50 calls a step and 7 sparse steps the swap is worth 32 ms a step, 0.23 s a clip.
- reconcile: clip 13.15 s = 0.1 + 1.4 + 7 x 1.414 + 1.35 + 0.35, residue 0.05 s; with the swap off the step would be 1445 ms and the clip 13.37 s.
- Switch: swap-off.diff (kernel-only, one line: `swappable = 0` in sparse_ring_balance.cpp); marks: marks.diff. Nothing lands.
- Cut D (compute on home rows while imports travel): ceiling 0.11 ms a call. Proposal: do not build it; the user decides, nothing is closed.
