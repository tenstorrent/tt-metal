#897, fix of review #888's finding on #864 (H3 VAE decode joining): one chunk-count rule.

Code: branch ttp/t897-h3-vae-decode-join-the-decoded-chunks-th, head 3a8e260ebf231bce5ba218ca38f6a884b12820a4: #864's commit
(c95f144212e) and the fix (3a8e260ebf2, +6/-4 in models/tt_dit/models/vae/minimax_h3/vae_minimax_h3.py), rebased onto ltx-rt
006e48b30d3 at 19:18 PST 11-27. Before the rebase: d61da8794a2 on 1cdb067a3e4a (tag t897-pre-rebase-d61da8794a2); git range-diff
shows both patches unchanged. `MiniMaxH3VaeConfig.num_decode_chunks` gives the chunk count for a latent frame count; `_decode`
and `reserve_decode_output` both call it. Not pushed: re-review #898 lands it.

Device check on that head: one 6 s job on blx04 through the broker, as job 888 but on a snapshot of the new head.
- prep897.sh: the snapshot (/home/smarton/fasth3/data/t897/tree), CPU only, run once per head.
- run897.sh: the broker job (t864's driver test_t864_drive.py with T864_SECONDS=6). Output /home/smarton/fasth3/data/t897/out
  (results.jsonl, run.log, len6.ok).
- spec-e2e.txt: the job spec (timeout 240 s = job 925's about 161 s + 50%).
- chain897.sh: submits it with chain_job through t864/blx04-submit.sh; writes decode.verdict here, then runs finish897.sh.
- finish897.sh: checks the rows (11 decodes identical to the clip), writes RESULT.md, posts a note and a progress report.
Read the result: `cat decode.verdict RESULT.md; python3 ../t864/sum864.py /home/smarton/fasth3/data/t897/out/results.jsonl 6`.

Job 925 (18:40-18:43 PST 11-27, head d61da8794a2, output kept in /home/smarton/fasth3/data/t897/out.job925): the test passed
(1 passed in 149.63 s; 11 of 11 decodes identical to the clip, sha256 45780c18..., the same clip as job 888's; joining 0.012 s
new against 1.789 s base, median of 5, box load 51-60), but the job exited 7. Cause: run897.sh's own `timeout`, set from job
888's 112 s (budget 168 s), sent SIGTERM to python at 155 s, 1 s after pytest's summary, while python was exiting and closing
the 32-chip mesh (about 5 s in job 888). The run was slower than job 888 (pytest 150 s against 103 s) on a loaded box.
Did it leave the device unhealthy? Yes, in one respect: all 32 chips stayed at the busy AI clock (1350 MHz). PCI (32/32), the
ARC heartbeat and telemetry were healthy and no chip was off the bus. The broker's post-job gate does not release a box in that
state: it held the box 18:43:13-18:45:49 PST (2.6 min), ran one tt-smi -glx_reset and its fabric check, and released it
healthy (broker log /var/log/tt-device-broker/2026-11-28_020228_925.log, incident
/var/lib/tt-device-broker/health/incidents/20261128T024312Z_job_killed_none). No lasting damage; the next job (926, t875) ran
519 s and ended on its own time limit with progress kept.
Fix: the budget is 240 s and the wrapper's `timeout` sits 59 s past a normal end (it is the only limit that acts: the driver's
timeout mark is 10800 s, so pytest's --timeout never fired and is gone). A run that passed but was cut while exiting now exits
8 and stops the chain (job 925's exit 7 had the chain resubmit a job that would have ended at once on len6.ok and read as a
pass). The chain resubmits after exit 7 once only, since each such end costs the box a reset.
