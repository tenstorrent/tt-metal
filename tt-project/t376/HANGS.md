# t376 run376.sh hangs on blx01 (tt-buddy #317)

All jobs: box blx01 (g15blx01), owner FastH3 (smarton), script /var/tmp/fasth3/t376/run376.sh
(conv VAE conv3d blocking sweep, full 4x8 mesh). Each sat with no output for 300 s, was killed,
and the broker then ran a device reset + heavy fabric check. Start times are from the job logs (UTC).

| Start (UTC)         | Job | Sweep    | Last config launched |
|---------------------|-----|----------|----------------------|
| 2026-10-10 21:54:17 | 529 | s4res_x  | (128,64,5,2,8) |
| 2026-10-10 22:20:28 | 539 | s4res_x  | (128,64,5,2,8) |
| 2026-10-10 22:35:22 | 546 | s1up_x   | (128,64,5,2,8) |
| 2026-10-10 22:49:03 | 553 | s1up_x   | (128,64,5,2,8) |
| 2026-10-10 23:15:49 | 567 | s0res_x  | (128,64,5,2,8) |
| 2026-10-10 23:30:29 | 574 | s0res_x  | (128,64,5,2,8) |
| 2026-10-10 23:47:12 | 582 | s0up_x   | (128,64,5,2,8) |
| 2026-10-11 00:00:57 | 588 | s0up_x   | (128,64,5,2,8) |

Chips/tray: tt-buddy #317 reports one of these dropped chip 13; our logs do not say which job.

- Every hang is on the same config, (128,64,5,2,8), so the sweep re-hit one bad blocking each run
  instead of being stopped after the second hang.
- All 8 started before the 2026-10-10 17:08 PDT (00:08 UTC) stop rule; none came after it.
  Later t376 jobs (596, 599, 602, 605) ran on the fixed driver (drv376b.sh, commit db2bda32c16)
  and are not in the hang list.
- 2026-10-11 (#398): broker queue on blx01 has no FastH3 job queued or running.
  /var/tmp/fasth3/t376 was already deleted by #376's archive run (run 1463), so there was no
  run376.sh left to rename. The only copies are in git on ttp/t376-conv-vae-blocking-sweep-of-the-4x8-1080p
  (tt-project/t376/run376.sh, drv376b.sh); the track is closed (#384) and the script is retired.
