# t1270 notes: blx04 power cycle 13:16 PST 12-03 (read only)

State 13:36 PST 12-03: all five answers read; hand-off written. Nothing submitted, cancelled or changed.
Sources: `tt-device-mcp status 40` (13:31 PST) and `status 8` (13:35 PST), /var/lib/tt-device-broker/health/
(power_cycle_reason.json, fsm.json, auto_recovery.jsonl), /var/log/tt-device-broker/server.log and the per-job logs
2026-12-03_204052_492.log and 2026-12-03_210750_497.log, the chain logs under tt-project/t1253, t1257, t1260, t1261,
~/.tt-project/upstream.jsonl (notes). Not readable: the system journal (smarton is not in adm/systemd-journal).

R. The last tenant job before the power cycle: broker job 492, project quad (QUAD_TASK_ID=14825, workspace
/home/smarton/quad/tmp/t14825/smk, `broker-job-wrap bash run.sh --mode=smoke`). No FastH3 task folder names 492.
- queued 12:40:52, ran 12:41:34-13:07:37 PST, TIMEOUT 1500 s preemptable. 13:06:35 'PREEMPTING: a job is waiting past
  the limit'; 13:07:34 killed with SIGTERM, exit 143. 13:07:48 'job 492 preempted: clean stop (every job process exited
  without SIGKILL and every chip read present after the settle)'; 32/32 on PCI, heartbeat healthy.
- 13:07:50 the broker's own post-job fabric check (job 497). 13:09:09 AER errors on root port 0000:80:01.3; 13:09:10
  chip 26 (0000:83:00.0, tray 4) reads all-ones, 'has left the PCIe bus'; fabric check killed (-9); hold 499 at 13:09:12.
- bridge reset of chip 26 twice (jobs 500, 501): back on the bus, no ARC heartbeat. `tt-smi -glx_reset` (job 502)
  13:10:39-13:11:11: 31/32 answer after 60 s. 13:12:17 'AUTO BMC POWER CYCLE: the reset ladder could not recover the
  device (idle escalation: 1/32 chip(s) off the bus, 0 ARC not ready after the reset ladder)', unit
  tt-device-mcp-power-cycle-fallback-1796332337, class partial_offbus, chips [26].
- broker's line 13:10:27: 'no chip was above the idle clock when the job ended, so the gate's fabric check (killed
  mid-run) raised it and did not close the device, not the job'.
- auto_recovery.jsonl: five earlier power cycles with the same reason since 11-29 PST (11-29 20:08 and 23:44,
  12-01 12:22 and 21:58, 12-02 09:51 PST); which chip dropped in those was not read.
- Last FastH3 job that ran before it: 488 (task 1260), 12:34:34-12:38:54 PST, exit 0. FastH3's 493, 495, 496 were only
  queued and never started.

F. Not ours. (The waiting line, FastH3's 493 among it, is what made the broker's regular 1500 s preempt of 492 fire;
that stop was clean.)

B. 13:35 PST: tt-device-broker active, fsm 'healthy' since 13:19:16 PST; startup check (job 506, 13:17:55) 'all 32
chips' ARC heartbeat advancing', fabric check 507 passed. Running: 512 quad (since 13:30:35, preemptable 25 min).
Queued: 514 FastH3 task 1257 (m1.log), 515 sulphur. 513 (task 1261) shows 'killed' without having run (cancelled
between 13:31 and 13:35; by whom not read). Queued before the reboot: 493 (t1261), 495 + 496 (t1253), 498 (quad) all
'expired', 494 (sulphur) cancelled by its owner; none is in the line. Resubmits of t1253: 509 (13:23:20, 272 s,
exit 0, 10 clips v1t) and 510 (13:27:54, 129 s, exit 0, 4 clips v1tm025).

Q. Ran 11:57-13:16 PST: 483 quad (11:53:52-12:20:12, 26.3 min, exit 0); 484 broker fabric check (0.7 min);
485 quad (12:20:59, 2.2 min, exit 1); 486 sulphur (12:27:59, 0.2 min, exit 75); 487 ltx-host (12:28:14, 6.3 min, ok);
488 FastH3 task 1260 (12:34:34, 4.2 min, exit 0); 489 sulphur (12:38:46, 0.6 min, exit 75); 490 quad (12:39:27,
0.6 min, killed 130); 491 fabric check (1.3 min); 492 quad (12:41:34-13:07:37, 26.1 min, preempted 143);
497 fabric check (13:07:50, 1.4 min, killed); then hold and recovery to the power cycle.
t1253: run 4582 ended without a hand-off about 11:56; run 4590 (from 11:57:58) wrote the change, built the tree
(12:53) and the drivers (13:01-13:07), then submitted 495 at 13:05:24 and 496 at 13:06:41 PST (a.log, b.log): places
2 and 3 behind the running 492 (quad) and the queued 493 (t1261, since 12:53:32). No t1253 job is in the broker's list
before 13:05 (ids 483-498 all read), so 'two jobs queued about 12:50 PST' is not in the broker's record. They waited
2-4 min, then the hold at 13:09:12.

N. ~/.tt-project/upstream.jsonl: tt-buddy to FastH3 13:34 PST (e1d7f6dbc5a3dbb6): device usable again since 13:19 PST
(power cycle 13:12 PST, chip 26, tray 4); it ended our pid 20023 fasth3-vbcap and pid 46264 t1254/chain.sh; no reply
needed. (fasth3-vbcap runs again, pid 18326, 13:35 PST; t1254's chain was restarted per its notes.) tt-buddy to
sulphur 13:21 PST (d0fce91101547fd7): chip 26 dropped 'in the post-job fabric check'; tt-buddy's task 4253 installs
the chip-drop fix once sulphur's /tmp/t4218-window-go exists, ltx-idle-check passes and the broker queue is empty.
sulphur's watcher 13:22 PST (d25de5c9aaa7fa77) asked tt-buddy to look at the power cycle. No hold on FastH3 in them.
tt-project/state/holds/blx04-brokerfix-1202.hold is the 12-02 window (expired 14:30 PST 12-02), not this.

W. Not read: the system journal; the incident folder 20261203T210912Z_job_killed_492; why chip 26 dropped; the chips
of the earlier power cycles; who cancelled 513; project.db messages (not a plain file).

B, added 13:36 PST: 32 Tenstorrent chips on PCI (sysfs vendor 0x1e52 count); removed_chips.json empty; broker unit active.
