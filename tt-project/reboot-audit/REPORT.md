# g15blx02 reboot audit (task #448, 2026-10-12 06:10 PDT)

## Verdict: not ours

None of the four reboots was a crash. Each one was a deliberate BMC chassis power cycle,
started with trays' `host-cycle start` to bring g15blx02 tray 1 (chips 0-7, UBB0) back onto
the PCIe bus. Trays started the first one. tt-buddy, standing in for trays (trays #475), started
the other three. Trays and tt-buddy already know: they ran the cycles and logged them.
FastH3 had nothing running on g15blx02 that touches the device. #416 and #421 only lost their
detached ssh-only drivers (and one model run, 1612) to the power cuts.

The root fault is the box's own hardware: tray 1 dropped off the bus 4 times in about 14 h
(BMC SEL FRB2 "Hang in POST" for UBB0_ASIC0-7 at 22:31Z, 07:40Z, 11:14Z and 12:11Z). The
drops came during live LTX service work. g15blx02-device is paused for FastH3, so we had no
jobs on it. The fault is older than this window: the SEL shows the same tray 1 FRB2 entries on
10-09 00:58 PDT (all 8 chips), 10-09 20:12 PDT (all 8), 10-09 21:26, 10-10 00:23 and 10-10
14:00 PDT, which matches the g15blx02 tray drops noted since 09-30.

## Per reboot (times PDT; host clock is UTC, PDT = UTC-7)

| Reboot (PDT) | Chip drop before it (BMC SEL / reports) | Last host evidence before the cut | What started it | What FastH3 was running on g15blx02 | Verdict |
|---|---|---|---|---|---|
| 10-11 15:39:50 (boot up 15:42) | 15:31 tray 1 chips 0-7 FRB2/Hang (SEL 4ea-4f1), during a live-LTX job (#402) | 15:39:12 `sudo tee /sys/bus/pci/rescan` from ~/trays; host-cycle dry run 20261011T223942Z-dry; journal stops 15:39:50 with no shutdown | trays host-cycle record 20261011T223950Z (the record was lost in the cycle, see tt-buddy run 933) | No FastH3 run alive (runs DB: none within 10 min before) | not ours |
| 10-12 01:03:49 (boot up 01:06) | 00:40 chip 7 (08:00.0) FRB2/Hang (SEL 4fe); broker held the device at 31/32 | 01:02:43 PCI rescan by tt-buddy run 933; host-cycle 20261012T080250Z-dry, then 20261012T080346Z ("drain: no running runs" at 01:03:49) | tt-buddy #333 (fallback for trays #475): "chip 7 tray1 off bus since 07:40Z; host-safe rungs failed (31/32)" | #421 run 1612 (worker session; its chain421 only does ssh to blx01) and the detached chain416a/chain421 drivers (ssh + sleep). No local device open | not ours |
| 10-12 04:42:17 (boot up 04:44) | 04:14 tray 1 chips 0-7 FRB2/Hang (SEL 504-50b) during LTX job 125; broker held at 24/32 | 04:40:48 PCI rescan by tt-buddy; host-cycle 20261012T114111Z-dry, then 20261012T114210Z | tt-buddy #334 (fallback for trays #475): "tray1 chips 0-7 off bus since 11:14Z; host-safe rungs failed (24/32)" | No FastH3 run alive; detached chain421 / chain416a drivers only (ssh to blx01) | not ours |
| 10-12 05:48:26 (boot up 05:51) | 05:11 chip 2 (03:00.0) FRB2/Hang (SEL 77c) | 05:47:12 PCI rescan by tt-buddy run 964; host-cycle 20261012T124749Z-dry passed; run 964: "Dry run passed. ... then the real power cycle"; BMC SEL 77e/77f power off 05:48:50, on 05:49:28 | tt-buddy #337 (fallback for trays) | #416 run 1664 had just ended (05:48:06); its chain416a driver had started 05:47:48 and was waiting on blx01's disk cap (ssh only). chain421 was between blx01 jobs (off-s3 job 957 done 05:45) | not ours |

Kernel logs show no panic, MCE, fatal AER, OOM kill or hung task in the minutes before any of
the four cuts. The last kernel lines each time are the bridge-window messages from the PCI
rescan, then nothing: the power was cut, the OS did not shut down (`last -x` lists the boots with no
shutdown record between them). Other items checked and ruled out:
- 10-11 22:45 PDT (boot -3) page allocation failure (order 8) was a python in cgroup
  `tt-fmax-cap.service`, 2 h 18 min before the next cycle, not ours and not fatal.
- 10-12 04:52 PDT AER non-fatal errors on 0000:88:00.0 (a Tenstorrent chip) happened after the
  04:44 boot, 56 min before the 05:48 cycle.
- #443's pytest opened the 32-chip driver outside the broker at 01:52 PDT (08:52Z). The next
  drop was 04:14 PDT, 2 h 22 min later, during LTX job 125. No link found, but that run still
  broke the rules (see memory 2026-10-12 01:55).

## Why the harness said "lost 3 times"

Only one FastH3 model run was actually cut short (run 1612, #421, at the 01:03 cycle). Each
cycle also killed the detached chain driver of #416 and #421 on g15blx02 (`ttp detach` dies
with the host), so each task woke without a done marker. The broker jobs on blx01 kept
running there; e.g. chain421 had finished off-s3 (job 957) at 05:45, before the 05:48 cycle.

## Rules for re-running #416 and #421

The cause is not ours, so no new limits on builds or memory are needed. To stop losing work to
the next tray 1 power cycle on g15blx02 (likely while tray 1 keeps dropping):
1. Run the chain drivers on blx01 itself (`ttp detach --remote g15blx01 ... ` under
   /var/tmp/fasth3, `"survives_reboot": true`), not on g15blx02. They only talk to blx01's broker.
2. On a wake after a g15blx02 reboot, check blx01's broker for the job first
   (`ssh g15blx01 tt-device-mcp status -j <id>`). Do not resubmit a job that ran or still runs.
3. Keep the existing rules: no local /dev/tenstorrent open on g15blx02 (no pytest, no ttnn mesh
   open, no PCC script there); all device work through blx01's broker.
4. The "it may be causing them" block on #416/#421 can be lifted: this audit found no link.

## Evidence (all read-only)
- `last -x reboot shutdown`; `journalctl --list-boots`.
- `sudo journalctl -b -4..-1 -k` (tail, and grep for panic/oom/mce/AER/hung).
- `sudo journalctl -b N _COMM=sudo | grep pci/rescan` (rescans at 22:39:12Z, 08:02:43Z,
  11:40:48Z, 12:47:12Z: one per cycle, all from ~/trays or ~/tt-buddy-work).
- `sudo ipmitool sel list` (FRB2 entries 4ea-4f1, 4fe, 504-50b, 77c; power off/on 77e/77f).
- ~/trays/tt-project/state/host-cycle/*/record.json and drive.log.
- ~/tt-buddy-work/tt-project/state/runs/933, 952, 964 (result.json, output.jsonl).
- FastH3 tt-project/state/project.db (runs, events), runs 1611/1612/1655/1658/1664,
  tt-project/state/t421/chain421.sh, tt-project/worktrees/t416/tt-project/t409/chain416a.sh.
- Not checked: process accounting (`lastcomm`) per pid; not needed once the cycles were
  attributed.
