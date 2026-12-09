# Putting the stop path into a job body of your own (task 1658)

Why: a job body must close the device before it exits, also when it is stopped. The old bodies have
`trap 'true' TERM HUP INT` and `timeout -k` around the driver: a stop can SIGKILL the driver with the device open.
The stop path (commit 610bb9728a6a, after t1598/job1598.sh): the body writes a stop file, the driver sees it between
steps and ends through its fixture; SIGTERM follows 4 s later only if needed, SIGUSR1 (a stack dump) at 8 s, never SIGKILL.

Apply it between your jobs, never under a running one:
1. Body. Easiest: copy the ported body you started from again (t1593/job1593.sh for a lane's own pair; t1597, t1591,
   t1612, t1637 are ported too) and put your task's changes back. Or port yours in place:
   `python3 tt-project/t1658/port1658.py <1597|1591|1612|1637> <your body> <out> [<your job number>]` with the number
   of the body yours was copied from (1612 fits the lane/job<N>.sh bodies: every anchor found in job1603.sh, job1622.sh,
   job1644.sh, job1660.sh and job1661.sh); it writes `<out>` only when every anchor was found and names the ones it
   missed (job1652.sh and job1653.sh have another shape: copy the loop by hand).
   The loop itself: from `ms()` to the driver's `wait` in t1593/job1593.sh (it exports T1205_STOP_FILE).
2. Driver: `patch <your driver> < tt-project/t1658/driver.diff` (the diff of t1593/drive_flash1593.py in 610bb9728a6a:
   the gate before the device opens, the stop check between steps, the lines `T1205 gate` and `T1205 body ends`).
3. Dry check, CPU only, about 4 minutes, no device and no lane host:
   `DRY_BODY=<your body> tt-project/harness/bin/fasth3-cpu bash tt-project/t1649/dry1649.sh <the number above>`
   must end `DRY: <n> all ok` (7 cases).
4. Stage the new pair on the lane under a temporary name, then `mv`, under the lane's lock and with no job running
   (a body holds `job.lock`). The first normal job's flash.log must show `T1205 gate: no stop, the device opens next`,
   `T1205 body ends: the fixture closes the device` and `1 passed`.
The lanes' staged copies of job1612.sh, job1637.sh and their drivers are still the old ones: restage them before use.
A body may keep its own names for the same loop (task 1663: T1663_STOP_FILE, `T1663 gate`, `T1663 body ends`).
