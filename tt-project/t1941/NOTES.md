# Task 1941: remove task 1936's files on om-f3-gbh02 (done 16:43 PST 2026-12-15)

State: finished. Nothing is left to do.

## What ran
- Route check at 16:35 PST: rc 0.
- Read-only listings: `ls1941.sh` -> `ls-before.txt` (16:38 PST), `ls2-1941.sh` -> `ls2-before.txt` (16:40 PST, from cwd=/).
- `rm1941.sh dry` -> `rm-dry.txt` (16:43 PST): every gate passed, nothing removed.
- `rm1941.sh` under `ttp lock om-f3-gbh02` -> `removed.log` (16:43:21-16:43:31 PST): the removal and the listing after it.

## Removed in /mnt/sulphur/fasth3 (5,459,088 KiB = 5.2 GiB freed, df before and after)
- in/drive_flash1936.py (24 KiB), in/t1936 (6 files, 868 KiB), in/t1936.new (empty staging folder)
- tasks/t1936.env, t1936b.env, t1936so.env, t1936soa.env, t1936soh.env, t1936sov.env (4 KiB each)
- out/t1936 (103 files, 5,455,968 KiB); out/t1936so, soa, soh, sov never existed on this box
- our ErosMax leaf cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln (name read from out/t1936/rows.jsonl first):
  531 link names deleted with `find -xdev -type l -delete`, then its two empty folders; no real file was inside, no target was read or touched
- t1936/LEAF-LINKED (the leaf's marker) and its folder, cache/t1936-aside (empty)

## Left, and why
- jobs/t1936* (9 job-log folders, about 0.8 MB): the lane's job history, kept like those of other tasks (p1, p2, t1713pada1);
  submit.state still names the last tag t1936ic3. Not in ledger entry 10846.
- ROUTE, ROUTE.before-t1936, bin/hold-health.sh: ledger entry 10851 stays open as the serving project wanted. ROUTE was not read.
- The lane's other cache leaves, tree, build, venv, models and everything of other tasks.
- Local copies on the project host (task 1936's data folder, sheet, em4 folder): untouched.

## Checks before the removal
- Broker: no FastH3 job running or waiting (lane's last job 860 completed); job.lock free; no process named or sat in a t1936 item
  (args of all users; open files and cwd for our user `ubuntu`; other users' open files cannot be read without sudo).
- No env or driver of another task named the leaf. Every item: no mount inside, no special file, no link except in the leaf.
- The serving worker ran a job on the device meanwhile (broker job 863): the removal was file-only, nice 19, idle I/O class, about 10 s.

## Records
- Ledger entry 10846 closed (16:44 PST) with the listing as evidence; 10851 open.
- Note to sulphur on thread 23d74495720e8d0a: id 0015792f82715373.
