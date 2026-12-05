# Task 1342 notes (state; re-read only this after a compaction)

Run dir of this attempt: tt-project/state/runs/4887 (hand-off goes to its result.json). State at 09:30 PST 12-05.
Rules that bite: cap every output; no 1200; jobs only through t1342/blx04-submit.sh (chain1342.sh does it); CPU only
through harness/bin/fasth3-cpu; never write chat-run, chat-int, sulphur, served trees; times in PST; no_push.

## Live jobs
- CPU card clip: refchain1342.sh, detached under run 4849, rc tt-project/state/runs/4849/refchain1342.rc, out
  /home/smarton/fasth3/data/t1342/ref/ex4-s44-f22-card/ (pieces.log: one line a piece; about 28 min a forward in
  pass 1, 8 forwards, then upscale, 3 forwards at full size, decode to frames/NNNN.png). Card clip about 15:30-17:00 PST.
  It yields its fasth3-cpu place between pieces while /home/smarton/fasth3/data/t1342/cpu.want exists.
- Device chains (state files t1342/<name>.{log,state,ran}): name full (label full = every speed default off, plan card,
  optional cardfl), name srv (label srv = as served, plan card,stream4, optional cardfl). Jobs so far: 986 full.1 exit 7
  (cold kernel builds), 988 srv.1 exit 7 (same), 993 full.2 exit 6 (learned upscaler raised at 7 latent frames:
  "One of the padding values 2 or 2 exceeds the shape of the input tensor in that dim 1"), 999 srv.2 queued 09:12 PST.
  Fix: commit bb68635b105d, drive_t1342.py pads the clip to 16 frames (2 a chip) under the module's keep mask;
  rule file addition (4) of 09:26 PST. Full chain restarted 09:22 PST as detached chain1342-full3 (6 jobs at most;
  task cap 12 over both labels, 4 used).
- Relay more1342 (rc runs/4887/more1342.rc): waits for chain1342-srv.rc, then starts both chains again where a plan is
  not whole (a live chain of the same name is waited for, never doubled), then xdec1342.sh full-card (the all-off
  twin's latents through the reference VAE on CPU), then post1342.sh. Exit 0 whole and measured, 4 a plan not whole,
  5 measure failed.
- post1342a (rc runs/4887/post1342a.rc, log post1342a.log): post1342.sh with Console's clip alone, to check that
  measure1342.py gives perframe.py's Console fur row 1.32 1.34 1.43 1.43 2.45 2.66 2.23 (frames 0 1 2 4 8 12 16) within
  0.02. Waits for the fasth3-cpu place. NOT YET CONFIRMED: read the log's last lines.

## Done
- Rule file /home/smarton/fasth3/private/blur-cardref/RULE-CARDREF.txt (read-only; additions of 08:52 and 09:26 PST).
- Scripts: measure1342.py (export, export-png, rows, look, table), post1342.sh (writes
  /home/smarton/fasth3/private/blur-cardref/{clips/,rows.jsonl,table.txt,crops-fur-f8-f16-f21.jpg}), xdec1342.py/.sh,
  more1342.sh, chain1342.sh (cap 12), drive_t1342.py, run1342.sh, blx04-submit.sh (device-tag check removed, df2b9067156e).
- Device clips land in /home/smarton/fasth3/data/t1342/out/<label>/<label>-<token>.{yuv,json,lat.npy,p1.npy,up.npy}.

## Next
1. Read runs/4887/post1342a.log (capped): Console row check. If it fails, fix measure1342.py before any row is used.
2. When a twin clip exists: read its json's warnings and upscaler_frames (capped); post1342.sh (the relay runs it).
3. FIRST: note (coordinator, 08:56 PST) once the twins' rows are in, before the CPU clip ends: fur window
   BOX=100,330,320,240 MARGIN=16, frames 8 / 16 / 21 of our 22-frame clip (seed 44 only), raw export, the as-served
   row under the all-off row, Console's 2.39 / 2.45 / 2.31 (its 121-frame three-seed row) beside its own 22-frame row,
   seconds per clip.
4. ttp obligation progress o496 every 2 h (last 09:10 PST); ttp note every 30 min while a run is live.
5. When the CPU clip is whole: post1342.sh again, apply the rule, answer in result.json message, obligation receipt.
   cpu-served-grid only on an 'ours' reading. Hand-off: cells, no_push, CPU hours, what was not run, the
   missing-entry fix (device tag), the cap raise, run 4849's outside effects, follow-up: the tree raises instead of
   falling back to one pass under 9 latent frames.
