# Task 1342 notes (state; re-read only this after a compaction)

Run dir of this attempt: tt-project/state/runs/4887 (hand-off goes to its result.json). State at 09:40 PST 12-05.
Rules that bite: cap every output; no 1200; jobs only through t1342/blx04-submit.sh (chain1342.sh does it); CPU only
through harness/bin/fasth3-cpu; never write chat-run, chat-int, sulphur, served trees; times in PST; no_push.

## Live jobs
- CPU card clip: refchain1342.sh, detached under run 4849, rc tt-project/state/runs/4849/refchain1342.rc, out
  /home/smarton/fasth3/data/t1342/ref/ex4-s44-f22-card/ (pieces.log: one line a piece = one forward; pieces 1-3 took
  2322, 1701 and 2561 s under host load 90-150, the process gets about 1.1 cores). 8 forwards in pass 1, then the
  upscale, 3 forwards at full size (2.25 times the rows), then the decode to frames/NNNN.png. Pass 1 ends about
  12:30-13:30 PST, the card clip about 17:30-21:00 PST (ETA note sent 09:37 PST). It yields its fasth3-cpu place
  between pieces while /home/smarton/fasth3/data/t1342/cpu.want exists.
- Device chains (state files t1342/<name>.{log,state,ran}): name full (label full = every speed default off, plan card,
  optional cardfl), name srv (label srv = as served, plan card,stream4, optional cardfl). Jobs: 986 full.1 exit 7 (cold
  kernel builds), 988 srv.1 exit 7 (same), 993 full.2 exit 6 (learned upscaler raised at 7 latent frames; first error
  line and log tail in /home/smarton/fasth3/data/t1342/out/full/job993-tail.txt), 999 srv.2 exit 7 with srv-card KEPT
  (432 s, no warnings, text-only prompt ran, sigmas equal the reference's), 1005 full.3 queued 09:23 PST (detached
  chain1342-full3), 1009 srv.3 queued 09:35 PST (for srv-stream4). Task cap 12 jobs, 6 used.
  Driver fix: commit bb68635b105d (clip padded to 16 frames, 2 a chip, under the upscaler's keep mask; the device
  log of job 999 shows "learned latent upscale to 84x48: 18.449s"); rule file addition (4) of 09:26 PST.
- Relay more1342 (rc runs/4887/more1342.rc): started srv again, waits for both chains, then post1342.sh. Exit 0 whole
  and measured, 4 a plan not whole, 5 measure failed.
- Early measure first1342 (rc runs/4887/first1342.rc): waits for full-card.json (srv-card.json exists), then
  post1342.sh; ends early if the relay ends first. THE WAKE WAITS ON THIS.
- post1342.sh now runs the cross-decode (xdec1342.sh full-card inner) inside its one fasth3-cpu hold.

## Done
- Rule file /home/smarton/fasth3/private/blur-cardref/RULE-CARDREF.txt (read-only; additions of 08:52 and 09:26 PST).
- Measure check PASSED (post1342a, 09:35 PST): measure1342.py gives Console's fur row 1.32 1.33 1.43 1.43 2.45 2.66 2.23
  at frames 0 1 2 4 8 12 16 (perframe.py: 1.32 1.34 1.43 1.43 2.45 2.66 2.23), within 0.02.
- Rows so far (/home/smarton/fasth3/private/blur-cardref/table.txt, rows.jsonl, crops-fur-f8-f16-f21.jpg, clips/):
  console-lightx2v fur 8/16/21 = 2.45 / 2.23 / 1.40 (first 22 frames of its 121-frame clip, seed 44);
  dev-card-served fur 0 1 2 4 8 12 16 21 = 1.05 1.10 1.20 1.49 1.77 2.04 2.04 2.09; sharpened 3.02 at 8, 3.55 at 16,
  3.68 at 21; fur luma -6.0; flicker fur 0.826, sign 0.296, leaves 0.185; whole frame 1.08 at 8.
  srv-card json: render_s 431.72 (cold builds), step_s low-res 0.38-0.53, full size 0.30-0.40, refine sigmas
  [0.813, 0.618, 0.347, 0.0] (to compare with the CPU run's pass-2 sigmas when they exist).
- Scripts: measure1342.py, post1342.sh, xdec1342.py/.sh, more1342.sh, first1342.sh, chain1342.sh (cap 12),
  drive_t1342.py, run1342.sh, blx04-submit.sh (device-tag check removed, df2b9067156e).
- Device clips land in /home/smarton/fasth3/data/t1342/out/<label>/<label>-<token>.{yuv,json,lat.npy,p1.npy,up.npy}.

## Next
1. At the wake on first1342.rc: read table.txt (capped), each new clip's json warnings (capped), look at the crops
   sheet once; write the FIRST: note (coordinator, 08:56 PST): fur window BOX=100,330,320,240 MARGIN=16, frames
   8 / 16 / 21 of our 22-frame clip (seed 44 only; say so), raw export, the as-served row under the all-off row,
   Console's 2.39 / 2.45 / 2.31 (its 121-frame three-seed row at 8 / 24 / 120) beside its own 22-frame row, seconds
   per clip (step_s; render_s holds cold builds).
2. When pass 1 of the CPU run ends (p1 latents in the ref folder): compare them with full-card.p1.npy and
   srv-card.p1.npy (PCC, mean abs diff) as an early numeric check; note it.
3. ttp obligation progress o496 every 2 h (last 09:34 PST); ttp note every 30 min while a run is live.
4. When the CPU clip is whole (runs/4849/refchain1342.rc): post1342.sh, apply the rule, answer in result.json
   message, obligation receipt. cpu-served-grid only on an 'ours' reading. Hand-off: cells, no_push, CPU hours
   (sum of pieces.log seconds, 4 threads), what was not run, the missing-entry fix (device tag), the cap raise,
   run 4849's outside effects, my own stale .git/index.lock of 09:31 PST (removed 09:33 PST), follow-up: the tree
   raises instead of falling back to one pass under 9 latent frames.
