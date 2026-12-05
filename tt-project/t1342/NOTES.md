# Task 1342 notes (state; re-read only this after a compaction)

State at 11:35 PST 12-05, written by run 4908 (a standard wake; it handed off `waiting` for a deep wake). The next
run's hand-off goes to ITS OWN $TTP_RUN_DIR/result.json.
Rules that bite: cap every output; no 1200; jobs only through t1342/blx04-submit.sh (chain1342.sh does it); CPU only
through harness/bin/fasth3-cpu; never write chat-run, chat-int, sulphur, served trees; times in PST; no_push.
numpy work: /home/smarton/fasth3/tt-metal/python_env/bin/python -I (system python3 has no numpy).

## Live jobs
- CPU card clip (cell cpu-card): refchain1342.sh, detached under run 4849, rc tt-project/state/runs/4849/refchain1342.rc
  (0 clip whole, 75 memory, other = a piece failed twice), out /home/smarton/fasth3/data/t1342/ref/ex4-s44-f22-card/
  (pieces.log: one line a piece = one forward; pieces 1-5 took 2322, 1701, 2561, 1741, 1441 s; piece 6 started
  11:20 PST after the chain gave its place to post1342 from 10:29 to 11:20 PST). 8 forwards in pass 1, the upscale,
  3 forwards at full size (2.25 times the rows), the decode to frames/NNNN.png. Pass 1 ends about 13:00-13:30 PST,
  the clip about 17:00-18:30 PST, 21:00 PST at worst. It yields its fasth3-cpu place between pieces while
  /home/smarton/fasth3/data/t1342/cpu.want exists (never leave that file behind).
- p1cmp1342 (detached under run 4908, rc tt-project/state/runs/4908/p1cmp1342.rc, model-free): waits for
  p1-done.json, then writes /home/smarton/fasth3/private/blur-cardref/p1-compare.txt (p1cmp1342.py: the CPU pass-1
  latents against full-card.p1.npy and srv-card.p1.npy, PCC, per-channel PCC, mean abs difference, PCC by latent
  frame) and sends one P1: note with the numbers, no reading. Yardstick: device all off against as served PCC 0.9958,
  mean abs difference 0.049, std 1.04. Layout used and checked (start-noise PCC 0.088 at sigma 0.923, as expected;
  other orders 0.003): device rows.reshape(F, H/2, W/2, C, 2, 2).transpose(3, 0, 1, 4, 2, 5) = ComfyUI's (C, F, H, W).
- Device chains: both done. Jobs: 986 full.1 exit 7 (cold kernel builds), 988 srv.1 exit 7 (same), 993 full.2 exit 6
  (learned upscaler raised at 7 latent frames; first error line and tail in
  /home/smarton/fasth3/data/t1342/out/full/job993-tail.txt), 999 srv.2 exit 7 with srv-card kept, 1005 full.3 done
  rc 0 at 10:10 PST, 1009 srv.3 done rc 0 at 10:25 PST. Task cap 12 jobs, 6 used. Tree 1f60777b73a1, build
  e73131f2687c. Driver fix bb68635b105d (clip padded to 16 frames under the upscaler's keep mask).

## Done
- Rule file /home/smarton/fasth3/private/blur-cardref/RULE-CARDREF.txt (read-only; additions of 08:52 and 09:26 PST).
- Measure check passed (09:35 PST): measure1342.py gives Console's fur row within 0.02 of the chat's perframe.py.
- FIRST: note sent 11:23 PST (run 4908's progress.md, line 1); ttp obligation progress o496 at 11:25 PST.
- Device rows are final: /home/smarton/fasth3/private/blur-cardref/table.txt (27 lines), rows.jsonl,
  crops-fur-f8-f16-f21.jpg (5120x1506, NOT yet looked at), clips/. Fur row, raw, frames 0 1 2 4 8 12 16 21:
  console-lightx2v            1.32 1.33 1.43 1.43 2.45 2.66 2.23 1.40 (first 22 frames of its 121-frame clip; its
                              10 s three-seed row at 8 / 24 / 120 is 2.39 / 2.45 / 2.31; flicker fur 1.351)
  dev-card-alloff             1.07 1.05 1.33 1.55 1.69 2.12 2.17 2.23 (+sharp 2.90 at 8, 3.98 at 21; flicker fur 0.803,
                              sign 0.235, leaves 0.141; fur luma -4.7)
  dev-card-served             1.05 1.10 1.20 1.49 1.77 2.04 2.04 2.09 (+sharp 3.02, 3.68; flicker 0.826, 0.296, 0.185;
                              fur luma -6.0)
  dev-stream4                 0.80 0.80 0.84 0.89 0.93 1.15 1.16 1.17 (+sharp 1.48, 1.97; flicker 1.429, 0.36, 0.293)
  dev-cardfl-alloff           1.04 1.03 1.17 1.47 1.65 1.84 1.86 1.88 (flicker 0.663, 0.253, 0.132)
  dev-cardfl-served           1.01 0.96 1.05 1.26 1.43 1.61 1.64 1.63 (flicker 0.817, 0.289, 0.191)
  dev-alloff-latents-ref-vae  1.12 1.09 1.38 1.59 1.73 2.23 2.25 2.31 (the all-off latents through the reference VAE)
  Plans: card = the card's workflow (text-only prompt, picture as VAE keyframe, 8 + upscale + 3, LCM); cardfl = the
  same with the tree's own start-frame request (picture in the prompt too); stream4 = one pass, 4 Euler.
- Seconds (json step_s; render_s holds cold builds): whole request 9.7 s all off (full-cardfl), 7.6 s as served
  (srv-cardfl); steady forwards small / full size 0.45 / 0.40-0.51 s all off, 0.36 / 0.29-0.38 s as served; 0.27 s
  a forward on the 4-step grid. All json `warnings` empty. Device refine sigmas [0.813, 0.618, 0.347, 0.0].
- Rows only, no verdict yet: serving's switches move the two-pass clip by at most 0.14; one pass of 4 sits about 0.5
  under the like-for-like two-pass clip and 0.8-0.9 under the card's; the tree's VAE decode costs under 0.1.
- Scripts: measure1342.py, post1342.sh (about 50 min under load: cross-decode), xdec1342.py/.sh, p1cmp1342.py/.sh,
  more1342.sh, first1342.sh, chain1342.sh (cap 12), drive_t1342.py, run1342.sh, blx04-submit.sh (device-tag check
  removed, df2b9067156e), ref1342.sh/.py, refchain1342.sh.
- Device clips: /home/smarton/fasth3/data/t1342/out/<label>/<label>-<plan>.{yuv,json,lat.npy,p1.npy,up.npy,kf.npy}.

## Next (the deep wake, when runs/4849/refchain1342.rc exists)
1. rc 0: start post1342.sh detached (it exports and measures cpu-card with the rest; if it would take over 5 min in
   the session, hand off waiting on its rc at deep tier). rc not 0: tail run.log (capped), first error line, decide.
2. Read p1-compare.txt; compare the final latents and the pass-2 sigmas CPU against device ([0.813, 0.618, 0.347, 0.0]).
3. Look at the crops sheet once (an AI look; no person's look is claimed).
4. Apply RULE-CARDREF.txt: cpu-card within 0.3 of the device twin with the same settings (dev-card-alloff; the served
   row beside it) at every measured frame and no single strands = model's own; more than 0.3 above at frame 8 or the
   last frame with strands the twin lacks = ours, then name the first differing stage; else mixed with the rows.
   cpu-served-grid (about 3.5 h) only on an 'ours' reading (coordinator, 07:25 PST); otherwise say it was skipped.
5. Answer in result.json `message` (plain words for the chat): the reading; the table with Console's row, BOX and
   MARGIN named; the crops sheet path; the card's settings beside ours; CPU hours (sum of pieces.log seconds, 4
   threads); what was not run. `ttp obligation receipt o496 "<evidence>"`. no_push.
6. Hand-off must also name: cells (cpu-card, cpu-served-grid, dev-card-alloff, dev-card-served, dev-stream4), the
   missing-entry fix (device-tag check, df2b9067156e), the cap raise 4 to 12 (6 used), run 4849 ending without a
   hand-off, my stale .git/index.lock of 09:31 PST (removed 09:33 PST), the data folder in blx04's change ledger
   (check `ttp machines change` first), and the follow-up: the tree's learned upscaler raises instead of falling
   back to one pass under 9 latent frames (job 993).
7. ttp obligation progress o496 every 2 h (last 11:25 PST) while the task is live.
