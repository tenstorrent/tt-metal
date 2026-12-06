# Task 1342 notes (state; re-read only this after a compaction)

State at 13:10 PST 12-05, written by run 4926 (a deep wake for the spec's updates of 12:15 and 12:45 PST; it handed
off `waiting` for a deep wake). The next run's hand-off goes to ITS OWN $TTP_RUN_DIR/result.json.
Rules that bite: cap every output; no 1200; no device job is needed any more; CPU only through harness/bin/fasth3-cpu;
never write chat-run, chat-int, sulphur, served trees, other tasks' data; times in PST; no_push; a rule written first
is never rewritten (dated additions only).
numpy work: /home/smarton/fasth3/tt-metal/python_env/bin/python -I (system python3 has no numpy).
P = /home/smarton/fasth3/private/blur-cardref, REF = /home/smarton/fasth3/data/t1342/ref/ex4-s44-f22-card.

## Live jobs
- CPU card clip (cell cpu-card): refchain1342.sh, detached under run 4849, rc tt-project/state/runs/4849/refchain1342.rc
  (0 clip whole, 75 memory, other = a piece failed twice), out REF (pieces.log: one line a piece = one forward, 'rc 7'
  = more pieces to go; pieces 1-8 = pass 1 took 2322, 1701, 2561, 1741, 1441, 4923 (with a yield), 1580, 1521 s).
  Pass 1 and the upscale are done (p1-done.json, p2-up-video.npy, upscale.json, p2-sigmas.npy = 0.813, 0.618, 0.347,
  0 = the device's refine sigmas). Pass 2: forward 1 of 3 started 12:44 PST (full size, about 2.25 times the rows of a
  pass-1 forward: 3400-5700 s each), then the decode to frames/NNNN.png, p2-latent-video.npy, done.json. It yields its
  fasth3-cpu place between pieces while /home/smarton/fasth3/data/t1342/cpu.want exists (never leave that file behind).
- fin1342 (detached under run 4926, model-free; rc tt-project/state/runs/4926/fin1342.rc, log beside it; one line a
  stage in P/fin.status, stage A's exit code in P/fin.a): A = extras1342.sh on the device clips (it waits for the
  chain's current forward to end, about 13:40-14:20 PST), then one `CHEST:` note with the chest rows (no reading) and
  an obligation progress line; B = waits for refchain1342.rc; C = rc 0: post1342.sh (exports and measures cpu-card
  with the rest: rows.jsonl, table.txt, crops-fur-f8-f16-f21.jpg), then extras1342.sh again with cpu-card; another
  rc: the last 20 lines of run.log go to fin.status. It exits 0 either way.
  extras1342.sh writes in P: rows-chest.jsonl, table-chest.txt (head window and chest fur rows), console-3seeds.txt,
  table-console.txt (Console's 10 s clips, seeds 44 42 43, both windows, 8 / 24 / 120), crops-chest-f8-f16-f21.jpg,
  crops-chest-console-f8-f24-f120.jpg, look-head-f{8,21}-{console-cpu,cpu-alloff,served-stream4}.jpg, pulse.jsonl,
  table-pulse.txt, p2-compare.txt (upscaled and final latents CPU against the twins, the sigmas).
- Device chains: both done (jobs and rows under Done). Task cap 12 jobs, 6 used. Tree 1f60777b73a1, build e73131f2687c.

## Done by run 4926
- p1-compare.txt (12:42 PST): pass-1 latents, CPU card run against device all off PCC 0.9981 (per-channel 0.9962,
  mean abs difference 0.030); against as served 0.9959 (0.9919, 0.051); yardstick all off against as served 0.9958
  (0.9916, 0.049). So up to the end of pass 1 the CPU run and the all-off twin agree more closely than the two
  device twins do. No reading by the rule yet: that needs the decoded CPU clip and the crops.
- Scripts (commit 7f528cb3dd29): pulse1342.py (the first-22 pulse read, selftest ok), latcmp1342.py, chest1342.py,
  extras1342.sh, fin1342.sh.
- RULE-CARDREF.txt: dated addition of 13:05 PST, points (5) chest fur and (6) the pulse read with its yes / no /
  cannot-be-decided line, written before any chest or pulse row existed. Do not rewrite it.
- Ledger: the data folder is entry #7394 of blx04's change ledger (expires 2026-12-12).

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

## Next (the deep wake, when runs/4926/fin1342.rc exists)
1. Read P/fin.status (tail, capped). Stage C 'chain rc not 0': read its tail lines, name the first error, decide
   (a rerun of the failed piece resumes from the pieces on disk: refchain1342.sh).
2. Read table.txt (the cpu-card rows beside dev-card-alloff), table-chest.txt, table-console.txt, table-pulse.txt,
   p1-compare.txt and p2-compare.txt, each capped.
3. Look once (an AI look; no person's look is claimed) at look-head-f8-cpu-alloff.jpg, look-head-f21-cpu-alloff.jpg,
   look-head-f8-console-cpu.jpg, and at crops-chest-f8-f16-f21.jpg and crops-chest-console-f8-f24-f120.jpg: does the
   chest fur fill the chest window at each frame? If not, move the window with the subject for that clip (BOX=... env
   of measure1342.py rows / perframe.py, through fasth3-cpu) and say so in the row.
4. Apply RULE-CARDREF.txt on the head window: cpu-card within 0.3 of dev-card-alloff at frames 8, 16 and 21 and no
   single strands in its crop = model's own; more than 0.3 above at frame 8 or 21 with strands the twin lacks = ours,
   then name the first differing stage (p1-compare, p2-compare, dev-alloff-latents-ref-vae say where) and start
   cpu-served-grid (about 3.5 h, coordinator 07:25 PST: only on 'ours'); else mixed with the rows.
5. Pulse line by the rule file's point (6), on the card clip's lossless rows: yes / no / cannot be decided; say that
   22 frames hold 3 latent-frame starts (5, 9, 13) and what the check clips show (R22 beside Rrule).
6. Answer in result.json `message` (plain words for the chat, no AI tag): the reading; the table (clip, settings,
   head-window row frame by frame raw and sharpened, flicker, luma) with Console's row, BOX and MARGIN named; the
   chest-fur rows beside it and Console's three-seed rows on both windows; the pulse rows and line; the crops sheet
   paths; the card's settings beside ours (RULE-CARDREF.txt, first 40 lines); CPU hours (sum of pieces.log seconds
   at 4 threads); what was not run (cpu-served-grid unless 'ours'; the workflow's quantized files, RTX Video Super
   Resolution and film grain; the workflow file's 0.3 MP first pass; one seed, 22 frames).
   `ttp obligation receipt o496 "<evidence>"`. no_push.
7. Hand-off must also name: cells (cpu-card, cpu-served-grid, dev-card-alloff, dev-card-served, dev-stream4), the
   missing-entry fix (device-tag check, df2b9067156e), the cap raise 4 to 12 (6 used), run 4849 ending without a
   hand-off, my stale .git/index.lock of 09:31 PST (removed 09:33 PST), ledger entry #7394, and the follow-up: the
   tree's learned upscaler raises instead of falling back to one pass under 9 latent frames (job 993).
8. ttp obligation progress o496 every 2 h (last 13:05 PST by run 4926; fin1342 records one after stage A).

## Run 4952 (16:53-17:25 PST 12-05): the reading, final
- fin1342 rc 0; the CPU card clip is whole (pieces.log: 11 pieces, 32,678 s = 9.1 h on 4 threads, 07:46-16:51 PST).
- Reading by RULE-CARDREF.txt: MODEL'S OWN. Head window, frames 8 / 16 / 21: cpu-card 1.63 / 1.99 / 2.02, dev-card-alloff
  1.69 / 2.17 / 2.23 (the card is 0.06 / 0.18 / 0.21 under the twin, within 0.3); AI look at look-head-f8/f21-cpu-alloff.jpg
  and crops-chest-f8-f16-f21.jpg: no single strands on either, the two look alike; Console shows tufts. Final latents PCC
  0.9964 (p2-compare.txt). cpu-served-grid not run (coordinator 07:25 PST: only on 'ours').
- Chest window: the fur fills it at every frame on every arm and on Console's three clips (look); no window moved.
- RULE-CARDPULSE.txt written 16:55 PST (header says 17:00) before any pulse number was read, sha256 e055c8443f33...;
  table-cardpulse.txt (cardpulse1342.py): the model's own on both windows (sign text card 1.54, twin 1.59, twin-rv 1.52;
  leaves 1.75 / 1.94 / 1.86). ROWS note sent 17:08 PST.
- Not started: the folded follow-up of task 1360 (decode-side filter test) - budget; it is a followups entry.
- Leads handed on as follow-ups: the tree's start-frame conditioning (picture in the prompt too) reads 0.3-0.4 under the
  card's text-only prompt on the head window and far lower on the chest window (one seed, 22 frames); the upscaler raise
  under 9 latent frames (job 993).
