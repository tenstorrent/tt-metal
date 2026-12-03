# task #1205 notes (LightX2V first+last-frame job: uneven cadence / held frames)

Times PST. Output folder: /home/smarton/fasth3/private/lx-fl-pops/repro/ (RULE.txt, pops.py, holds.py, hostdec.py, read1205.sh,
REPORT-0030.txt, meas/, clips/, look/). Device data: /home/smarton/fasth3/data/t1205/out/<label>/ (blx04 ledger entry 7126).
Drivers (tracked, branch fasth3-opt): tt-project/t1205/{drive_t1205.py,run1205.sh,chain1205.sh,runm1205.sh,drive_main1205.py,blx04-submit.sh}.
Main's tree built by this task: tt-project/worktrees/t1205-main (ef845e9eb28a).

## Findings so far (12-03 00:45)
- The defect is one held frame in four (frame n repeats n-1 at n mod 4 = 3), mostly inside the first 100 frames; the "pops" are the scene's beats.
- H = ltx-rt head 51a4e808fa4c, served env, cold load, exact job (blx04 job 366): lossless R 0.29, 12 held frames; served-recipe export R 0.18.
  Reproduced on blx04. No brightness flash, no pop.
- The hold is in the DiT's latents: the authors' VAE on CPU gives the same per-frame change as the device decode (hostdec.py).
- Not from our branch, not LightX2V-only: task #1160's same-noise 10 s 1344x768 start-frame clips, lossless: main LightX2V 10 holds,
  main HyperFlow 15, ltx-rt LightX2V 20, ltx-rt HyperFlow 14. The 5 s clips at 1344x768 (same trees): 1 and 0. 448x256 5 s clips
  (device and the authors' code on CPU): none. So the fault comes with the 10 s length (meas/size-length-holds.txt).
- Expected case 3b (main shows it too): smallest serving-side remedy with a pair.

## Device jobs (blx04 broker; 12 jobs / 120 box-minutes allowed)
- 366 H done (277 s). out/lxh/
- 370 M (main ef845e9eb28a, exact job e + start-frame a + cross-decode of H's rows): chain `chainm`, out/mlx/
- 373 S (served commit 9cf21b09f31b): chain `chains`, out/lxhs/
- 376 b (head as served + MINIMAX_H3_AGMM_MODE=balanced): chain `chainb`, out/lxb/
- chain `chainv` (label lxhv, remedy candidates in one load: f8, lcm, v30, v90, s45, n124): submits when the task has under 3 jobs
  queued (retries every ~105 s, 30 tries from 00:37). out/lxhv/. Check tt-project/t1205/v.log.
- Wait checks: ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/4409/chain{m,s,b,v}.rc

## Reading a clip
fasth3-cpu bash /home/smarton/fasth3/private/lx-fl-pops/repro/read1205.sh IN.yuv NAME  -> clips/NAME.mp4, .diff.mp4, look/, meas/NAME.txt
python -I holds.py CLIP...  (from the repro folder; python_env/bin/python)

## Next
1. Read M (job 370): holds/pops on lossless and export; R <= 0.33 means main shows it on the exact job (3b).
2. Read S, b, v clips; pick the smallest remedy meeting RULE.txt "clean"; build the labelled pair (H e clip left, remedy right).
3. PROPOSAL.txt (or fix), TABLE.txt, note --reply 66fba9e8d523c0ac to sulphur, one notify, touch /home/smarton/fasth3/private/urgent-2698-answered.
4. Owed: dated addenda to RULE.txt (23:44 header time; holds.py is a reading aid) and REPORT-0030.txt (H shows the cadence).
