# t1039: LCM sampler (order msg 1829, obligation o302, due 2026-11-30 10:00 PST)

Times in PST. Branch `ttp/t1039-lcm-sampler-for-10eros-max-v1-turbo-and-`.

## Done
- Step 1, comfy-check: **yes**. `/home/smarton/fasth3/private/lcm-sampler/LCM.txt` (cites at ComfyUI 77a66bf3), host test
  `test_lcm_step_matches_comfy_sample_lcm` (bit-equal to a typed-out `sample_lcm`).
- Rule written first: `tt-project/t1039/RULES.txt` (commit 3b6f34716e6; never rewrite it).
- Code commit 1: `8c6b0079adf1` "LCM sampler behind MINIMAX_H3_SAMPLER, Euler by default" (table `policy.SAMPLER_LCM_DEFAULT`
  empty). Host suite `harness/checks/h3-host-tests.sh`: 269 passed, 1 skipped. New tests fail on the base (4 failed) and
  pass on the head (8 passed). Committed with `SKIP=check-models-do-not-import-tests` (hook fails on
  `models/tt_dit/tools/diffvae_bench.py:756`, a line already on origin/ltx-rt).
- Job scripts: commit 516369a3650 (`tt-project/t1039/`: drive_t1039.py, run1039.sh, chain1039.sh, blx04-submit.sh,
  wait1039.sh, post1039.py, cases.json).

## Running (all detached from run folder `tt-project/state/runs/3771`; logs and rc files there)
- `chain1039` (02:21 PST; rc `chain1039.rc`). Labels in order: `v1t` (32 clips: 8 forwards seeds 42-44 x cases 1-4 x
  Euler/LCM, then 6 forwards seed 42), `mystic` (24 clips: 8 and 6 forwards seed 42 both arms, then Euler seeds 43-44 at
  8 forwards for Mystic's own S and L), `v1tsol` (LCM with the tree's Sol default, 16 clips), `mysticsol` (LCM with
  serving's Sol settings, 6 forwards, 4 clips). First job: blx04 job 590. Each job 600 s, preemptable, resumes from
  the clips on disk. Chain files: `tt-project/t1039/chain1039.{state,log,results,labels,done}`. Raw output:
  `/home/smarton/fasth3/data/t1039/out/8c6b0079adf1-<label>/`. After each job: `post1039.py numbers` (clips to
  `/home/smarton/fasth3/private/lcm-sampler/`, floor.jsonl, times.json) and a `result:` note.
- `early1039` (02:45 PST): `early1039.sh 8c6b0079adf1 v1t` runs the same `post1039.py numbers` every 15 s while the
  v1t jobs run, so the table does not wait for a job's end. Ends with the label.
- `table1039` (02:39 PST; rc `table1039.rc`): `table1039.sh` waits for each cell's pairs, then runs `judge1039.py`
  (stills, logo, rule), sends the `result:` note with the table, then VBench (`fasth3-score --list`), audio, the
  background tool, `rule` again and `page`. Order: v1t 8f, v1t 6f, mystic 8f, mystic 6f, then the Sol rows. Files:
  `tt-project/t1039/table1039.{results,log,done}`; verdicts `lcm-sampler/verdict_<model>-<fw>f.{json,txt}`.
- `refcheck1039` (02:41 PST): floor.py and cropboil.py on the chat agent's served-Euler clips
  (`/home/smarton/chat-run/ref/turbo8e-ex<case>-t2v-10s_<seed>.mp4`, read only) ->
  `/home/smarton/fasth3/data/t1039/post/ref/{floor.jsonl,crop.txt,probe.txt}`, sheet
  `lcm-sampler/logo/crop_ref_served-euler_ex1.jpg`. Order 1837: set beside our Euler arm; a gap over 10% is named.
- Probes: `bash tt-project/worktrees/t1039/tt-project/t1039/wait1039.sh v1t` (v1t jobs ended; `all` = whole chain);
  `grep -q '^v1t 8f table' tt-project/worktrees/t1039/tt-project/t1039/table1039.results`.

## Mine at each wake (the chains cannot do these)
- Logo box: look at `lcm-sampler/logo/stills_<model>-<fw>f_ex1.jpg`; write `lcm-sampler/logo/boxes.json`
  (`{"<stem>": [x, y, w, h]}`: the fixed box `[920, 430, 240, 190]` when it holds the door logo, a moved same-size
  box, or `"none"`), then `judge1039.py logo <model> <fw>` and `judge1039.py rule <model> <fw>` (through
  `harness/bin/fasth3-cpu <python_env python>`). Until then the B line says BOX NOT YET CHECKED.
- C1 look at `lcm-sampler/look/*.jpg` (AI on stills: say so). LCM.txt line 2 and the per-cell lines. `page`.

## Next (in order)
1. When the `v1t` label ends: apply RULES.txt to the 12 pairs at 8 forwards (rule A from floor.jsonl; rule B with
   `/home/smarton/chat-run/cropboil.py OUT.jpg 920 430 240 190 name=clip...` on case 1, seeds 42-44, both arms; check
   the box sits on the logo on a still of each clip). VBench through `harness/bin/fasth3-score --list` (C2), audio
   numbers (C3, t863's rule), background tool on LCM against Euler (C4), a look at stills (C1). Send
   `ttp note "result: ..."` with the 8-forward table the minute it exists; write LCM.txt line 2, index.html.
2. If "better on both": commit 2 = `SAMPLER_LCM_DEFAULT = {EROS_MAX_V1_TURBO: {("text", 8): ("dense",)}}` in policy.py
   plus a test of the real entry. Then one device run of the default path on that head: new tree copy
   `/home/smarton/fasth3/data/t1039/tree-<sha12>` (git archive, `generated/` reflinked, `COMMIT`), chain with label
   `v1tdefault` and its own name (`chain1039.sh <sha12> v1tdefault chain1039d`): the 8-forward clip must log
   `sampler: lcm` and match `v1t-lcm-8f_ex1_s42` (same noise sha, floor25 within 5%, frame PSNR given); the 6-forward
   clip must run Euler. Then host suite, `ttp checks --target origin/ltx-rt`, the lean lane (opus subagent) on the
   exact head, a `-land` branch from origin/ltx-rt with the two code commits cherry-picked, `ttp push --detach`,
   `ttp note "landed: ..."`, the note to sulphur.
3. Further cells, each its own commit and push when its rows pass: v1t 6 forwards (dense), Mystic 0.25 at 8 and at 6
   (dense), then `"sol"` for a cell whose LCM+Sol rows hold against LCM dense (floor25 and the background tool).
   In serving v1t text jobs at 8 and 6 forwards run Sol by default up to 10 s, so the `v1tsol` rows decide whether
   serving sees LCM there; Mystic text at 8 forwards over 6 s runs dense in serving, at 6 forwards Sol.
4. A miss: a proposal with playable pairs, no landing.
5. `ttp obligation receipt o302 "<evidence>"` once the deliverable is checked; hand-off message for the chat.
