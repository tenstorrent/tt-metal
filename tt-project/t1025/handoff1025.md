The texts of task 1025's hand-off (done1025.py result puts the tables between them). A section starts at its marker line.

=== head ===
**Mystic Turbo 0.25 on a t2va pipeline: Sol against dense on the drink-can request (task 1025)**

Sol blurs the can's print in 3 of the 5 cells: start frame at 8 steps (10 s and 6 s) and text at 4 steps (10 s). Those jobs now run dense by default on a t2va pipeline; the change is on ltx-rt since 19:49 PST 11-29 (983cab267a14). The other two cells pass and keep Sol.

The look was by two AI readers on blind still crops, 4 seeds a cell. No person has played the clips. The pass/fail rule was written before the first clip existed and was not changed after.

=== after_look ===
The marks are, of 4 pairs, how often Sol's can was the worse one / how often dense's was. A cell fails at a difference of 4, or of 2-3 when the pairs are a smeared label or print; it passes at 0-1; the stricter reader stands. No reader marked seams or grid artifacts.

- Start frame, 8 steps: Sol's label is washed out and smeared on 4 of 4 seeds at 10 s and on 3 of 4 at 6 s. At 6 s, seed 4255, Sol also shows the shirt's palm print through the vest and drops the chest emblem.
- Text, 10 s, 4 steps: Sol's print is fainter on seeds 4243 and 4249 (both readers) and 4255 (one reader); dense is never the worse one.
- Start frame, 10 s, 4 steps: Sol is softer on seeds 4255 and 4261, dense on 4243. It passes by one pair: the weakest pass here.
- Text, 10 s, 8 steps: one pair against Sol (seed 4261), one against dense (seed 4255, one reader).

=== after_numbers ===
- VBench (4 seeds an arm): a gap counts as lower only beyond dense's seed-to-seed spread. {vbench}
- Background: no cell swims. The ratio counts only pairs where both cameras move; the text clips have still cameras, so the rule cannot fail there. Start frame, 10 s, 8 steps has two seeds where Sol's background moves more (4261: 1.51, counted; 4255: 1.88, not counted, Sol's camera nearly stands still); its mean over counted pairs stays under its line.
- Audio: no clipping anywhere. "Level" means within 1 LU of dense with no loss of dynamics beyond the seed spread. The prompts have no speech, so speech and lip sync were not measured. Audio is reported, it is not part of the fail rule.

=== after_first ===
The 8-step cells miss the first pass: with 5 sparse steps Sol renders a different clip of the same scene, so only the look and VBench can judge them. The 4-step cells stay close to dense.

=== landed ===
**What landed** (ltx-rt, one push, ended 19:49 PST 11-29; 37 added lines; host tests, checks and an independent review passed)
- 84177bc268e and e228d1598d4: start-frame jobs at 8 steps run dense at every length on a t2va pipeline.
- 983cab267a1: text jobs at 4 steps run Sol up to 6 s only (was 15 s).
- Unchanged: text at 8 steps (Sol up to 10 s) and start frame at 4 steps (Sol up to 15 s).
- `H3_SOL_ATTN=1` still forces Sol and `H3_SOL_ATTN=0` dense. Jobs after a low-res first stage keep their preset. Sulphur has the result.

**Cost in speed**: start frame at 8 steps is 2.6 s slower at 10 s and 1.1 s slower at 6 s; text at 4 steps is 0.6 s slower at 10 s. Against the 3.7 s target for a 10 s clip, the four 10 s job kinds take 8.7-16.4 s with the defaults as they now stand, so 5.0-12.7 s remain. This task opens no cut. The open cuts stay those of the gap table (/home/smarton/fasth3/private/gap-table/index.html): Sol thinned to 10% kept, about 1.0 s at 8 steps and 0.5 s at 4; pooled term off, 0.34 and 0.17 s; plan cache, up to 0.53 and 0.23 s; all estimated or in flight on 10Eros-Max.

**Where to watch**
- Page, every clip playable on its own: /home/smarton/fasth3/private/sol-mystic-ref-sheet/m025/t2va-can/index.html
- In that folder: `play/` 20 side-by-side clips (dense left, Sol right, no sound); `clips/` the 40 single clips with sound; `crops/` the can at full size, dense left; `can/` the blind pictures the readers saw.
- Numbers: /home/smarton/fasth3/data/t1025/post/cells.txt; the readers' marks: can-tally.txt beside it.

=== tail ===
**Not checked**
- Only 4 seeds a cell, one request (the drink can), 1344x768 only.
- Text at 4 steps at 6 s (the default now stops there without a look at 6 s); start frame at 4 steps at 15 s with a can; last-frame and first-and-last jobs; jobs after a low-res first stage.
- The text results disagree with the ref2va pipeline's (task 997): there text at 8 steps fails at 10 s and text at 4 steps stands at 10 s; here it is the other way round. On 4 seeds I cannot say which is noise; a 20-seed look would settle it.

**Other 8-step Sol defaults, one can pair each from clips already on disk** (same two readers; too thin to change anything, and nothing was changed): the 0.75 fuse's start-frame job at 10 s is the only cell where both readers mark Sol as worse; it should get a 20-seed look first. One of the two readers marks Sol worse on the 0.25 fuse's reference job at 10 s and the 0.75 fuse's reference job at 6 s; the readers split on the 0.25 fuse's text job at 6 s. No mark against Sol: 0.25 reference at 6 s, 0.75 reference at 10 s, 0.75 text at 10 s. The four t2va keyframe cells have no can clip on disk and were not looked at.

=== summary ===
Rendered 40 clips of Mystic Turbo 0.25 on a t2va pipeline (5 cells x 4 can seeds x dense and default; blx04 broker jobs 498, 502, 505, each under 600 s), had two AI readers mark the blind can crops by the rule committed first (root commit 191eda74f1a), and took the three failing cells out of the t2va default: start-frame jobs at 8 steps run dense (84177bc268e, e228d1598d4) and text jobs at 4 steps stop at 6 s (983cab267a1). ltx-rt is at 983cab267a14 since 19:49 PST 11-29 (push marker tt-project/state/pushes/t1025-20261130-034645-2886857.json). Text 10 s at 8 steps and start frame 10 s at 4 steps pass (look difference 0-1, VBench within spread on all three scores, background holds) and stand, so no default-on change is owed: both were on already. VBench (all 40 clips scored) is within dense's seed spread on every score of every cell but one: start frame 6 s at 8 steps, imaging, where Sol is higher (0.7345 against 0.7277, spread 0.0066); that cell fails by the look rule all the same, and the message says so. Host suite 261 passed 1 skipped, `ttp checks --target origin/ltx-rt` 4 of 4, each changed test row fails on its parent commit, opus review lane pass. Sulphur has the result (notes f9157c63cbe81fe6, e9262322369d2c5d and 88e25600e6b9b711). The host rebooted at about 20:08 PST 11-29 while the last 10 clips were being scored; the scoring streams were restarted at 20:14 PST and nothing else was lost (the landing's evidence is in tt-project/state/runs/3715/). For user message 1731 ("each individual video playable on its own") I added `clips/` and `index.html` to the sheet; I started nothing for the rank-1 render of orders o271 and o272 (a new task owns it) and had no device job left to yield.

=== self_check ===
Each changed test row was run on its parent commit and fails there (tt-project/state/runs/3715/base-check-1.txt: 1 failed, 20 passed, `image-8-243-False` on 9cf21b09f31; base-check-2.txt: 1 failed, 20 passed, `image-8-158-False` on 84177bc268e; base-check-3.txt: 3 failed, 19 passed, the `text-4-243` and `text-4-362` rows on e228d1598d4's policy). Command, from the worktree: `C=/home/smarton/fasth3/tt-metal/tt-project/harness/checks; FASTH3_TREE_COMPARISON="$PWD/ttnn/ttnn/comparison.py" PYTHONPATH="$C:$C/subproc" /home/smarton/fasth3/tt-metal/python_env/bin/python -m pytest -q -p no:cacheprovider --noconftest -p fasth3_ltx_unit_fixtures models/tt_dit/tests/models/minimax_h3/test_sol_schedule_minimax_h3.py -k "t2va_pipeline_runs_its_listed"`. `ttp checks` itself skipped its added-test rerun (ltx-unit-tests.sh collects none of these rows), so this by-hand run is the only proof that the rows bite. Not proven on a device: the landed default was not re-rendered after the change; the dense arm of each cell is the same code path with `H3_SOL_ATTN=0`, and the host test covers the routing.

=== followup: can look on 20 seeds: 0.75 Mystic fuse, start frame, 10 s, 8 steps, dense against its Sol default ===
Goal: say whether Sol blurs print on a moving object for the 0.75 Mystic fuse's start-frame jobs at 10 s and 8 steps, and take the cell out of its default if it fails. Why: in #1025's step 6 it is the only old 8-step cell where both AI readers marked Sol as worse on the one can pair on disk (seed 4243; /home/smarton/fasth3/data/t1025/post-old/can-tally.txt, pictures in /home/smarton/fasth3/private/sol-mystic-ref-sheet/m025/t2va-can/old/). Steps: write the rule first (copy tt-project/t1025/NOTES.md's rule section, with #997's 20-pair thresholds); render the drink-can request on 20 seeds, dense and default, on blx04's broker (jobs under 600 s); blind crops and two readers with tt-project/t1025/can1025.py and tally1025.py (add the cell to GROUPS); VBench through fasth3-score, background ratio, audio; a failing cell comes out of its default, one commit, host suite, `ttp checks --target origin/ltx-rt`, review, `ttp push --detach`. verdict: PSNR/PCC/audio cosine first pass; VBench not worse than dense plus the blind look; a look by AI readers on stills is named as such; playable side-by-side clips and single clips for the user. No LTX work, never a 1200 s job.

=== followup: can look on 20 seeds: Mystic 0.25 on a t2va pipeline, the cells #1025 judged on 4 seeds ===
Goal: firm up #1025's 4-seed verdicts where they are thin, and cover the lengths it did not look at. Cells: start frame 6 s 8 steps (fails here on label pairs, readers 3/0 and 3/1, while VBench's imaging score rates Sol above dense, 0.7345 against 0.7277, just beyond dense's seed spread of 0.0066); start frame 10 s 4 steps (passes by one pair: both readers 2 against Sol, 1 against dense); text 10 s 8 steps (passes here, fails on a ref2va pipeline in #997); text 10 s 4 steps (fails here on 2-3 of 4, stands on a ref2va pipeline); text 6 s 4 steps (the default now stops at 6 s without a look at 6 s); start frame 15 s 4 steps (the entry's length, never looked at with a can). Steps: rule first (tt-project/t1025/NOTES.md, #997's 20-pair thresholds); seeds of #997's 20-seed set, dense and default, 1344x768, on blx04's broker; the 4 seeds of #1025 are on disk (/home/smarton/fasth3/data/t1025/out-land-9cf21b09f31b/, kept 7 days) and need no re-render at ltx-rt 9cf21b09f31b's schedule; tools tt-project/t1025/can1025.py, tally1025.py, first1025.py, done1025.py. A failing cell comes out of `SOL_DEFAULT_ON_T2VA` (policy.py), one cell a commit; a cell that now passes where #1025 failed it on 4 seeds goes back in only with the user's word. Same verdict lines as #1025.

=== followup: can look: Mystic 0.25 on a ref2va pipeline, text and start-frame jobs at 4 steps, 10 s ===
Goal: say whether the ref2va entries `("text", 4)` and `("image", 4)` of `SOL_DEFAULT_ON_REF[EROS_MAX_V1_TURBO_MYSTIC_025]` (policy.py, both Sol up to 10 s) hold on the drink-can look. Why: #1025 found the same weights' text job at 4 steps fails that look at 10 s on a t2va pipeline (Sol's label softer on 2-3 of 4 seeds, dense's on none), and its start-frame job at 4 steps passes by one pair only; #1025's reviewer named the ref2va entries as unchecked by it. First read tt-project/t997/NOTES.md: if #997 already looked at these two cells with can seeds, report its marks and stop. Else: rule first, 4 can seeds (4243, 4249, 4255, 4261) at 10 s on a ref2va pipeline, dense and default, blx04's broker, blind crops and two readers with tt-project/t1025/can1025.py; a failing cell stops at 6 s or comes out, one commit, checks, review, push. Same verdict lines as #1025.
