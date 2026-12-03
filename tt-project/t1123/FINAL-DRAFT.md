# Task #1123: the last hand-off (final, run 4368, 20:50 PST 12-02)

From TABLE.txt as it stood at 20:22 PST 12-02 (sha256 e14923dab1da447b...). TABLE.txt wins where they differ. The
text between the message marks is result.json's `message` of run 4368; the text between the follow-up marks is its
`followups` spec.

## result.json `message` (posted to the chat verbatim)

<!-- message start -->
All four step-adapter arms of task #1123 are rendered and read. None is clean by the rule written before the clips (RULE.txt), so nothing was told to sulphur as ready to serve. An AI read stills and crops; nobody watched the clips in motion. The pairs and the page are there for your own look.

Folder: /home/smarton/fasth3/private/lightx2v-10eros/ (start with TABLE.txt; pairs/ has the same stack at full steps left, the arm right).
Page: /home/smarton/fasth3/private/lightx2v-10eros/pages/index.html (per scene, every stack at full steps, with LightX2V at 4 forwards and with HyperFlow at 8; each clip has its difference video below it and its render date, box, release and source; the as-served front-door clips are shown beside, not rendered or judged by this task).

Each arm: 10 s, 1344x768, full attention on every forward, the four speed defaults off, two clips: the hedgehog from its start frame (seed 44) and the alley from text only (seed 6).

| Arm | Forwards | Attention | Verdict | What was seen |
| --- | --- | --- | --- | --- |
| Sulphur 3 + Mystic 0.25 + LightX2V | 4 | full | not clean | hedgehog (start frame): fur blurred, and the picture slides out of the start scene by frame 60 with the sign garbled; alley (text): pale, relief-textured walls the full-steps clip does not have; shimmer unclear |
| Sulphur 3 + Mystic 0.25 + HyperFlow | 8 | full | not clean | hedgehog (start frame): fur blurred (the same stack at full steps is as soft); otherwise the closest to its full-steps clip: same cut; alley (text): plain white alley; shimmer unclear |
| ErosMax full + LightX2V | 4 | full | not clean | hedgehog (start frame): fur blurred (ErosMax at full steps is softer still); no shimmer seen on the still sign; keeps the scene and the readable sign all 243 frames; darkens about 6 grey levels by frame 120; alley (text): pale with warped walls, shimmer unclear |
| ErosMax full + HyperFlow (new) | 8 | full | not clean | hedgehog (start frame): fur blurred (ErosMax at full steps is as soft); no shimmer seen on the still sign; keeps the scene and the readable sign all 243 frames; highlights dim about 8 grey levels by frame 120; alley (text): the plain white alley of the full-steps clip, not blurry; shimmer unclear (the camera moves; watch the blue door's planks and the balcony) |

The new row's pairs: pairs/v1nhf-ex4s-10-f8-d-s44-vs-full.mp4 and pairs/v1nhf-alley-10-f8-d-s6-vs-full.mp4 (clips written 20:13 PST 12-02).

In each of the four arms the blur is already in the same stack at full steps, so the step adapter does not add it. What the LightX2V adapter adds on these finetunes is the pale, textured alley and (on Sulphur 3 + Mystic) the slide out of the start scene; neither HyperFlow arm shows those.

Mystic V5 on Sulphur 3 at full steps (49 forwards): at strength 1.0 it does not hold on either clip (wrong picture); at 0.25 the alley holds and the hedgehog misses by a small margin (its cut comes at 4.25 s against 4.75 s, mild blur). Plain Sulphur 3 stays the full-steps baseline; ErosMax at full steps is soft with or without Mystic.

ErosMax as a checkbox on Sulphur 3 (ADDON-EROSMAX.txt in the folder): it cannot be a small add-on file the way Mystic is. Against Sulphur 3 all 532 shared tensors differ, by about 2 to 4 % in attention and MLP alike in all 50 blocks (a sample of the values, not a full pass), so the difference is a second whole model, and an ErosMax checkbox means loading the ErosMax file in place of Sulphur 3's. Mystic stays a real add-on (one LoRA fused at 0.25). No difference file was built and no partial strength was rendered.

Not rendered: ErosMax + Mystic 0.25 with LightX2V (4) and with HyperFlow (8), which is also "both checkboxes on". They need 4 more device jobs; the task used 13 of its 14. They are handed on as a follow-up task.

Not checked: motion (no one watched the clips), VBench and the background-stability measure on the adapter clips, any seed or case beyond these two clips an arm (ex1 to ex3 were not rendered), the served settings (the arms ran with the speed defaults off and full attention, which is slower than serving: about 3.5 s a forward), and whether the adapters' attention targets are why they blur on ErosMax.

blx04 jobs: 160, 183, 228 (Mystic 1.0 on Sulphur 3), 172, 194 (Mystic 0.25), 242, 268 (Sulphur 3 + Mystic 0.25 + LightX2V), 257, 287 (the same + HyperFlow), 299, 314 (ErosMax + LightX2V), 320, 329 (ErosMax + HyperFlow). Notes to sulphur for a clean arm: none.
<!-- message end -->

## The follow-up (rows v1nm025lx and v1nm025hf)

title: ErosMax full + Mystic 0.25 on LightX2V (4 forwards) and on HyperFlow (8): the two rows task #1123 left

<!-- followup start -->
no_push: renders, a look and notes only: nothing for ltx-rt.
serves: the user's order of 01:00 PST 12-02 (message id 2377: 'make eros and mystic checkbox options on top of h3 sulphur'); it finishes the rows task #1123 could not fit under its cap of 14 device jobs (13 used, these rows need 4).
cells: erosmax-mystic-8-ex4, erosmax-mystic-4-ex4, erosmax-mystic-8-text, erosmax-mystic-4-text, both-on-s3
Goal: render and read ErosMax full file with Mystic V5 fused at 0.25 (/home/sulphur/models/v1/v1nm025.safetensors, sha256 7215ea7012f317e646888da6ef4422fb51161505b03a5987120c60cc097811fc, read only) with the LightX2V fl2v v1.3 adapter at 4 forwards (row v1nm025lx) and with the HyperFlow v1.0 adapter at 8 forwards (row v1nm025hf). 'Both checkboxes on' (cell both-on-s3) is this same stack: ErosMax on Sulphur 3 is the ErosMax file (/home/smarton/fasth3/private/lightx2v-10eros/ADDON-EROSMAX.txt).
Read first: tt-project/t1123/NOTES.md (top section RUN 4368, then 'What each row writes on /home' and the notes on the base build) and /home/smarton/fasth3/private/lightx2v-10eros/TABLE.txt (ARM v1nlx and ARM v1nhf are the model for a row's text).
Steps:
- Continue task #1123's sequence in place: you may write under tt-project/t1123/, /home/smarton/fasth3/data/t1123/ and /home/smarton/fasth3/private/lightx2v-10eros/ (plus your own task folder and data folder). Its tooling: seq1123s.sh (rows v1nm025lx and v1nm025hf are already in its ROWS), chain1123s.sh, run1123s.sh, hybrid1123.sh and hybrid1123.py, look1123a.py, lookfollow1123.sh, waitlook1123.sh, speed1123.py, page1123.py; tree copy and build /home/smarton/fasth3/data/t1123/tree-b6a097564b9a.
- The job cap: CAP=14 in seq1123s.sh and in chain1123s.sh counts task #1123's 13 jobs (160, 172, 183, 194, 228, 242, 257, 268, 287, 299, 314, 320, 329). Raise both to 19: at most 6 new jobs (2 a row: the first writes the model's device files and may end at its time limit, the second renders both clips; 2 spare).
- The base v1nm025 (a regular H3 folder, about 63 G, CPU, built by hybrid1123.sh v1nm025) is not built: tt-project/t1123/chains/hybrid-v1nm025.rc is 1 on purpose, which holds it. The sequence builds it when v1nm025 is named on its command line (seq1123s.sh line 105; ask seq1123s.sh --gate first what the disk gate says). Before the build read MemAvailable: do not start under 120 GB available; one large process at a time; CPU work only through tt-project/harness/bin/fasth3-cpu.
- Disk: one weight-cache leaf at a time (a base folder of about 63 G and one leaf of about 63 G at once); the sequence removes a row's leaf once its clips are kept and the base after the last row. Delete only inside /home/smarton/fasth3/data/t1123 with literal absolute paths, never a clip, frame, page, pair, reference output or .npy.
- Same clips as every arm: hedgehog start frame (ex4, seed 44) and alley text (seed 6), 10 s, 243 frames, 1344x768, every forward dense (H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0), the four speed defaults off; the same seeds as arms v1nlx and v1nhf, so check that the records' start-noise sha256 match theirs.
- Device jobs only on blx04, only through its broker, --preemptable, 600 s a job, never 1200 (the user's ban); never pull, jump or preempt another tenant's job; run tt-project/harness/templates/device-lint.sh on the job script first. Launch the sequence with ttp detach --idle-ok and hand off waiting on it.
- Read each row by /home/smarton/fasth3/private/lightx2v-10eros/RULE.txt (written before any clip; never rewrite it) beside the two ends, beside the same stack at full steps (task #1143's clips /home/smarton/fasth3/private/full-steps/clips/v1nm025-ex4s-10-f49-d-s44.mp4 and v1nm025-alley-10-f49-d-s6.mp4, read only; copies in the output folder's clips/beside/), and beside arms v1nlx and v1nhf. Verdict clean, not clean (cells named) or unclear; the numbers pick no verdict; a miss is reported with its pairs, never argued away.
- Add both rows to ADAPTER ROWS in TABLE.txt (copy the table to /home/smarton/fasth3/data/t1123/ first) and rewrite its NOT RENDERED YET part; add the v1nm025 rows to SPEED-DEFAULTS.txt (speed1123.py --write); add both rows to page1123.py and rebuild pages/index.html; update the 'Both together' lines of ADDON-EROSMAX.txt.
- Tell: ttp notify (normal) with each row's verdict, naming its attention mode and prompt kind, saying that an AI read stills and crops and nobody watched motion, and what is not checked; times in PST. A note to sulphur (ttp note --to sulphur; files, sha256, merge order, strengths, settings) only for a row with verdict clean.
- Read only, never write: /home/sulphur/models, /home/sulphur/tt_dit_cache, /home/smarton/chat-run, /home/smarton/fasth3/private/sulphur3, /home/smarton/fasth3/private/full-steps and the served trees. No pull request. No other box.
<!-- followup end -->
