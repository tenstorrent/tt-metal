# Data of the fix-evidence page (FastH3 task #1428). One dict per known picture fault of the served H3 models.
# Every number, path and quote here is copied from the record named beside it; nothing here is measured by this file.
# build.py turns it into TABLE.txt, MANIFEST.json and index.html in /home/smarton/fasth3/private/fix-evidence.

P = "/home/smarton/fasth3/private"
FVF = P + "/fast-vs-full"
TXT = P + "/blur-textonly"
CB = "/home/smarton/chat-run/cb"
D1419 = "/home/smarton/fasth3/data/t1419/post"
C = "https://github.com/tenstorrent/tt-metal/commit/"
H3PY = "serving's ltx_server/h3.py at 4317988ac (00:44 PST 12-07)"
RAW = "x264 veryfast crf 17, mbtree off, no B-frames, no filter (one encode for both clips)"
CONSOLE_FUR = ("TT Console LightX2V, start picture, head fur at frames 8/24/120: 2.39/2.45/2.31 (mean of 3 clips), "
               "fur flicker 2.07, sign 0.73, leaves 0.42 (" + CB + "/b1/ttc-s42,43,44.mp4; " + CB + "/b4/page/perframe-fur.txt). "
               "Not like for like: Console's own noise, adapter v1.2, its own frame 0 and a crf 23 export.")

FAULTS = [
 dict(
  id="stream-blur", name="Blur / lost fur texture on stream clips at 4 forwards",
  models="ErosMax (h3-10eros-max), 10 s first+last-frame stream clips, 1344x768",
  status="candidate", status_text="No fix yet. Candidate: 3 small + 1 refine (arm F); it missed its rule on flicker and on a blink fault.",
  fix="Arm F = 3 Euler forwards at 2/3 size, learned latent upscaler, 1 full-size refine forward. In the tree since 68ead95632ea "
      "(12-03 12:36 PST) as an opt-in (MINIMAX_H3_REFINE_STEPS); not a default. Held by task #1422 (queued), handed to sulphur by task #1354.",
  commits=[("68ead95632ea", "12-03 12:36 PST", "two-pass recipe with the learned upscaler (opt-in)")],
  switch="opt-in: MINIMAX_H3_REFINE_STEPS; on a serving box LTX_H3_STREAM_TWO_PASS=1",
  served="Not by default. " + H3PY + " l.489-498 runs 3+1 only on a box started with LTX_H3_STREAM_TWO_PASS=1 and the upscaler loaded; "
         "else one pass of 4 with unsharp 0.5 (l.309-312). Which boxes have the option: not recorded.",
  rule=FVF + "/RULE.txt (written 22:40 PST 12-06, before the clips)",
  rule_verdict="MISS. TABLE.txt l.174: 'F against 5, mean of seeds 44,42,43: P1 detail holds (+0.04/+0.27/+0.21); P2 flicker MISSES "
               "(fur/sign/leaves +9.7%/-14.0%/+2.7%); P3 luma holds; P4 background holds'; the look (P5) also misses on the eyes.",
  pair=dict(before=FVF + "/clips/srv-ex4fl-10-f4-eu-s44-raw.mp4", before_label="S: one pass of 4, as served",
            after=FVF + "/clips/srv-ex4fl-10-f3r1-2e-s44-raw.mp4", after_label="F: 3 small + 1 refine (candidate)",
            seeds="44, 42, 43 (same names with s42, s43)", shape="1344x768, 243 frames, 24 fps", tree="74d30a3909cd",
            date="00:01-00:09 PST 12-07", box="blx04 job 454", export=RAW,
            noise="video noise sha256 66c38c4a09d8... (s44), 86f4a49fd5b0... (s42), bf2f6280ec4b... (s43), equal across arms",
            like=True, differs="F draws one extra noise for its refine pass"),
  diffs=[(FVF + "/clips/srv-ex4fl-10-f4-eu-s44-diff.mp4", "S diff"), (FVF + "/clips/srv-ex4fl-10-f3r1-2e-s44-diff.mp4", "F diff")],
  crops=[(FVF + "/crops/fur-s44.jpg", "fur, seed 44"), (FVF + "/crops/sign-s44.jpg", "sign text, seed 44"),
         (FVF + "/crops/eyes3x-s43.jpg", "eyes at 3x, seed 43: the blink fringe of F")],
  extra=[(FVF + "/pairs/F-S-s44.mp4", "side by side F | S, seed 44"), (FVF + "/pairs/F-5-s44.mp4", "side by side F | 5 steps, seed 44")],
  numbers=[("arm", "fur detail f8/24/120", "flicker fur/sign/leaves", "luma f8/24/120", "kept_min", "device s/clip warm"),
           ("S one pass 4 (served)", "1.12/1.23/1.30", "1.07/0.55/0.40", "-6.12/-6.64/-6.41", "0.76", "9.9-10.5"),
           ("F 3+1 (candidate)", "1.19/1.54/1.55", "1.17/0.45/0.39", "-5.82/-6.07/-5.89", "0.76", "6.5-6.8"),
           ("5 full steps", "1.15/1.27/1.34", "1.07/0.53/0.38", "-5.92/-6.38/-6.37", "0.75", "11.8"),
           ("TT Console first+last (not like for like)", "s44: 2.08/1.64/2.43", "s44 fur 1.39; text 0.31/0.24/0.36 (s42/43/44)", "-", "-", "-")],
  numbers_src=FVF + "/TABLE.txt (means of seeds 44, 42, 43); Console: " + CB + "/b5/page/perframe-fur.txt, method.txt (clips " + CB + "/b5/ttcl-s4*.mp4)",
  seen="Task #1422's read (an AI looked at the 2x crops and diff sheets; no person): 'the fur is at least as sharp as both full-size recipes on "
       "every seed'; 'In the fast clip the half-closed eyes get rainbow colour fringes for about 5 frames on seed 43 and faint yellow lids on seed 44; seed 42 is clean'.",
  seconds="F 6.5-6.8 s a clip warm against the 8.0 s line (under it by 1.2-1.5 s); S 9.9-10.5 s (over by 1.9-2.5 s). Open cuts: none measured by this task.",
  card="The card's two-pass recipe is 8 + 3 LCM forwards with the learned upscaler; F runs 3 + 1 Euler: fewer forwards in both passes, Euler instead of LCM.",
  unknown="50-step and all-off arms (blx04 job 470) and VBench for F and 5 are still out; whether 3+2 or 4+1 removes the eye fringe; which serving boxes run 3+1.",
 ),
 dict(
  id="erosmax-soft", name="Soft fur, shimmer and a repainted background on start-picture clips (two-pass 8+3)",
  models="ErosMax (h3-10eros-max), 10 s start-picture clips, 1344x768, 8 + 3 LCM forwards",
  status="served", status_text="Fix on ltx-rt and served for one cell (8-step start-picture job, 1344x768, boxes f301 and f302). "
         "It removes the shimmer and the background repaint; the fur stays softer than TT Console's.",
  fix="The prompt goes in as text alone (the start picture is no longer also put in the prompt as a key frame).",
  commits=[("3170ed33b257", "12-05 19:17 PST", "request key for the text-alone prompt"),
           ("2e9396fa9340", "12-05 19:45 PST", "default for 8+3 at 10 s 1344x768"),
           ("f0920c13c067", "12-06 03:10 PST", "only where the first pass runs at 2/3 size with the learned upscaler"),
           ("68ead95632ea", "12-03 12:36 PST", "the two-pass recipe itself")],
  switch="off: MINIMAX_H3_PROMPT_KEYFRAMES=1 (ltx-rt policy.py:223-227)",
  served="Yes, for one cell. " + H3PY + " l.240-260 sends MINIMAX_H3_PROMPT_KEYFRAMES=0 only for (h3-10eros-max, start picture, 8 steps) at 1344x768 "
         "outside streams; two passes run only on boxes f301 and f302 (l.432), 4-15 s (l.441-443). Every other job gets the old prompt form.",
  rule=TXT + "/RULE-TEXTONLY.txt",
  rule_verdict="Landed on a MISS of its first line (fur detail): " + TXT + "/t10/TABLE.txt 'line 1 ... +0.12, +0.18, -0.02 -> FAILS'; lines 2-4 (flicker, background, luma) hold.",
  pair=dict(before=TXT + "/t10/clips/srv-ex4-10-tree-s44-raw.mp4", before_label="before: picture also in the prompt (8+3)",
            after=TXT + "/t10/clips/srv-ex4-10-text-s44-raw.mp4", after_label="after: text alone (8+3), as served on f301/f302",
            seeds="44, 42, 43", shape="1344x768, 243 frames, 24 fps", tree="a copy of ltx-rt 17a93d75a765",
            date="18:23-18:25 PST 12-05", box="blx04 job 127", export=RAW,
            noise="request noise draw 3cf73970d8b8d41b... equal on all three seeds (TABLE.txt l.204-207)", like=True, differs="only the prompt form"),
  diffs="make",
  crops=[(TXT + "/t10/crops/head-s44-n4.jpg", "head, seed 44 (task's own sheet)"), (TXT + "/t10/crops/chest-s44-n4.jpg", "chest, seed 44")],
  extra=[],
  numbers=[("arm", "fur detail f8/24/120 (3 seeds)", "seed 44", "flicker fur/sign/leaves", "kept_min", "device s/clip"),
           ("before (picture in prompt)", "1.37/1.81/2.21", "1.41/1.57/2.75", "2.75/1.71/2.37", "0.382", "14.75"),
           ("after (text alone)", "1.49/2.00/2.19", "1.35/2.04/2.67", "0.75/0.37/0.31", "0.833", "14.19"),
           ("TT Console LightX2V (not like for like)", "2.39/2.45/2.31", "2.45/2.13/1.87", "2.07/0.73/0.42", "-", "-")],
  numbers_src=TXT + "/t10/TABLE.txt; Console: " + CB + "/b4/page/perframe-fur.txt l.61-72",
  seen="Task's read (" + TXT + "/ANSWER.txt l.145-147, an AI; no person): 'TT Console shows fur strands on chest and face at frames 8 and 24; all three of our arms read smoother there. Text-only shows no new fault.'",
  seconds="14.19 s a clip (text alone) against 14.75 s; this is the 8+3 start-picture job, not the stream clip the 8.0 s line is for.",
  card="Card workflow H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json: text-only prompt; pass 1 8 LCM forwards, 0.4-0.6 MP (file default 736x416); learned upscaler; "
       "pass 2 3 LCM forwards, denoise 0.3; dense attention, fp32. Ours differs: pass 1 at 896x512; bf16 on device.",
  unknown="Why the first second is still softer than TT Console (ANSWER.txt l.185); the head dip is unchanged by it; 768x1344 is not in the default.",
 ),
 dict(
  id="olderos-soft", name="Old Eros softness (fur smooth against the start picture)",
  models="old Eros (h3-10eros, the Q7 file), 4 forwards, streams and /v1",
  status="none", status_text="No fix yet. On the evidence so far the softness is the model's own (the card's own CPU clip is as smooth); task #1424 still hunts a regression.",
  fix="None passes. Best arm at more cost: 6 forwards (12.78 s a clip; short of the line by 0.32/0.03/0.76, task #1332). At served cost the grid 0 8 24 31 32 reads 1.59/1.81/1.55 and missed its line (task #1367). "
      "1b602d8126be (3 forwards on nodes 0 8 24 32) is on ltx-rt but serving sends 5 steps, so it does not act; its fur-detail number is not higher (1.14/1.36/1.28 against 1.16/1.39/1.25; that number rewards grain).",
  commits=[("1b602d8126be", "12-06 04:32 PST", "old Eros at 3 forwards on nodes 0 8 24 32 (not what serving sends; landed on a miss of RULE-2P line (iii) under the coordinator's go-ahead)")],
  switch="acts only when the request sends num_inference_steps 4",
  served="Serving runs one pass at 1344x768, 4 Euler forwards on nodes 0 8 16 24 32 (EROS_STEPS = 5, " + H3PY + " l.833-836), low-res and Sol off (l.172), no sharpen.",
  rule=P + "/blur-olderos/RULE-2P.txt, RULE-H3C10.txt, RULE-GRID10.txt, cardref/RULE-CARDREF-OLDEROS.txt",
  rule_verdict="No arm passes any of them. cardref verdict (B): the card's CPU clip reads 1.00/1.52 at frames 8/24, within 0.3 of our arms, so the softness is the model's own.",
  pair=dict(before=P + "/blur-olderos/regress/clips/S-ex4-4-srv-s44.mp4", before_label="S: as served (4 s start picture)",
            after=P + "/blur-olderos/regress/clips/O-ex4-4-srv-s44.mp4", after_label="O: every matmul at full precision (not a fix: a test arm of task #1424)",
            seeds="44, 42, 43", shape="1344x768, 107 frames, 24 fps", tree="74d30a3909cd",
            date="S 01:28 PST 12-07, O 00:16 PST 12-07", box="blx04 jobs 461 (S), 455 (O)", export=RAW,
            noise="video noise 291b63a011ae4d3c (s44), 983304346682b242 (s42), 8507da4331f361f4 (s43), equal across arms", like=True, differs="only the matmul precision"),
  diffs=[(P + "/blur-olderos/regress/clips/S-ex4-4-srv-s44-diff.mp4", "S diff"), (P + "/blur-olderos/regress/clips/O-ex4-4-srv-s44-diff.mp4", "O diff")],
  crops=[(P + "/blur-olderos/regress/sheets/fur-s44-SO.png", "fur, seed 44, S and O"), (P + "/blur-olderos/twopass/crops/q7a-h3c-s44-f24-windows.jpg", "10 s clip, served against 3 forwards, frame 24")],
  extra=[(P + "/blur-olderos/regress/pairs/pair-S-O-ex4-4-srv-s44.mp4", "side by side S | O, seed 44"), (P + "/blur-olderos/cardref/clips/cpu-card-olderos.mp4", "the card's recipe on CPU (39 frames)"),
         (P + "/blur-olderos/regress/clips/S-ex4-10-srv-s44.mp4", "as served, 10 s, seed 44 (rendered 12-07, tree 74d30a3909cd; numbers not read yet)"),
         (P + "/blur-olderos/regress/clips/S-ex4-10-srv-s44-diff.mp4", "its diff video")],
  numbers=[("arm", "fur detail", "note"),
           ("served, 10 s first+last, 10 seeds", "1.15/1.36/1.24 (f8/24/120)", "olderos-decision/BREAKDOWN.txt"),
           ("S as served, 4 s, 3 seeds", "1.146/1.298/2.481 (f8/24/96)", "task #1424"),
           ("O matmuls at full precision, 4 s", "1.194/1.39/2.622 (f8/24/96)", "frame-96 gap 0.14, over the rule's 0.10; crop check not recorded"),
           ("card recipe on CPU", "1.00/1.52 (f8/24)", "cardref/table.txt"),
           ("TT Console LightX2V (not like for like)", "2.39/2.45/2.31", "another model and noise")],
  numbers_src=P + "/blur-olderos (tasks #1332, #1367, #1412, #1424)",
  seen="Task #1412 (an AI; no person): 'The card clip's fur is smooth and plush, like served, b41 and f24. Only TT Console shows separate fur strands.' Task #1414: 'no arm's fur reads visibly closer to TT Console's in 2x crops.'",
  seconds="10 s first+last clip as served: 8.83 s on a quiet host, 9.33 s in job 179, against the 8.0 s line (over by 0.8-1.3 s). 3 forwards: 7.70 s.",
  card="Card (huggingface.co/TenStrip/10Eros-Max): two passes 736x416 then 1376x768, 8 forwards er_sde + 3 forwards, learned upscaler, RTX super-resolution x1.2 and grain. Served: one pass, 4 Euler forwards, no upscaler, no post step.",
  unknown="Task #1424's crop judgement and per-switch arms (its last run timed out, no verdict); whether the November encode explains the user's memory (same clip: 1.04/1.29/1.73 under ultrafast crf 20 against 0.745/0.897/1.337 today); the card's RTX x1.2 step was never run.",
 ),
 dict(
  id="mystic-fur", name="Mystic: fur smooth and dark in the first second",
  models="Mystic 0.25 on ErosMax (v1tm025), 10 s start-picture clips, 1344x768",
  status="ltxrt", status_text="Fix on ltx-rt, NOT served: it acts on two-pass jobs, and serving runs Mystic as one pass (two passes were dropped for a near-copy frame, task #1407).",
  fix="4 small + 3 full Euler forwards with the prompt as text alone (arm H4x), against one pass of 4 with the picture in the prompt (arm H14).",
  commits=[("74d30a3909cd", "12-06 07:52 PST", "Mystic 4+3 Euler start-picture job at 10 s: text alone"),
           ("ef206bbfd4a5", "12-05 21:56 PST", "Mystic 8+3 start job: text alone (landed on a MISS of RULE-MYSTIC-TEXTONLY.txt: lines B and F miss)"),
           ("8f7435b42188", "12-05 20:39 PST", "two-pass shapes")],
  switch="off: MINIMAX_H3_PROMPT_KEYFRAMES=1; the two-pass recipe itself is opt-in (MINIMAX_H3_REFINE_STEPS)",
  served="No. " + H3PY + " l.441-445: Mystic is not in TWO_PASS_SHAPES, so it runs one pass of 8 Euler forwards (l.289, l.571-583), dense attention (l.263), text alone only for the 8-step start job at 1344x768 (l.240-243), export with hqdn3d and unsharp 5:5:0.25 (l.309-316).",
  rule=P + "/mystic-twopass/RULE-NEARCOPY.txt",
  rule_verdict="Holds on seeds 42 and 43 (rows/judge.txt l.5 'H4x vs H14 ... => every hedgehog line holds'); misses the mod-3 bar on seed 44 (0.74, l.12).",
  pair=dict(before=P + "/mystic-twopass/clips/mys-ex4-10-H14-s44-raw.mp4", before_label="H14: one pass of 4, picture in the prompt",
            after=P + "/mystic-twopass/clips/mys-ex4-10-H4x-s44-raw.mp4", after_label="H4x: 4 + 3 Euler, text alone (on ltx-rt, not served)",
            seeds="44, 42, 43", shape="1344x768, 243 frames, 24 fps", tree="f0920c13c067", date="06:10 PST 12-06", box="blx04 jobs 287, 291", export=RAW,
            noise="video noise sha256 3cf73970d8b8d41b... equal", like=True, differs="recipe (one pass against two) and prompt form: both are the fix"),
  diffs="make",
  crops=[(P + "/blur-textonly/mystic/crops/s44-f8-24-120.jpg", "head at frames 8/24/120, seed 44 (8+3 pair beside TT Console)")],
  extra=[(P + "/mystic-twopass/pairs/pair-ex4-10-H14-s44--vs--ex4-10-H4x-s44.mp4", "side by side H14 | H4x, seed 44")],
  numbers=[("arm", "fur detail f8/24/120 (seeds 42, 43)", "flicker fur/text/leaves (3 seeds)", "kept_min", "luma at f120", "device s/clip"),
           ("H14 one pass 4", "0.76/1.04/1.39 and 0.92/1.24/1.51", "2.933/2.067/1.693", "0.229", "-8.40", "9.65"),
           ("H4x 4+3 text alone", "1.07/1.73/1.48 and 1.03/1.61/1.96", "1.963/1.187/0.947", "0.430", "-1.33", "10.74"),
           ("TT Console LightX2V (not like for like)", "2.39/2.45/2.31", "2.07/0.73/0.42", "-", "-", "-")],
  numbers_src=P + "/mystic-twopass/rows (task #1407)",
  seen="Task #1407 (an AI; no person): 'every arm of ours is still softer.' Task #1334: 'Console shows single strands, ours do not.'",
  seconds="10.74 s a clip against 9.65 s for one pass of 4 (start-picture job; the 8.0 s line is for the stream clip).",
  card="Mystic's card: strength 0.2-1; the author's workflow is base H3 + LightX2V 0.75 + Mystic 1.0, 12 steps, res_multistep. Ours: the v1tm025 file (0.25 on ErosMax), shift 12/3, Euler; strength 1.0 could not run (RULE-1418-ADDENDUM.txt l.30-33).",
  unknown="Fur rows at frames 6 and 12; the near-copy frame on seed 44 keeps two passes out of serving.",
 ),
 dict(
  id="mystic-bg", name="Mystic: the background is repainted (the sign wall is replaced on seed 44)",
  models="Mystic 0.25 on ErosMax (v1tm025), 10 s start-picture clips, 8 forwards as served",
  status="candidate", status_text="No fix yet, candidate in the line. Task #1418 (running) ruled out the sampler, Chili's 9-point grid and shift 10; its prompt arms (plant-shelving clause cut; a locked-off tripod sentence; both) wait in blx04's device line (jobs 486, 472).",
  fix="None. Candidates under test by task #1418: prompt arms N, T, NT with control Q; fuse 0.75 next.",
  commits=[], switch="-",
  served="Serving runs one pass of 8 Euler forwards, text alone (since 12:39 PST 12-05).",
  rule=P + "/mystic-chili/RULE-1418.txt (line P4)",
  rule_verdict="Arms S, L, KE and KL all miss P4 on seed 44. Earlier tasks #1361 and #1372 missed RULE-BG part 5 (" + P + "/bg-kept/ANSWER.txt).",
  pair=dict(before=P + "/mystic-chili/clips/mys-ex4-10-S-s44-raw.mp4", before_label="ours: Mystic as served, seed 44 (the wall is replaced at frame 102)",
            after=P + "/mystic-chili/clips/chili-s44-re.mp4", after_label="reference, not an 'after' clip: Chili's seed-44 start-picture clip (keeps the wall)",
            seeds="44 (42, 43 on disk)", shape="1344x768, 243 frames, 24 fps", tree="ours f0920c13c067; Chili is NVIDIA's render", date="ours 23:12 PST 12-06 - 00:29 PST 12-07", box="blx04 job 457 / Chili", export="ours raw x264 crf 17; Chili re-encoded once from " + CB + "/b1/chili-s44.mp4",
            noise="not the same noise", like=False, differs="two renderers, two noises, a moving camera in Chili's clip: a reference, not a before/after. No 'after' clip exists yet."),
  diffs=[(P + "/mystic-chili/diff/mys-ex4-10-S-s44-diff.mp4", "S diff"), (P + "/mystic-chili/diff/chili-s44-re-diff.mp4", "Chili diff"), (P + "/mystic-chili/diff/mys-ex4-10-KE-s44-diff.mp4", "KE diff")],
  crops=[(P + "/mystic-chili/look/cut-s44-f101.png", "frame 101: the sign wall"), (P + "/mystic-chili/look/cut-s44-f102.png", "frame 102: plant shelves"),
         (P + "/mystic-chili/look/cut-s44-f112.png", "frame 112")],
  extra=[(P + "/mystic-chili/clips/mys-ex4-10-KE-s44-raw.mp4", "test arm KE (Chili's 9-point grid, Euler; same noise as S): it does not fix it")],
  numbers=[("clip", "kept_min seeds 44/42/43", "note"),
           ("Mystic as served (delivered)", "0.297/0.613/0.589", ""),
           ("Mystic S raw", "0.200/0.607/0.553", "cut at frame 101 to 102: whole-frame change 28.5"),
           ("Chili", "0.477/0.312/0.292", "largest whole-frame change 8.4")],
  numbers_src=P + "/mystic-chili/rows (task #1418)",
  seen="Task #1418 (an AI read the frames): 'At frame 101 the sign wall is behind the hedgehog, at frame 102 it is replaced by plant shelves.'",
  seconds="-", card="See the Mystic row above.",
  unknown="The cause. Whether a prompt arm removes it (jobs 486, 472 not yet read).",
 ),
 dict(
  id="mystic-shimmer", name="Mystic shimmer on still regions, against Chili",
  models="Mystic 0.25 on ErosMax, 10 s first+last (pinned) and start-picture clips",
  status="nofault", status_text="No flicker fault on the pinned clips: ours flickers less than Chili's on sign, leaves and fur. Raw, without serving's filter, the two are level.",
  fix="Nothing to fix on these clips. (The delivered clip's low flicker comes partly from serving's temporal filter.)",
  commits=[], switch="-",
  served="Serving's export adds hqdn3d=0.0001:0.0001:6:4.5 and unsharp 5:5:0.25 (" + H3PY + " l.309-316).",
  rule=P + "/mystic-chili/RULE-1418.txt", rule_verdict="Flicker lines hold against Chili on the first+last clips.",
  pair=dict(before=P + "/mystic-chili/clips/chilifl-s44-re.mp4", before_label="Chili first+last (NVIDIA render)",
            after=P + "/mystic-chili/clips/servedfl-s44-re.mp4", after_label="ours: Mystic first+last as delivered",
            seeds="44, 42, 43", shape="1344x768, 243 frames", tree="serving's tree (front door)", date="22:17 PST 12-06 (sources " + CB + "/b5)", box="serving / Chili", export="both re-encoded once by task #1418",
            noise="not the same noise", like=False, differs="two renderers, two noises, two exports: a comparison, not a before/after"),
  diffs=[(CB + "/stilldiff/diff-chilil-s44.mp4", "Chili diff"), (CB + "/stilldiff/diff-myl-s44.mp4", "ours diff")],
  crops=[], extra=[(P + "/mystic-chili/clips/mys-ex4fl-10-Sk-s44-raw.mp4", "ours raw (no serving filter), seed 44")],
  numbers=[("clip", "flicker sign/leaves/fur (3 seeds)"),
           ("Chili first+last", "2.58/1.51/3.19"),
           ("ours as delivered", "0.30/0.19/0.71"),
           ("ours raw (arm Sk)", "2.46/1.18/1.84 against Chili 2.55/1.49/3.15"),
           ("TT Console LightX2V first+last (not like for like)", "text 0.31/0.24/0.36 (s42/43/44); fur s44 1.39")],
  numbers_src=P + "/mystic-chili/rows (task #1418); Console: " + CB + "/b5/page/method.txt l.16-18",
  seen="Task #1418 (an AI read diff frames): 'Chili's diff frame shows the outlines of the wall sign ... ours is black outside the two characters.'",
  seconds="-", card="See the Mystic row above.",
  unknown="On start-picture clips (not pinned) Mystic still shimmers more than TT Console (relayer's table: sign 4.05, leaves 4.40 against 0.82, 0.47); the background fault above is the open part.",
 ),
 dict(
  id="sign-shimmer", name="Sign-text wobble and leaves flicker on still regions",
  models="ErosMax, 10 s clips, one pass of 4 or 6 forwards and two passes",
  status="candidate", status_text="No fix for one-pass and stream jobs. Two passes halve it (0.46 to 0.27) and the text-alone prompt cuts it further on the served 8+3 cell (sign 1.71 to 0.37): that part is served on f301/f302 only.",
  fix="Candidate: two passes 8+3 LCM (follow-up of task #1340) with the text-alone prompt (see the ErosMax row above for that pair). The chunk-join fix does not change the wobble (0.695 to 0.689).",
  commits=[("2e9396fa9340", "12-05 19:45 PST", "text alone on the 8+3 job (the pair is in the ErosMax row)")],
  switch="two passes: serving's TWO_PASS_ENV (h3.py l.427) on f301/f302, not on streams",
  served="Only on f301/f302 start-picture jobs at 1344x768. Streams and every other box run one pass.",
  rule=P + "/erosmax-wobble-joins/RULE-WOBBLE.txt; " + P + "/erosmax-wobble-seeds/RULE-SEEDS.txt",
  rule_verdict="RULE-WOBBLE: the join fix 'does not change it' (0.1-1.5% against a 3% line). RULE-SEEDS: all 26 arms keep the pulse.",
  pair=dict(before=P + "/erosmax-wobble-joins/clips/e6.sharp.mp4", before_label="one pass of 6 (sign window)",
            after=P + "/erosmax-wobble-joins/clips/e2p.raw.mp4", after_label="two passes 8+3",
            seeds="44", shape="576x1152 window clips, 243 frames", tree="1f60777b73a1 (job 737)", date="05:40-06:01 PST 12-05", box="blx04", export="differs between the two clips",
            noise="same noise", like=False, differs="the export differs (sharpened against raw); the like-for-like 8+3 pair is the ErosMax row's"),
  diffs=[], crops=[],
  extra=[(P + "/erosmax-wobble-seeds/pairs/s44-8+3-vs-12+3.sign4x.mp4", "sign at 4x: 8+3 | 12+3, seed 44")],
  numbers=[("arm", "sign-text wobble"),
           ("one pass 6 forwards", "0.455"), ("one pass 4 forwards", "0.464"), ("two passes 8+3", "0.273"),
           ("8+3 picture in prompt / text alone (sign flicker)", "1.71 / 0.37"),
           ("sign pulse ratio R, seed 44 (not like for like)", "TT Console 1.11, Chili 1.21, our LightX2V 1.84")],
  numbers_src=P + "/erosmax-wobble-joins/RULE-WOBBLE.txt l.12; " + P + "/erosmax-wobble-refs/ANSWER.txt; " + TXT + "/t10/TABLE.txt",
  seen="'No person has looked at this page yet.' (the task's own page). The two clips are window clips: the sign text at 3x on top and its change per frame below, so no further diff video is made from them.",
  seconds="Two passes: 14.05 s against 12.93 s (h3.py l.421).", card="See the ErosMax row above.",
  unknown="A fix for one-pass and stream jobs; the every-4th-frame pulse below is the larger part.",
 ),
 dict(
  id="chunk-join", name="Flicker step where decoded chunks join (every 17 frames)",
  models="all H3 models (the VAE decode); pair shown on LightX2V 4 forwards",
  status="served", status_text="Fix on ltx-rt, always on (no switch), so every tree from 1f60777b73a1 on has it, serving's included.",
  fix="The decoded chunks are cross-faded in 8 bits with a per-pixel threshold, so the fade frame no longer steps.",
  commits=[("988af3f8762d", "12-03 15:16 PST", "8-bit cross-fade of the chunk join"), ("1f60777b73a1", "12-05 02:03 PST", "its review clean-ups (the landing head)")],
  switch="none ('No switch: nothing to set.'). The 32 px tile overlap (H3_VAE_TILE_OVERLAP, off = 64) is a speed cut, not this fix.",
  served="Yes: serving's tree 3170ed33b257 is after 1f60777b73a1.",
  rule=P + "/flicker-17/join-fix/RULE-JOIN.txt; verdict tt-project/t1299/verdict.txt",
  rule_verdict="Pass at the 0.07 line the user chose (message id 3135): device clip, fade frame +0.038 leaves, +0.044 grid over the float join. The first-written 0.05 line (task #1278) was missed by the saved decodes by 0.011 and 0.007; the device clip is under 0.05 too.",
  pair=dict(before=P + "/flicker-17/join-fix/job366.mp4", before_label="before: blx04 job 366 (tree 51a4e808fa4c)",
            after=P + "/flicker-17/join-fix/new.mp4", after_label="after: blx04 job 707 (tree 1f60777b73a1)",
            seeds="44 only", shape="1344x768, 243 frames, 24 fps", tree="51a4e808fa4c against 1f60777b73a1", date="before 00:04 PST 12-03; after 12-05", box="blx04 jobs 366, 707", export="one export for both (task #1299)",
            noise="same request and noise (66c38c4a09d805db); the latents are byte-equal", like=True, differs="only the join code; no switch exists, so 'before' is the old tree's clip"),
  diffs=[(P + "/flicker-17/join-fix/job366-diff.mp4", "before diff"), (P + "/flicker-17/join-fix/new-diff.mp4", "after diff")],
  crops=[(P + "/decode-joins/strips-1397-s44-F68-leaves.png", "leaves strip around the join at frame 68 (task #1397)")],
  extra=[],
  numbers=[("clip", "fade-frame step over the float join: leaves / grid / sign"),
           ("before (job 366)", "+0.267 / +0.305 / +0.126"), ("after (job 707)", "+0.038 / +0.044 / +0.016"),
           ("still-area chunk step that remains, ours against TT Console", "0.34-0.49 grey against 0.11-0.17 (task #1397: 'the model's own under one export')")],
  numbers_src="tt-project/t1299/verdict.txt; " + P + "/decode-joins/RULE-ENCODE.txt",
  seen="tt-project/t1299/verdict.txt: 'The look, read by an AI (Claude) from stills; no person has looked and nobody watched the videos.'",
  seconds="No cost. (The 32 px overlap beside it saves 0.22 s a clip: decode 1.29 to 1.11 s.)", card="Not a model setting.",
  unknown="Seeds 42 and 43 were not rendered for this pair, and it cannot be re-rendered by a switch. Our remaining chunk step on still areas is 2-3 times TT Console's.",
 ),
 dict(
  id="pulse", name="Pulse: every 4th frame changes more (sign text and leaves)",
  models="ErosMax (and LightX2V), all recipes",
  status="none", status_text="No fix yet. The pulse sits in the latents (the model's own output), not in the VAE decode; all seven decode-side filters missed.",
  fix="None. More forwards or two passes lower it a little; latent smoothing arms lz25/lz50 read 1.79/1.70 against 1.874.",
  commits=[], switch="-", served="-",
  rule=P + "/erosmax-wobble-pulse/RULE-PULSE.txt; " + P + "/erosmax-pulse-filter/RULE-DECODE.txt, RULE-FILTER.txt",
  rule_verdict="RULE-PULSE: 'VAE's decode 0.00, latents 1.00'. RULE-FILTER / RULE-DECODE: no filter passes (tasks #1377, #1383).",
  pair=dict(before=P + "/erosmax-pulse-filter/pairs/s44-unfiltered-vs-A375.sign4x.mp4", before_label="left: unfiltered | right: filter A375 (sign at 4x, one file)",
            after=None, after_label="", seeds="44, 42, 43", shape="sign window at 4x", tree="not recorded", date="not recorded", box="blx04", export="not recorded",
            noise="not recorded", like=False, differs="trees, jobs and noise are not recorded for these pairs"),
  diffs=[], crops=[(P + "/erosmax-pulse-filter/crops-textonly-s44.png", "sign crops, seed 44")], extra=[],
  numbers=[("clip", "pulse ratio R on the sign text"),
           ("ErosMax seed 44", "1.874 (1.53 with the VAE's share removed)"), ("ErosMax seeds 42/43/44 (task #1397)", "1.77/1.79/1.76"),
           ("TT Console seed 44 (not like for like)", "1.11"), ("Chili seed 44", "1.21")],
  numbers_src=P + "/erosmax-pulse-filter/verdict.json; " + P + "/erosmax-wobble-refs/ANSWER.txt",
  seen="'No person has watched the pairs: the look is the user's.'",
  seconds="-", card="-", unknown="The cause inside the model; whether the authors' code on CPU shows it too.",
 ),
 dict(
  id="darkening", name="Darkening after the first frames (frame 0 and the frames after it sit under the start picture)",
  models="LightX2V (h3-fast, 4 forwards) and HyperFlow (8 forwards), start-picture clips",
  status="served", status_text="Partial fix on ltx-rt and served (it is the default): the VAE encoder runs in float32. It lifts highlights by about 1 grey level; the shadows stay 2.4 under, so by its own rule it is 'partial, not FIXED'.",
  fix="The start picture is encoded by the VAE encoder in float32 instead of bf16; with it, full attention and no low-res stage as defaults for LightX2V and HyperFlow.",
  commits=[("07d96d4d2f21", "12-02 04:09 PST", "VAE encoder in float32"), ("e1d48ddcc360", "12-02 00:46 PST", "LightX2V: dense attention, hifi matmul"),
           ("81d383b479ef", "12-01 23:16 PST", "HyperFlow: dense attention at full size")],
  switch="off: H3_VAE_ENCODER_BF16=1 (the encoder); H3_SOL_ATTN=1, MINIMAX_H3_LOWRES_STEPS=2 (the attention defaults)",
  served="Yes. " + H3PY + " never sets H3_VAE_ENCODER_BF16 and sends H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0 (l.171). Serving also matches frame-0 luma (l.1382-1383, 1530) and pins frame 0 (l.1394).",
  rule=P + "/darkening/RULE.txt",
  rule_verdict="Landed on a MISS of its rule: 'partial, not FIXED by RULE' (shadows -2.4 against a 2.0 bar).",
  pair=dict(before=P + "/darkening/clips/lx-ex4s-10-f4-a-s44.mp4", before_label="before: bf16 encoder (tree e1d48ddcc360, job 132)",
            after=P + "/darkening/clips/lxe-ex4s-10-f4-a-s44.mp4", after_label="after: float32 encoder (tree 08063d8f1f23, job 153)",
            seeds="44 only", shape="1344x768, 243 frames, 24 fps", tree="e1d48ddcc360 against 08063d8f1f23 (= e1d48ddcc360 + the float32 encoder)", date="03:13 and 05:26 PST 12-02", box="blx04 jobs 132, 153", export="x264 veryfast crf 17, both",
            noise="3cf73970d8b8d41b, equal", like=True, differs="only the encoder's number format"),
  diffs="make",
  crops=[], extra=[(P + "/darkening-proof/clips/lx-ex4s-10-f4-a-s44.mp4", "the landed head's repeat (job 233, 07d96d4d2f21)")],
  numbers=[("clip", "mean luma offset against the picture f0/8/24/120", "frame-0 line", "at luma 30 / 220", "PSNR frame 0"),
           ("before (bf16 encoder)", "-1.78/-0.48/-1.03/-2.29", "0.860x+14.0", "-1.9 / -1.6", "36.9"),
           ("after (float32 encoder)", "-1.40/+0.03/-0.63/-2.21", "0.869x+13.3", "-2.4 / -0.4", "37.2"),
           ("TT Console LightX2V whole-frame luma f24/f120 (not like for like)", "s44 -1.9/-4.1; s42 -1.5/-2.3; s43 -1.7/-2.6", "", "", "")],
  numbers_src=P + "/darkening/device-lx.json, device-lxe.json; Console: " + CB + "/b4/page/method.txt l.16-18",
  seen="Task's read (an AI, sheets): 'Looked at lxe a and lxe b beside lx a: frame 0 looks like the start picture, not visibly darker at sheet scale'.",
  seconds="VAE encode 0.10 s against 0.07 s (+0.03 s a clip).",
  card="LightX2V and HyperFlow cards run dense attention in fp32/bf16 on GPU; the HyperFlow card calls Sol-Attn 'optional and off by default'. Ours after the fix: dense, full size, float32 picture encode.",
  unknown="Seeds 42 and 43 (this task renders them with the switch); the remaining 1.4-2 levels read as the model's own (the authors' code on CPU drops 1.40 too); float32 was not shown on HyperFlow alone.",
 ),
 dict(
  id="dark-ref", name="Dark LightX2V reference clip past 124 frames",
  models="LightX2V reference-picture jobs (h3-fast-r2v) longer than 124 frames",
  status="none", status_text="No fix in the tree: the model's own (the authors' code in fp32 on CPU at 158 frames is 'DIM TOO (as dim as the device)'). Serving lifts such clips after the render.",
  fix="Serving-side workaround only: the reference lift (gamma on luma and a chroma gain) when frame 0 is 25-60 levels under the pictures.",
  commits=[], switch="serving: off with /etc/ltx-host/ref-lift-off, LTX_REF_LIFT=0 or 'nolift'",
  served="The lift is in " + H3PY + " l.1622-1650, only for h3-fast-r2v jobs (l.1641).",
  rule=P + "/lx-ref-dark/cpu/TABLE-CPU.txt (task #1296)", rule_verdict="Model's own: CPU 158 frames mean luma 84.0, device 78.7; at 124 frames CPU 110.3, device 110.2; the pictures 125.05.",
  pair=dict(before=P + "/lx-ref-dark/cpu/clips/cpu124-crf17.mp4", before_label="authors' code on CPU, 124 frames (bright)",
            after=P + "/lx-ref-dark/cpu/clips/cpu158-crf17.mp4", after_label="authors' code on CPU, 158 frames (dark)",
            seeds="one", shape="see the task", tree="authors' code", date="task #1296", box="CPU", export="crf 17", noise="-", like=False, differs="this pair shows the fault in the authors' own code, not a fix"),
  diffs=[], crops=[], extra=[(P + "/lx-ref-dark/shift/ours.mp4", "ours on the device, 158 frames (job 477)")],
  numbers=[("clip", "mean luma"), ("CPU 124 frames", "110.3"), ("device 124 frames", "110.2"), ("CPU 158 frames", "84.0"), ("device 158 frames", "78.7"), ("the reference pictures", "125.05")],
  numbers_src=P + "/lx-ref-dark/cpu/TABLE-CPU.txt",
  seen="'About 20 frames at each end follow the pictures, the frames between sit at 65 to 69'.",
  seconds="-", card="-", unknown="Whether serving's lift was judged on clips; no before/after pair of the lift is on blx04.",
 ),
 dict(
  id="first-frames", name="First frames against the start picture (luma and sharpness)",
  models="LightX2V, HyperFlow; ErosMax",
  status="none", status_text="No fix in the tree for the drop ('nothing on the ltx-rt head is ours to fix'): the authors' code drops as much. Serving pins frame 0 to the picture and matches its luma.",
  fix="Serving-side: frame 0 is replaced by the start picture and faded over 4 frames; luma matched. In the tree an opt-in hold of the first latent exists (MINIMAX_H3_FIRST_LATENT_HOLD=1); serving does not send it.",
  commits=[("4d6c36168b41", "12-01 11:30 PST", "first-latent hold (opt-in)"), ("20329abe121d", "12-01 11:47 PST", "its follow-up")],
  switch="opt-in: MINIMAX_H3_FIRST_LATENT_HOLD=1",
  served="Pin: " + H3PY + " l.1394, 1819, 1846 (PIN_HANDOFF_FRAMES=4); luma match l.1382-1383, 1530.",
  rule=P + "/lx-frame0-pin/RULE-PIN.txt; " + P + "/first-frame-drop/REPORT.txt",
  rule_verdict="RULE-PIN: 'The pin stays ... 0 of 3 seeds vote to drop it'.",
  pair=dict(before=P + "/lx-frame0-pin/exports/v13-s44-nopin.mp4", before_label="no pin (the model's own frame 0)",
            after=P + "/lx-frame0-pin/exports/v13-s44-pin.mp4", after_label="pinned (the task tested an 8-frame hand-off; serving now uses 4)",
            seeds="44, 42, 43", shape="1344x768", tree="serving's export step on one render", date="03:47 PST 12-05", box="blx04", export="the export is the difference", noise="the same rendered frames", like=True, differs="only the pin"),
  diffs=[(P + "/lx-frame0-pin/page-s44/d-nopin.mp4", "no-pin diff"), (P + "/lx-frame0-pin/page-s44/d-pin.mp4", "pin diff")],
  crops=[(P + "/lx-frame0-pin/page-s44/crops-fur-2x.png", "fur at 2x")], extra=[(P + "/lx-frame0-pin/page-s44/v-Console.mp4", "TT Console, seed 44")],
  numbers=[("clip", "frame-0 detail (seeds 44/42/43)", "f8/f0 detail", "raw frame-0 level"),
           ("pinned", "1.04-1.05", "1.45/1.59/1.54", ""), ("not pinned", "1.21/1.15/1.20", "1.25/1.43/1.35", "-1.38/-1.82/-1.53"),
           ("TT Console (not like for like)", "1.34", "", ""),
           ("frame-0 drop, CPU against device", "LightX2V -1.40 / -1.56; HyperFlow -2.07 / -2.50", "", "tt-metal main: 2.90 and 3.36")],
  numbers_src=P + "/lx-frame0-pin/ANSWER.md; " + P + "/first-frame-drop/REPORT.txt",
  seen="'the pin's 8-frame hand-off leaves a faint outline of the picture (the edge of the mouth) standing still over frames 1-4'.",
  seconds="-", card="-", unknown="The pin at serving's present 4 frames was not judged by a task.",
 ),
 dict(
  id="head-dip", name="Head dip in frames 1-8",
  models="ErosMax two-pass (8+3) start-picture clips",
  status="none", status_text="No fix yet. The only arm that stops the dip freezes the animal; the best candidate left (a 5/6-size small pass, +4.1 s) has low odds.",
  fix="None. Tried: clean key frame ('NOT THE FIX', task #1356); full hold of the first latent (variant A, task #1369, tag archive/t1369-hold-full-forwards): the head still drops 13 and 10 px on seeds 43 and 44, with 7% less fur detail at frame 8.",
  commits=[], switch="-", served="-",
  rule=P + "/head-dip-rate/RULE-HOLD.txt; " + P + "/head-dip/RULE-DIP.txt", rule_verdict="'no arm holds both R1 and R7'.",
  pair=dict(before=P + "/head-dip-rate/hold-A/clips/v1t-ex4s-10-f8-2p-s44.mp4", before_label="as served (8+3 LCM)",
            after=P + "/head-dip-rate/hold-A/clips/v1t-ex4s-10-f8-2l-s44.mp4", after_label="variant A: full hold (abandoned)",
            seeds="44 (42, 43, 49, 50 measured)", shape="1344x768, 243 frames", tree="9c0abb1b68b5", date="15:48-15:51 PST 12-05", box="blx04 jobs 069, 070", export="one export", noise="same noise", like=True, differs="only the hold"),
  diffs=[], crops=[], extra=[(P + "/head-dip-rate/pairs-A/1280/lcm-s44-served-left-A-right.mp4", "side by side served | A, seed 44")],
  numbers=[("arm", "head drop in px, seeds 42/43/49/44/50"), ("served", "0 / 13 / 0 / 13 / 1"), ("variant A", "0 / 13 / 0 / 10 / 1"), ("TT Console seeds 42/43/44 (not like for like)", "9 / 6 / 6")],
  numbers_src=P + "/head-dip/TABLE-DIP.txt; " + P + "/head-dip-rate/DECISION-INPUT.txt",
  seen="'the only arm that stops the duck does it by freezing the animal'.",
  seconds="14.71 s against 14.32 s.", card="-", unknown="Whether the 5/6-size small pass removes it (not rendered).",
 ),
 dict(
  id="chain-joins", name="Flashes where chained first+last clips join",
  models="LightX2V and old Eros stream chains",
  status="nofault", status_text="No flash found: 'Nothing serving does ... adds ghosting, flashes or shimmer.' A different fault shows on long chains: detail builds up clip by clip; serving softens the carried frame for it.",
  fix="For the detail build-up: serving keeps 65% of the carried frame's detail (CHAIN_DETAIL_KEEP h3-fast 0.65, CHAIN_BLUR_PX 2.0). No tree fix; task #1220's level 0.85 pick is not sent.",
  commits=[("ab1329921b92", "12-05 06:17 PST", "key frames encoded in one pass (conditioning unchanged)")],
  switch="serving's own settings (h3.py l.325-329)", served="Yes (serving's own remedy).",
  rule=P + "/lightx2v-stream-chain/RULE.txt", rule_verdict="NO fault: 'no brightness flash within 8 frames of a join'.",
  pair=dict(before=P + "/lx-chain-runaway/pairs/join78-as-served_vs_level085.mp4", before_label="left: as served | right: level 0.85 (one file, join of clips 7 and 8)",
            after=None, after_label="", seeds="one chain", shape="see the task", tree="see the task", date="task #1220", box="blx04", export="one", noise="chain", like=True, differs="only the carried frame's level"),
  diffs=[], crops=[], extra=[(P + "/lightx2v-stream-chain/pair-stream-chain-lightx2v.mp4", "the 4-clip chain, LightX2V"), (P + "/lightx2v-stream-chain/pair-stream-chain-h3-10eros.mp4", "the 4-clip chain, old Eros")],
  numbers=[("measure", "value"), ("join step with the pin, x median frame change", "2.0 to 1.4"),
           ("detail D along 8 clips, as served", "1.45 2.08 2.66 3.38 3.90 4.42 4.57 4.71"), ("with level 0.85", "1.45 ... 1.48"),
           ("HyperFlow chain D, clips 1 to 8", "1.02 to 1.74 (LightX2V 1.40 to 5.24); luma 121.4 to 98.0")],
  numbers_src=P + "/lightx2v-stream-chain; " + P + "/lx-chain-runaway; " + P + "/hyperflow-chain8",
  seen="Task #1216: 'Clip 8: letters slightly crisper with a pink edge, no bright halos.'",
  seconds="-", card="-", unknown="Joins on first+last chains at seeds 42 and 43; the HyperFlow chain darkens (121 to 98) with no verdict over clips 5-8.",
 ),
 dict(
  id="hyperflow", pair_is_not_the_fix=True, name="HyperFlow sharpness and flicker against tt-metal main, Parshwa's branch and the authors' code",
  models="HyperFlow (h3-hyperflow, 8 forwards), start-picture clips",
  status="served", status_text="Fix on ltx-rt and served: dense attention at full size is the default. No before/after pair of that fix from one noise was on disk; this task renders it. What is left: the served arm flickers 5-6% more than all-speed-defaults-off at 4 s (task #1419 holds it).",
  fix="Every HyperFlow forward runs dense attention at full resolution (before: forwards 4-8 sparse, and the first 2 forwards of a 10 s clip at 896x512).",
  commits=[("81d383b479ef", "12-01 23:16 PST", "HyperFlow default: dense attention, full resolution")],
  switch="off (the old preset): H3_SOL_ATTN=1 with MINIMAX_H3_LOWRES_STEPS=2, MINIMAX_H3_LOWRES_SCALE=2/3",
  served="Yes: serving sends H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0 (" + H3PY + " l.171); its export adds sharpen 0.2 (l.311) and hqdn3d (l.316).",
  rule="tt-project/t1419/RULE (22:47 PST 12-06) for the remaining gap; the fix itself landed with no rule verdict (" + P + "/hyperflow-default/README: 'No measure here is a verdict on shimmer.')",
  rule_verdict="No verdict on record for the fix. Task #1419's rule is not yet judged: its main and Parshwa clips are blx04 jobs 458 and 460 (queued); the authors' code is task #1420 (queued).",
  pair=dict(before=D1419 + "/clips/hfs-ex4s-n243-f8-a-s44-raw.mp4", before_label="S: as served today (dense default)",
            after=D1419 + "/clips/hfo-ex4s-n243-f8-a-s44-raw.mp4", after_label="O: every speed default off (a test arm)",
            seeds="44, 42, 43", shape="1344x768, 243 frames, 24 fps", tree="3170ed33b257", date="23:10-23:25 PST 12-06", box="blx04 jobs 450, 449", export=RAW,
            noise="3cf73970d8b8d41b (s44), 8373e3a61427c5c3 (s42), 43ac775f2b95f8c3 (s43), equal across arms", like=True, differs="only the speed defaults; this is the gap that is left, not the fix's before/after"),
  diffs=[(D1419 + "/clips/hfs-ex4s-n243-f8-a-s44-diff.mp4", "S diff"), (D1419 + "/clips/hfo-ex4s-n243-f8-a-s44-diff.mp4", "O diff")],
  crops=[(D1419 + "/crops/fur-n243-s44.jpg", "fur, seed 44")], extra=[],
  numbers=[("clip (10 s, 3 seeds)", "flicker sign/leaves/fur", "fur detail f8/24/120", "device s/clip"),
           ("S as served, raw", "0.19/0.18/0.63", "1.84/1.79/2.00", "20.7"), ("S with serving's filter", "0.13/0.14/0.59", "2.34/2.26/2.51", ""),
           ("O speed defaults off", "0.18/0.17/0.76", "1.84/1.89/1.88", "31.6"), ("front-door HyperFlow", "0.13/0.13/0.77", "2.24/2.12/2.59", "20.9-22.7"),
           ("TT Console LightX2V (not like for like)", "0.73/0.42/2.07", "2.39/2.45/2.31", ""), ("Chili", "2.51/2.36/3.78", "0.90/1.06/1.75", "")],
  numbers_src=D1419 + "/note-stage0-n243.txt (task #1419)",
  seen="Task #1419 (an AI): 'I looked at the 2x fur crops ... diff video (black on the background in both)'.",
  seconds="20.7 s a 10 s clip as served (8 full forwards); 31.6 s with every speed default off. The 8.0 s line is for the 4-forward stream clip, not this job.",
  card="Card (huggingface.co/VideoRebirthAI/hyperflow): 8 forwards on 9 sigma points, dense attention; 'NVIDIA Sol-Attn sparse attention, optional and off by default'; no low-res pass or upscaler. Ours after the fix: the same; serving adds sharpen 0.2 and a temporal filter in the export.",
  unknown="Against main, Parshwa's branch and the authors' code: not yet judged (tasks #1419, #1420).",
 ),
]

# What each fault with no 'after' clip (or an incomplete pair) waits for. Update of 01:45 PST 12-07.
WAITS = {
 "stream-blur": "The candidate's clip exists. A fix waits for task #1422: blx04 job 470 (50-step and all-off arms) and an arm that removes the eye fringe (3+2 or 4+1).",
 "erosmax-soft": "Nothing: the pair is on disk for 3 seeds.",
 "olderos-soft": "No 'after' clip: it waits for task #1424's verdict (per-switch arms and the crop judgement; its last run timed out) and for task #1417's card render on exabox (stuck).",
 "mystic-fur": "Nothing for the pair. Serving it waits for a fix of the near-copy frame on seed 44.",
 "mystic-bg": "No 'after' clip: it waits for task #1418's prompt arms in blx04's device line (jobs 486 and 472).",
 "mystic-shimmer": "Nothing: no fault found on the pinned clips.",
 "sign-shimmer": "No 'after' clip for one-pass and stream jobs: no arm is in the line; the two-pass cell's pair is in the ErosMax row.",
 "chunk-join": "Seeds 42 and 43: no switch turns the fix off, so they would need a build of the old tree (not done; the spec rules it out).",
 "pulse": "No 'after' clip: nothing is in the line. Every decode-side filter missed; it waits for a new idea on the model side.",
 "darkening": "Seeds 42 and 43 wait for this task's blx04 job (the encoder switch off and on, same noise).",
 "dark-ref": "No 'after' clip on blx04: the lift runs on serving's side, and this project does not render through a serving box.",
 "first-frames": "Nothing: the pin pair is on disk; no tree fix is planned (the authors' code drops as much).",
 "head-dip": "No 'after' clip that passes: the 5/6-size small pass was never rendered (odds low, +4.1 s); no task holds it.",
 "chain-joins": "Nothing: no flash found.",
 "hyperflow": "The fix's own before/after from one noise waits for this task's blx04 job. Main and Parshwa's branch wait for blx04 jobs 458 and 460 (task #1419); the authors' code for task #1420 (queued).",
}

# What this task itself saw on the frames it made (stills of the diff videos, 2x crops, whole-frame sheets), read
# 01:55-02:15 PST 12-07 by the worker of task #1428 (an AI reading stills at reduced size; no person has looked).
# Where the frames do not show what the numbers say, it is said here.
LOOKED = {
 "stream-blur": "Not looked by this task: no new media made; the sentence above is from task #1422's own page.",
 "erosmax-soft": "Looked (stills only, seed 44): whole frames at 0, 120 and 242, sign and leaves crops at 120-122 and diff stills at 24, 60 and 120. "
                 "Both arms keep the wall sign and the shelf to the end and look nearly the same on stills; the price-tag digits read differently in the two arms. "
                 "The measured gain (sign flicker 1.71 to 0.37) is a change over time and does not show on single stills: play the diff videos to judge it. "
                 "So the numbers are the task's own, not confirmed by my stills.",
 "olderos-soft": "Not looked by this task: no new media made.",
 "mystic-fur": "Looked (stills only, seed 44): the head crops at 8, 24 and 120 do not show the 'after' arm as clearly sharper (at frame 8 it looks a little softer). "
               "The whole frames show both arms repaint the background: the Greenfield wall sign is there at frame 0 and gone at 120 and 242 in both, replaced by plant shelves. "
               "Diff stills: the 'before' arm's wall text still changes at 24, 60 and 120; the 'after' arm's whole wall changes at 24 and is still at 60 and 120. "
               "So on this seed the fur gain is not confirmed by my stills, and the background fault (next row) is in both clips.",
 "mystic-bg": "Looked only through the Mystic fur pair above (seed 44): both of its arms lose the wall sign by frame 120. No new media made for this row.",
 "mystic-shimmer": "Not looked by this task: no new media made.",
 "sign-shimmer": "Looked (stills of the task's own window clips at 120-122): the one-pass clip shows more change around the letters than the two-pass clip, "
                 "in line with 0.455 against 0.273. The two clips were exported differently (sharpened against raw), so this is not a like-for-like pair.",
 "chunk-join": "Not looked by this task: no new media made.",
 "pulse": "Not looked by this task: no new media made.",
 "darkening": "Looked (stills only, seed 44): whole frames at 0, 120 and 242, head crops at 0, 8, 24 and 120 and diff stills. The two arms look alike by eye; "
              "the fix is a brightness offset of a few grey levels that stills at this size do not show. The numbers are the task's own.",
 "dark-ref": "Not looked by this task: the clips are not on blx04.",
 "first-frames": "Not looked by this task: no new media made.",
 "head-dip": "Looked (stills only, seed 44): head crops at frames 0 to 8 look alike in both arms. On the diff still at frame 2 the hold arm's hedgehog changes much less "
             "than the served arm's (it is held); at 4 and 8 the two are alike. This agrees with the task's verdict that the hold arm does not remove the dip.",
 "chain-joins": "Not looked by this task: no new media made.",
 "hyperflow": "Not looked by this task yet: the fix's own before/after pair is not rendered.",
}


# =============================================================================================
# Update of 02:23 PST 12-07 (coordinator update for order o569; user message ids 3613 and 3618).
# Patches by fault id, so the rows above stay as they were first posted (01:58 PST).
# =============================================================================================
SC = P + "/sharp-chili"
FHF = P + "/fast-hyperflow"
MC = P + "/mystic-chili"
OE = P + "/blur-olderos/regress"
GRAIN = " [rewards grain]"
GRAIN_NOTE = ("Fur detail is the Laplacian variance of the head window against the start picture. It rewards fine grain "
              "(noise and serving's sharpen raise it) and it ranked Chili last, though the user reads Chili as the sharper "
              "clip. So every fur-detail column is marked 'rewards grain', and no arm is called sharper on that number alone. "
              "Task #1430 builds an edge measure to replace it.")
CHILI_NOTE = ("Chili's camera does not stay still, so its diff videos and flicker numbers show camera motion, not shimmer "
              "(user, message id 3613). They are shown here, but not compared with ours as shimmer.")
USER_READ = ("The user's read of the chat agent's still-camera page (message id 3613, about 02:10 PST 12-07): the clips are "
             "greatly improved and the darkening is mostly gone; HyperFlow looks great, better than Chili; LightX2V looks "
             "good; the eros clips still blur, the fast mode most, and shimmer most on the old recipe; Chili is sharper. "
             "Two rows follow from it: sharpness against Chili, and HyperFlow speed for streaming.")
CONSOLE_FUR = CONSOLE_FUR + " The fur-detail number rewards grain: no arm is called sharper on it alone."

_BY = {f["id"]: f for f in FAULTS}
for _f in FAULTS:
    if _f["numbers"]:
        _h = _f["numbers"][0]
        _f["numbers"][0] = tuple(c + GRAIN if ("detail" in c and GRAIN not in c) else c for c in _h)

# --- stream clips at 4 forwards: the fast recipe against 5 full steps and against 50 steps -------------------
_f = _BY["stream-blur"]
_f["status_text"] = ("No fix yet. Candidate: 3 small + 1 refine (arm F). It misses its rule on flicker against 5 full steps, "
                     "and on flicker, luma and background against the 50-step clip; the user reads the fast mode as the "
                     "most blurred of the eros clips (message id 3613).")
_f["numbers"].insert(4, ("50 steps (v1n, 49 forwards; seeds 44, 42)", "0.93/1.06/1.41", "0.66/0.16/0.11", "-1.43/-1.59/-1.56", "0.76", "-"))
_f["rule_verdict"] = ("MISS. " + FVF + "/TABLE.txt l.197-204 (table of 02:04 PST 12-07): 'F against 5, mean of seeds 44,42,43: "
                      "P1 detail holds (+0.04/+0.27/+0.21); P2 flicker MISSES (fur/sign/leaves +9.7%/-14.0%/+2.7%); P3 luma "
                      "holds; P4 background holds'; 'F against 50, mean of seeds 44,42: P1 detail holds (+0.19/+0.44/+0.21); "
                      "P2 flicker MISSES (+61.8%/+184.4%/+254.5%); P3 luma MISSES (+4.41/+4.48/+4.35); P4 background MISSES'. "
                      "The look (P5) also misses on the eyes. P1 is the fur-detail number, which rewards grain: F's higher "
                      "reading does not show it is sharper (the user reads it as the most blurred).")
_f["seen"] = (_f["seen"] + " The user (message id 3613): 'the eros ones do have some blurring, especially fast mode'. The two reads "
              "differ; the fur-detail number sides with the first and is not trusted for it.")
_f["unknown"] = ("The speed-defaults-off arm (TABLE.txt's section 'speed defaults: O against S' is still empty) and VBench for F "
                 "and 5; whether 3+2 or 4+1 removes the eye fringe; which serving boxes run 3+1; why the 4-forward clips sit "
                 "4.4 grey levels under the 50-step clip and flicker 1.6 to 3.5 times as much.")
WAITS["stream-blur"] = ("The candidate's clip exists. A fix waits for task #1422 (the speed-defaults-off arm, and an arm that "
                        "removes the eye fringe: 3+2 or 4+1) and for task #1430's edge measure, since the fur number cannot "
                        "judge the blur the user sees.")

# --- ErosMax start-picture clips ------------------------------------------------------------------------
_f = _BY["erosmax-soft"]
_f["status_text"] = ("Fix on ltx-rt and served for one cell (8-step start-picture job, 1344x768, boxes f301 and f302). It removes "
                     "the shimmer and the background repaint. It does not fix the softness: the user still reads the eros clips "
                     "as blurred against Chili (message id 3613); that is the row 'sharpness against Chili'.")
_f["unknown"] = ("Where the picture loses sharpness against Chili and TT Console (task #1430); the head dip is unchanged by it; "
                 "768x1344 is not in the default.")

# --- old Eros: as served against every speed switch off ------------------------------------------------------
_f = _BY["olderos-soft"]
_f["status_text"] = ("No fix yet. The speed switches do not soften it: as served and with every speed switch off read alike "
                     "at 4 s on 3 seeds, both at about half of TT Console's fur detail at frames 8 and 24. The card's own CPU "
                     "clip is as smooth, so on the evidence so far the softness is the model's own. The user reads it as the "
                     "clip with the most shimmer (message id 3613).")
_f["pair"]["after_label"] = "O: every speed switch turned off (not a fix: the test arm of task #1424)"
_f["pair"]["differs"] = "only the speed switches"
_f["numbers"] = [
    ("arm", "fur detail" + GRAIN, "note"),
    ("served, 10 s first+last, 10 seeds", "1.15/1.36/1.24 (f8/24/120)", "olderos-decision/BREAKDOWN.txt"),
    ("S as served, 4 s start picture, 3 seeds", "1.146/1.298/2.481 (f8/24/96)",
     "0.48 and 0.53 of TT Console at frames 8 and 24; flicker fur/sign/leaves on seed 44: 5.16/3.03/1.80"),
    ("O every speed switch off, 4 s, 3 seeds", "1.194/1.390/2.622 (f8/24/96)",
     "+0.05/+0.09/+0.14 on S: the switches do not soften it; flicker on seed 44: 5.40/3.05/1.94"),
    ("S as served, 10 s start picture, seed 44", "0.75/0.88/1.35, f120 1.47", "O on the same noise: 0.67/1.00/1.42, f120 1.58; O against S 23.3 dB, PCC 0.922"),
    ("card recipe on CPU", "1.00/1.52 (f8/24)", "cardref/table.txt"),
    ("TT Console LightX2V, same 3 seeds (not like for like)", "2.39/2.45/2.69 (f8/24/96)", "another model and its own noise; flicker on seed 44: 1.00/0.15/0.16"),
]
_f["numbers_src"] = OE + "/table.txt (task #1424, the rows of 12-07); " + P + "/blur-olderos (tasks #1332, #1367, #1412)"
_f["crops"] = [(OE + "/sheets/fur-s44-SO.png", "fur, seed 44: start picture, S, O, TT Console at frames 8, 24, 96 and one diff frame"),
               (OE + "/sheets/fur-s42-SO.png", "the same, seed 42"), (OE + "/sheets/fur-s43-SO.png", "the same, seed 43")] + _f["crops"][1:]
_f["extra"] = [(p, l.replace("; numbers not read yet", "")) for p, l in _f["extra"]]
_f["unknown"] = ("Task #1424's verdict by its own rule (its crop judgement is not on record); whether the November encode explains "
                 "the user's memory (same clip: 1.04/1.29/1.73 under ultrafast crf 20 against 0.745/0.897/1.337 today); the card's "
                 "RTX x1.2 step was never run; whether an edge measure (task #1430) ranks it differently.")
WAITS["olderos-soft"] = ("No 'after' clip: no arm sharpens it. The speed switches are ruled out (task #1424's rows of 12-07); it "
                         "waits for task #1417's card render on exabox (stuck) and for task #1430's walk of the picture path.")
LOOKED["olderos-soft"] = ("Looked (task #1424's sheet of seed 44, stills): S and O look the same at frames 8, 24 and 96, both with "
                          "smooth fur; TT Console's chest shows separate strands. This agrees with the rows: the speed switches "
                          "do not soften it. The diff frame (frame 9 minus 8) shows the animal moving in all three, no more.")

# --- Mystic ----------------------------------------------------------------------------------------------
_f = _BY["mystic-fur"]
_f["status"] = "partial"
_f["status_text"] = ("Partial, on ltx-rt, NOT served. The 4 + 3 Euler cell holds on seeds 42 and 43 but misses the first-second "
                     "fur on seed 44 (chest fur over frames 6, 12, 24: 0.76 against Chili 0.93 and 0.92/1.40 on seeds 42/43). "
                     "Serving runs Mystic as one pass (two passes were dropped for a near-copy frame, task #1407).")
_f["numbers"] += [
    ("chest fur, mean of frames 6/12/24 (task #1418, FUR-0200)" , "H4x seeds 44/42/43: 0.76/0.92/1.40", "", "H4x 0.386/0.522/0.382", "", "17.2/10.8/10.6 (seed 44 first, cold)"),
    ("the same, references (not like for like)", "Chili 0.93; TT Console 2.00; served export 1.11", "", "Chili 0.477/0.312/0.292", "", ""),
]
_f["numbers_src"] = (P + "/mystic-twopass/rows (task #1407); " + MC + "/rows/FUR-0200.txt and JOB472-h4x-4s.txt "
                     "(task #1418, blx04 job 472, tree f0920c13c067, rendered about 01:40-01:50 PST 12-07; chest window 290,530,100,80)")
_f["rule_verdict"] = (_f["rule_verdict"] + " Task #1418's rows of 12-07 add: the first-second chest fur on seed 44 misses too "
                      "(0.76 against 0.92 and 1.40 on seeds 42 and 43), so the row reads 'partial'.")
_f["unknown"] = ("Why seed 44 loses the first-second fur; the near-copy frame on seed 44 keeps two passes out of serving. "
                 "The chest-fur number is a detail number and rewards grain: it ranks Chili (0.93) under TT Console (2.00).")
WAITS["mystic-fur"] = ("The pair is on disk. A full fix waits for seed 44: the first-second fur miss and the near-copy frame "
                       "(task #1418 holds Mystic; task #1430 walks the picture path).")

_f = _BY["mystic-bg"]
_f["status_text"] = ("No fix yet, candidate in the line. Task #1418 (running) ruled out the sampler, Chili's 9-point grid and "
                     "shift 10. Its job 472 is read: as served, seed 44 still cuts the wall away (whole-frame change 28.5 at "
                     "frame 102, kept_min 0.187); the 4 + 3 Euler cell keeps more on seed 44 (0.386) but less on seed 43 (0.382 "
                     "against 0.54). Its prompt arms (plant-shelving clause cut; a locked-off tripod sentence; both) still "
                     "wait in blx04's device line (job 486).")
_f["numbers"] = [
    ("clip", "kept_min seeds 44/42/43", "note"),
    ("Mystic as served (delivered)", "0.297/0.613/0.589", ""),
    ("Mystic S raw (12-06)", "0.200/0.607/0.553", "cut at frame 101 to 102: whole-frame change 28.5"),
    ("Mystic S raw (job 472, 12-07)", "0.187/0.598/0.540", "largest whole-frame change 28.5 at frame 102 (seed 44); 4.7 and 5.9 on seeds 42, 43"),
    ("Mystic H4x 4+3 Euler (job 472, 12-07)", "0.386/0.522/0.382", "more kept on seed 44, less on seed 43"),
    ("Mystic pinned first+last (arm Sk)", "0.752/0.667/0.748", "the last picture holds the wall"),
    ("Chili", "0.477/0.312/0.292", "its camera moves, so its kept_min is low for that reason; largest whole-frame change 8.4"),
]
_f["numbers_src"] = MC + "/rows (task #1418): JOB472-h4x-4s.txt, JOB472-pinnedK.txt"
_f["diffs"] = [(p, (l + " (camera motion, not shimmer)") if "Chili" in l else l) for p, l in _f["diffs"]]
_f["unknown"] = "The cause. Whether a prompt arm removes it (job 486 not yet read)."
WAITS["mystic-bg"] = "No 'after' clip: it waits for task #1418's prompt arms in blx04's device line (job 486)."

_f = _BY["mystic-shimmer"]
_f["status_text"] = ("No flicker fault found on the pinned clips. The earlier line 'ours flickers less than Chili's' is withdrawn: "
                     "Chili's camera moves, so its diff video and flicker numbers show camera motion, not shimmer (user, message "
                     "id 3613). What can be said: on the pinned first+last clips our still regions stay still (the diff is "
                     "black outside the animal). The user still sees some shimmer on the eros clips and on Chili.")
_f["rule_verdict"] = ("Task #1418's flicker lines hold against Chili on the first+last clips, but the comparison is not a fair "
                      "shimmer test: Chili's numbers carry its camera motion.")
_f["numbers"] = [
    ("clip", "flicker sign/leaves/fur (3 seeds)"),
    ("Chili first+last (camera motion, not shimmer)", "2.58/1.51/3.19"),
    ("ours as delivered", "0.30/0.19/0.71"),
    ("ours raw, pinned (arm Sk, job 472)", "2.46/1.18/1.84"),
    ("TT Console LightX2V first+last (not like for like)", "text 0.31/0.24/0.36 (s42/43/44); fur s44 1.39"),
]
_f["diffs"] = [(p, "Chili diff (camera motion, not shimmer)" if "Chili" in l else l) for p, l in _f["diffs"]]
_f["seen"] = (_f["seen"] + " The user (message id 3613): 'the diff view on chili is not shimmer, it's that the camera won't stay "
              "still.' So the outlines in Chili's diff frame are its camera, not flicker.")
_f["unknown"] = (_f["unknown"] + " Chili with a still camera (the user asked for it; not this task's work) is needed before "
                 "its shimmer can be compared with ours.")
WAITS["mystic-shimmer"] = ("Nothing for a pair. A fair comparison with Chili waits for a Chili clip whose camera stays still "
                           "(asked by the user in message id 3613).")

# --- no owner task yet ------------------------------------------------------------------------------------
_f = _BY["pulse"]
_f["status_text"] = "No fix yet, and no owner task yet. " + _f["status_text"][len("No fix yet. "):]
_f["numbers"] = [(r[0] + " (its camera moves)" if r[0].startswith("Chili") else r[0],) + tuple(r[1:]) for r in _f["numbers"]]
WAITS["pulse"] = ("No owner task yet. No 'after' clip and nothing in the line: every decode-side filter missed; it waits for a "
                  "new idea on the model side.")
_f = _BY["head-dip"]
_f["status_text"] = "No fix yet, and no owner task yet. " + _f["status_text"][len("No fix yet. "):]
WAITS["head-dip"] = ("No owner task yet. No 'after' clip that passes: the 5/6-size small pass was never rendered "
                     "(odds low, +4.1 s).")

# --- HyperFlow: what the fix changed, corrected -----------------------------------------------------------------
_f = _BY["hyperflow"]
_f["status_text"] = ("Fix on ltx-rt and served: every forward runs dense attention. The user reads HyperFlow as 'great, better "
                     "than chili' (message id 3613). The fix changed start-picture clips of 6 s or less (and text clips); the "
                     "10 s start-picture clip already ran dense before it, so the fix's own before/after pair is a 4 s clip, "
                     "in blx04's device line now (job 503). What is left: the served arm flickers 5-6% more than every speed "
                     "default off at 4 s (task #1419 holds it), and its speed (next row).")
_f["fix"] = ("Every HyperFlow forward runs dense attention at full size. Before commit 81d383b479ef the HyperFlow preset ran "
             "forwards 4-8 sparse (3 dense, then Sol attention without sinks) on start-picture clips up to 6 s and on text clips "
             "up to 10 s, and a text clip's first 2 forwards ran at 2/3 size. A 10 s start-picture clip was dense before and after.")
_f["switch"] = ("off (the old preset) on a start-picture clip of 6 s or less: H3_SOL_ATTN=1 (pattern dddsssss). The low-res "
                "cell was text jobs only; this task's driver renders start-picture requests, so no text-job pair comes from it.")
_f["numbers"] = [(r[0] + " (camera motion, not shimmer; the fur number ranks it last: rewards grain)" if r[0] == "Chili" else r[0],)
                 + tuple(r[1:]) for r in _f["numbers"]]
_f["unknown"] = (_f["unknown"] + " The fix's own pair at 4 s (blx04 job 503, not yet run). A text-job pair (the low-res cell): "
                 "not rendered by any task.")
WAITS["hyperflow"] = ("The fix's own before/after (4 s clip, H3_SOL_ATTN=1 against as served, seeds 44, 42, 43, same noise) "
                      "waits for blx04 job 503 of this task, submitted 02:32 PST behind about 14 jobs. Main and Parshwa's branch "
                      "wait for task #1419; the authors' code for task #1420.")
LOOKED["hyperflow"] = ("Not looked by this task yet: the fix's own pair is not rendered (blx04 job 503). The pair shown is "
                       "task #1419's as-served against every-speed-default-off clip, which is the gap left, not the fix.")

_f = _BY["darkening"]
_f["status_text"] = _f["status_text"] + " The user reads the darkening as 'mostly gone' (message id 3613)."
WAITS["darkening"] = ("Seeds 42 and 43, and seed 44 on today's tree, wait for blx04 job 504 of this task (the encoder switch "
                      "turned off, H3_VAE_ENCODER_BF16=1, against task #1419's as-served clips from the same noise), "
                      "submitted 02:33 PST behind about 14 jobs.")

# --- two new rows (user message id 3613) -----------------------------------------------------------------------
FAULTS.append(dict(
    id="sharp-chili",
    name="Sharpness against Chili (edges and fur softer than Chili's)",
    models="Mystic 0.25 and the ErosMax stream recipes (one pass of 4, fast 3+1), against Chili (NVIDIA)",
    status="none",
    status_text=("No fix yet. The user: 'Can we get the sharpness of chili back? something about our eros is losing sharpness.' "
                 "Task #1430 (running) builds an edge measure and walks the picture path one change at a time from the same "
                 "noise. The fur-detail number cannot show this fault: it ranks Chili last."),
    fix="None. Task #1430 looks for the step of the picture path that loses the sharpness.",
    commits=[],
    switch="-",
    served="-",
    rule="Task #1430 writes it (an edge measure with 2x crops beside Chili); no rule file was on disk at 02:45 PST 12-07.",
    rule_verdict="None yet.",
    pair=dict(before=CB + "/stilldiff/diff-myl-s44.mp4", before_label="ours: Mystic first+last, seed 44 (diff video of the chat agent's page)",
              after=None, after_label="", seeds="44", shape="1344x768, 10 s", tree="-", date="-", box="-", export="-", noise="-",
              like=False, differs="no 'after' clip exists"),
    diffs=[], crops=[], extra=[],
    numbers=[
        ("clip", "chest fur, mean of frames 6/12/24" + GRAIN, "note"),
        ("Chili", "0.93 (pinned clip 0.88)", "the user reads it as the sharpest; this number ranks it last"),
        ("Mystic as served (export)", "1.11 (pinned 1.20)", ""),
        ("Mystic 4+3 Euler, seeds 44/42/43", "0.76/0.92/1.40", ""),
        ("TT Console LightX2V (not like for like)", "2.00 (pinned 1.30)", ""),
        ("ErosMax stream, head fur f8/24/120: S / F / 5 / 50 steps", "1.12/1.23/1.30; 1.19/1.54/1.55; 1.15/1.27/1.34; 0.93/1.06/1.41",
         "the user reads F as the most blurred, yet it scores highest: serving's sharpen and grain raise the number"),
    ],
    numbers_src=MC + "/rows/FUR-0200.txt (task #1418); " + FVF + "/TABLE.txt (task #1422); task #1430's files will be under " + SC,
    seen="The user (message id 3613): 'chili seems to have a bit of shimmer as well, but it's sharper.' No crops made by this task.",
    seconds="-",
    card="-",
    unknown="Which step loses it (the fast recipe's small pass, the learned upscaler, the VAE decode, the export, or the weights).",
))
WAITS["sharp-chili"] = "No 'after' clip: it waits for task #1430 (edge measure, then one change at a time from the same noise)."
LOOKED["sharp-chili"] = "Not looked by this task: no media made; the read is the user's."

FAULTS.append(dict(
    id="hyperflow-speed",
    name="HyperFlow speed for streaming (not a picture fault: the clip the user likes best is too slow to stream)",
    models="HyperFlow (h3-hyperflow, 8 forwards), 10 s clips, 1344x768",
    status="none",
    status_text=("No fix yet. As served a 10 s HyperFlow clip takes 20.7 s on the device against the 8.0 s line: 12.7 s over. "
                 "The user: 'Can we get a fast hyperflow, with sol attention and other optimizations, that will stay sharp and "
                 "be good for streaming?' Task #1429 (running) ranks the arms."),
    fix="None. Task #1429 ranks Sol attention, fewer forwards and small-first + learned upscale + refine by device seconds against sharpness.",
    commits=[],
    switch="-",
    served="Serving runs 8 full-size dense forwards (H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0; " + H3PY + " l.171).",
    rule="Task #1429 writes it; no rule file was on disk at 02:45 PST 12-07 (" + FHF + " did not exist yet).",
    rule_verdict="None yet.",
    pair=dict(before=D1419 + "/clips/hfs-ex4s-n243-f8-a-s44-raw.mp4", before_label="as served today: 20.7 s a clip (task #1419, blx04 job 450)",
              after=None, after_label="", seeds="44", shape="1344x768, 243 frames, 24 fps", tree="3170ed33b257", date="23:10-23:25 PST 12-06",
              box="blx04 job 450", export=RAW, noise="3cf73970d8b8d41b", like=False, differs="no 'after' clip exists"),
    diffs=[], crops=[], extra=[],
    numbers=[
        ("clip (10 s)", "device s/clip", "against the 8.0 s line"),
        ("HyperFlow as served (8 dense forwards)", "20.7", "12.7 s over"),
        ("HyperFlow, every speed default off", "31.6", "23.6 s over"),
        ("HyperFlow 4 s clip as served", "7.7-8.0", "a 4 s clip, not the 10 s stream clip"),
        ("ErosMax fast 3+1 (for scale)", "6.5-6.8", "1.2-1.5 s under"),
    ],
    numbers_src=D1419 + "/note-stage0-n243.txt (task #1419); " + FVF + "/TABLE.txt (task #1422)",
    seen="-",
    seconds=("20.7 s against the 8.0 s line: gap 12.7 s. Open cuts, none measured yet (task #1429): Sol attention on forwards 4-8 "
             "(the old preset; its picture cost at 4 s is this task's blx04 job 503), fewer forwards, a small first pass with the "
             "learned upscaler and a refine."),
    card="-",
    unknown="Every arm's seconds and sharpness (task #1429). The old preset made the user's shimmer complaint, so Sol attention alone is not free.",
))
WAITS["hyperflow-speed"] = "No 'after' clip: it waits for task #1429's ranked arms (files under " + FHF + ")."
LOOKED["hyperflow-speed"] = "Not looked by this task: a speed row, no media."


# =====================================================================================================
# Update of 02:45 PST 12-07 from the coordinator: the 49-forward reading locates the cause of the sign-text
# shimmer and of the darkening left on ErosMax; rows 'encode' and 'R' for old Eros; owner tasks for the
# head dip and the pulse; Chili's locked-camera clips for every Chili pair.
# =====================================================================================================
_BY = {f["id"]: f for f in FAULTS}
CHS = CB + "/chstill"
CAUSE = "Cause located: low-step sampling at 4-5 forwards; no fix yet; a ladder of 8 and 12 forwards is next."
FVF_ARMS = ("ErosMax 10 s first+last-frame stream clip, hedgehog ex4, 1344x768, blx04, ltx-rt 74d30a3909cd, one start noise per "
            "seed (task #1422): S = one pass of 4 as served, F = fast 3 small + 1 refine, 5 = 5 full-size steps, 50 = the "
            "full-steps ErosMax file (v1n) at 49 forwards (seeds 44 and 42 only).")
DIFFMEAN = [
    (FVF + "/crops/diffmean-50-s44.jpg",
     "mean of the diff video over the clip, seed 44; columns: fast 3+1, 5 full-size steps, 50 steps (49 forwards) (task #1422)"),
    (FVF + "/crops/diffmean-50-s42.jpg", "the same, seed 42 (task #1422)"),
]
FVF_DIFFS = [
    (FVF + "/clips/srv-ex4fl-10-f4-eu-s44-diff.mp4", "task #1422's diff video: S, one pass of 4 as served, seed 44"),
    (FVF + "/clips/v1n-ex4fl-10-f49-eu-s44-diff.mp4", "task #1422's diff video: full-steps file at 49 forwards, seed 44"),
]
LOOK_DIFFMEAN = ("Looked (02:55 PST 12-07) at diffmean-50-s44.jpg: the sign text is lit in the fast and 5-step panels and nearly "
                 "black in the 50-step panel; the hedgehog is bright in all three (it moves). diffmean-50-s42.jpg and the two diff "
                 "videos were not opened by this task (task #1422 looked at both seeds).")

# --- (1a) sign-text shimmer: cause located ---------------------------------------------------------------------
_f = _BY["sign-shimmer"]
_f["status"] = "cause"
_f["status_text"] = (
    CAUSE + " The full-steps ErosMax file at 49 forwards reads sign flicker 0.15-0.17 and leaves 0.11, against 0.45-0.55 and "
    "0.38-0.40 for every low-step arm from the same noise (task #1422). Two passes only halve it (0.46 to 0.27); the text-alone "
    "prompt cuts it further on the served 8+3 cell (sign 1.71 to 0.37), and that part is served on f301/f302 only.")
_f["numbers"] += [
    ("stream clip, S: one pass of 4 as served (sign / leaves flicker, 3-seed mean, task #1422)", "0.55 / 0.40"),
    ("stream clip, F: fast 3 small + 1 refine", "0.45 / 0.39"),
    ("stream clip, 5 full-size steps", "0.53 / 0.38"),
    ("stream clip, 50 steps: full-steps file at 49 forwards (seeds 44 and 42)", "0.16 / 0.11 (sign per seed: 0.15 and 0.17)"),
]
_f["diffs"] = list(_f["diffs"]) + FVF_DIFFS
_f["crops"] = list(_f["crops"]) + DIFFMEAN
_f["numbers_src"] += "; " + FVF + "/TABLE.txt (task #1422: " + FVF_ARMS + ")"
_f["unknown"] = ("Whether 8 or 12 forwards are enough and what they cost in seconds (the ladder is not rendered yet). 49 forwards "
                 "take 162.5 s a clip, so they are a reference, not a recipe. The every-4th-frame pulse below is a separate part.")
WAITS["sign-shimmer"] = "No 'after' clip: it waits for the ladder of 8 and 12 forwards (not rendered yet)."
LOOKED["sign-shimmer"] = LOOKED["sign-shimmer"] + " " + LOOK_DIFFMEAN

# --- (1b) darkening: the encoder fix stays as it is; what remains on ErosMax gets its own block ----------------
_f = _BY["darkening"]
_f["status_text"] += (" What remains on ErosMax low-step clips (about 6 grey levels) is the next block: cause located, low-step "
                      "sampling at 4-5 forwards; no fix yet; a ladder of 8 and 12 forwards is next.")
_n = dict(_BY["hyperflow-speed"])
_n.update(
    id="darkening-erosmax",
    name="Darkening that remains on ErosMax low-step clips",
    models="ErosMax (10 s first+last-frame stream clip; one pass of 4, fast 3+1 and 5 full-size steps)",
    status="cause",
    status_text=(CAUSE + " The full-steps ErosMax file at 49 forwards reads luma -1.4 to -1.6 grey levels against the picture, "
                 "against -5.7 to -6.5 for every low-step arm from the same noise (task #1422). The float32 encoder fix above does "
                 "not remove this part."),
    fix="None yet. A ladder of 8 and 12 forwards is next.",
    commits=[],
    switch="-",
    served="No fix to serve. Serving runs the low-step arms.",
    rule=_BY["darkening"]["rule"] + " (the darkening rule; no rule of its own yet for the ladder)",
    rule_verdict="No fix to judge yet.",
    pair=dict(before=FVF + "/clips/srv-ex4fl-10-f4-eu-s44-raw.mp4", before_label="low-step: one pass of 4 as served (arm S), seed 44",
              after=FVF + "/clips/v1n-ex4fl-10-f49-eu-s44-raw.mp4",
              after_label="reference, not a fix: the full-steps ErosMax file (v1n) at 49 forwards, same noise",
              seeds="44 (42 is on disk too; 43 was not rendered at 49 forwards)", shape="1344x768, 243 frames, 24 fps, first+last frame",
              tree="74d30a3909cd", date="00:18 PST and 01:59 PST 12-07", box="blx04 (task #1422)",
              export="raw x264 veryfast crf 17 mbtree=0, no filter (task #1422's export, both clips)", noise="same start noise (task #1422)",
              like=False, differs="another weights file (full steps) and 49 forwards: it locates the cause, it is not a fix"),
    diffs=list(FVF_DIFFS),
    crops=list(DIFFMEAN),
    extra=[],
    numbers=[
        ("arm (3-seed mean)", "mean luma offset against the picture f0/8/24/120", "flicker sign / leaves"),
        ("S: one pass of 4 as served", "-6.94/-6.12/-6.64/-6.41", "0.55 / 0.40"),
        ("F: fast 3 small + 1 refine", "-6.42/-5.82/-6.07/-5.89", "0.45 / 0.39"),
        ("5 full-size steps", "-6.63/-5.92/-6.38/-6.37", "0.53 / 0.38"),
        ("50 steps: full-steps file at 49 forwards (seeds 44 and 42)", "-1.51/-1.43/-1.59/-1.56", "0.16 / 0.11"),
        ("TT Console LightX2V, whole-frame luma f24/f120 (not like for like: another model, start-picture clip)",
         "s44 -1.9/-4.1; s42 -1.5/-2.3; s43 -1.7/-2.6", "-"),
        ("Chili, camera locked, head-window luma f8/24/120 (chat agent's rows; not like for like)",
         "s44 -5.1/-5.6/-4.8; s42 -5.0/-5.5/-3.5; s43 -5.2/-5.7/-3.1", "-"),
    ],
    numbers_src=(FVF + "/TABLE.txt (task #1422); Console: /home/smarton/chat-run/cb/b4/page/method.txt l.16-18; Chili: " + CHS +
                 "/page/perframe-fur.txt"),
    seen="-",
    seconds=("Device seconds a clip from task #1422's job logs: fast 3+1 7.4, 5 full-size steps 12.2, 49 forwards 162.5 (denoise "
             "136.3). Against the 8.0 s line the 49-forward arm is a reference only; the ladder of 8 and 12 forwards has no "
             "seconds yet."),
    card=("The 49-forward arm runs the full-steps ErosMax file (v1n); the low-step arms run the served low-step file (v1t). The "
          "card's two-pass recipe (8 small + 3 full) is in the ErosMax block."),
    unknown="Whether 8 or 12 forwards bring the luma back, and their seconds. Seed 43 at 49 forwards.",
)
FAULTS.insert(FAULTS.index(_BY["darkening"]) + 1, _n)
_BY["darkening-erosmax"] = _n
WAITS["darkening-erosmax"] = "No 'after' clip: it waits for the ladder of 8 and 12 forwards (not rendered yet)."
LOOKED["darkening-erosmax"] = (LOOK_DIFFMEAN + " The two raw clips were not opened side by side by this task: the luma numbers are "
                               "task #1422's, not checked on stills here.")

# --- (2) old Eros: rows 'encode' and 'R' of the regress table ---------------------------------------------------
_f = _BY["olderos-soft"]
_f["numbers"] += [
    ("encode: raw export of the 10 s S clip, seed 44 (f8/24/96/120)", "0.75/0.88/1.35/1.47", "the frames themselves"),
    ("encode: the stream encode used before 11-30, identical frames", "1.04/1.29/1.73/1.85",
     "reads 0.29-0.40 higher on identical frames (PSNR 43.18 dB against raw, PCC 0.9992): part of the gap to clips from before 11-30 is the export"),
    ("encode: today's stream encode, identical frames", "0.75/0.90/1.34/1.43", "PSNR 44.25 dB, PCC 0.99937: reads like raw"),
    ("R: reference-picture clips, 4 s, 3 seeds, blx04 job 467 (f8/24/96)", "1.61/1.75/2.20",
     "they darken late: luma f8/f24/f96 s42 -15.3/-14.5/-46.0, s43 -13.1/-2.7/-19.4, s44 +10.4/+11.2/-5.4, mean -6.0/-2.0/-23.6"),
]
_f["numbers_src"] += "; rows enc-raw-S, enc-nov-S, enc-now-S, R-ex4-4-ref-s42/43/44 and MEAN R of " + OE + "/table.txt"
LOOKED["olderos-soft"] = LOOKED.get("olderos-soft", "") + (" The 'encode' and 'R' rows are task #1424's numbers; this task opened no "
                                                           "still for them.")

# --- (3) head dip and pulse: owner tasks ------------------------------------------------------------------------
for _id, _task in (("head-dip", "task #1431"), ("pulse", "task #1432")):
    _f = _BY[_id]
    _f["status_text"] = _f["status_text"].replace("No fix yet, and no owner task yet.",
                                                  "No fix yet. Owner task queued 02:45 PST 12-07 (" + _task + ").")
    WAITS[_id] = WAITS[_id].replace("No owner task yet.", "Owner task queued 02:45 PST 12-07 (" + _task + ").")
    assert "queued 02:45 PST" in _f["status_text"] and "queued 02:45 PST" in WAITS[_id], _id

# --- (4) Chili: the locked-camera clips for every Chili pair -----------------------------------------------------
CHILI_NOTE = ("Chili's ordinary clips have a moving camera, so their diff videos and flicker numbers show camera motion, not "
              "shimmer (user, message id 3613). The chat agent rendered Chili again with the camera locked by its prompt "
              "(chlk-s44, chlk-s42, chlk-s43 under " + CHS + ", 02:01 PST 12-07, read only): on its own measure static text drops "
              "from 2.14-2.32 to 0.50-0.65 and leaves from 1.18-1.40 to 0.40-0.48. The Chili pairs on this page now use the "
              "locked clips; they stay references from another model and noise, not 'after' clips.")
CHLK_LABEL = "reference, not an 'after' clip: Chili with the camera locked by its prompt (chat agent's clip, seed 44; read only)"
CHLK_DIFFS = [(CHS + "/page/diff-chlk-s%d.mp4" % s, "Chili diff, camera locked, seed %d (chat agent's diff video)" % s) for s in (44, 42, 43)]
CHLK_STILL = (CHS + "/look/d-chlk-s44.png", "one frame of the locked-camera Chili diff video, seed 44 (the chat agent's still; frame not named)")
LOOK_CHLK = ("Looked (03:00 PST 12-07) at the chat agent's still d-chlk-s44.png: with the camera locked Chili's background is nearly "
             "black in the diff and the sign text only faint at the far right; the animals' outlines are lit (they move). The "
             "locked clips themselves were not played by this task.")
CHLK_METHOD = CHS + "/page/method.txt (the chat agent's own measure, not our tool: not like for like)"

_f = _BY["mystic-shimmer"]
_f["pair"]["before"] = CHS + "/chlk-s44.mp4"
_f["pair"]["before_label"] = CHLK_LABEL
_f["pair"]["date"] = "ours 22:17 PST 12-06; Chili locked 02:01 PST 12-07"
_f["pair"]["differs"] = ("two renderers, two noises, two exports and two prompts (Chili's locks the camera): a comparison, not a "
                         "before/after")
_f["diffs"] = CHLK_DIFFS + [(p, "ours diff" if "myl" in p else lab.replace("Chili diff", "Chili diff, ordinary clip"))
                            for p, lab in _f["diffs"]]
_f["crops"] = list(_f["crops"]) + [CHLK_STILL]
_f["numbers"] += [
    ("Chili, camera locked: static text / leaves, seeds 44/42/43 (chat agent's measure, not like for like)",
     "text 0.50/0.65/0.52; leaves 0.40/0.48/0.41 (its moving-camera clips: 2.19/2.14/2.32; 1.30/1.18/1.40)"),
]
_f["numbers_src"] += "; " + CHLK_METHOD
_f["unknown"] = ("Chili's locked-camera clips exist now, but their flicker has not been measured with our tool (the row above is "
                 "the chat agent's measure), so 'ours against Chili' on shimmer stays open. On start-picture clips (not pinned) "
                 "Mystic still shimmers more than TT Console (sign 4.05, leaves 4.40 against 0.82, 0.47); the background fault "
                 "above is the open part.")
WAITS["mystic-shimmer"] = ("Nothing for a pair. Chili's locked-camera clips arrived at 02:01 PST 12-07; a flicker number with our "
                           "tool on them is not measured yet.")
LOOKED["mystic-shimmer"] = LOOK_CHLK

_f = _BY["mystic-bg"]
_f["pair"]["after"] = CHS + "/chlk-s44.mp4"
_f["pair"]["after_label"] = CHLK_LABEL
_f["diffs"] = [(p, lab.replace("Chili diff (camera motion, not shimmer)", "Chili diff, ordinary clip (camera motion, not shimmer)"))
               for p, lab in _f["diffs"]] + CHLK_DIFFS[:1]
_f["unknown"] += " kept_min of Chili's locked-camera clips is not measured (the Chili row is its moving-camera clips)."
LOOKED["mystic-bg"] = LOOKED.get("mystic-bg", "") + " " + LOOK_CHLK

_f = _BY["sharp-chili"]
_f["extra"] = list(_f["extra"]) + [(CHS + "/chlk-s%d.mp4" % s, "Chili, camera locked, seed %d (reference clip)" % s) for s in (44, 42, 43)]
_f["diffs"] = list(_f["diffs"]) + CHLK_DIFFS[:1]
_f["numbers"] += [
    ("Chili, camera locked (chlk): head fur f8/24/120, per seed", "s44 1.22/1.37/1.13; s42 1.31/1.28/1.58; s43 1.33/1.52/1.42",
     "chat agent's rows (" + CHS + "/page/perframe-fur.txt); frames, not the chest window of the rows above"),
]
LOOKED["sharp-chili"] = LOOKED.get("sharp-chili", "") + " " + LOOK_CHLK

_f = _BY["hyperflow"]
_f["numbers"] += [
    ("Chili, camera locked (chat agent's rows; not like for like)", "text 0.50-0.65; leaves 0.40-0.48 (its own measure)",
     "s44 1.22/1.37/1.13; s42 1.31/1.28/1.58; s43 1.33/1.52/1.42", "-"),
]
_f["numbers_src"] += "; Chili locked: " + CHLK_METHOD + ", " + CHS + "/page/perframe-fur.txt"

# === t1428 run 5171 section: pairs of blx04 jobs 503 and 504; coordinator updates of 03:30, 03:58 and 04:39 PST 12-07 ===
import json as _json, os as _os, re as _re
FE = P + "/fix-evidence"; HP = "/home/smarton/fasth3/data/t1428/post"; D19 = "/home/smarton/fasth3/data/t1419/post"
FV = P + "/fast-vs-full"; LR = P + "/lowres-first2-v1t-10s-look/2026-12-07"; PU = P + "/pulse"
_BY = {f["id"]: f for f in FAULTS}


def _ex(lst):
    return [(p, l) for p, l in lst if _os.path.exists(p)]


def _made(key, tag=""):
    d = FE + "/made/" + key + "/"
    try:
        m = _json.load(open(d + "made.json"))
    except (OSError, ValueError):
        return [], []
    fix = lambda x: [((p if p.startswith("/") else d + p), tag + l) for p, l in x]
    return _ex(fix(m.get("diffs", []))), _ex(fix(m.get("crops", [])))


def _lst(f, k):
    v = f.get(k)
    return list(v) if isinstance(v, (list, tuple)) else []


def _row(f, *cells):
    n = len(f["numbers"][0]); c = list(cells)
    if len(c) > n:
        c = c[:n - 1] + ["; ".join(x for x in c[n - 1:] if x)]
    return tuple(c + [""] * (n - len(c)))


def _app(f, k, s):
    f[k] = (f.get(k) or "") + s


def _drop(text, *needles):
    parts = _re.split(r"(?<=[.!?])\s+", text or "")
    return " ".join(p for p in parts if p and not any(n in p for n in needles))


def _rep(x, a, b):
    if isinstance(x, str):
        return x.replace(a, b)
    if isinstance(x, tuple):
        return tuple(_rep(y, a, b) for y in x)
    if isinstance(x, list):
        return [_rep(y, a, b) for y in x]
    if isinstance(x, dict):
        return {k: _rep(v, a, b) for k, v in x.items()}
    return x


def _sub(a, b):
    for f in FAULTS:
        g = _rep(f, a, b); f.clear(); f.update(g)
    for d in (WAITS, LOOKED):
        for k in list(d):
            d[k] = _rep(d[k], a, b)


def _new(src, after_id, **kw):
    n = dict(_BY[src]); n.pop("pair_is_not_the_fix", None); n.update(kw)
    FAULTS.insert(FAULTS.index(_BY[after_id]) + 1, n); _BY[n["id"]] = n
    return n


# (a) ErosMax text alone: seed 43 first (fault strongest), then 42; 44 is the seed where the fault never showed
_f = _BY["erosmax-soft"]; _op = dict(_f["pair"])
_d43, _c43 = _made("erosmax-soft-s43", "seed 43: "); _d42, _c42 = _made("erosmax-soft-s42", "seed 42: ")
_f["pair"] = dict(_op, before=TXT + "/t10/clips/srv-ex4-10-tree-s43-raw.mp4", before_label="before, seed 43: picture also in the prompt (8+3)",
                  after=TXT + "/t10/clips/srv-ex4-10-text-s43-raw.mp4", after_label="after, seed 43: text alone (8+3), as served on f301/f302",
                  seeds="43 shown (the fault is strongest here before the fix), then 42; 44 is the seed where the fault never showed (media with no seed in the label are seed 44)")
_f["diffs"] = _d43 + _d42 + _lst(_f, "diffs")
_f["crops"] = (_c43 + _ex([(TXT + "/t10/crops/head-s43-n4.jpg", "seed 43: head (the fix's own task's crop)"), (TXT + "/t10/crops/chest-s43-n4.jpg", "seed 43: chest"),
                           (TXT + "/t10/crops/head-s42-n4.jpg", "seed 42: head")]) + _c42 + _lst(_f, "crops"))
_f["extra"] = _ex([(TXT + "/t10/pairs/tree-vs-text-s43.mp4", "side by side, seed 43"), (TXT + "/t10/pairs/tree-vs-text-s42.mp4", "side by side, seed 42"),
                   (TXT + "/t10/clips/srv-ex4-10-tree-s42-raw.mp4", "before, seed 42"), (TXT + "/t10/clips/srv-ex4-10-text-s42-raw.mp4", "after, seed 42"),
                   (_op["before"], "before, seed 44 (the fault never showed on this seed)"), (_op["after"], "after, seed 44")]) + _lst(_f, "extra")
_app(_f, "status_text", " Shown on seed 43, where the fault is strongest before the fix: sign / leaves flicker 3.45 / 3.73 falls to 0.37 / 0.31 and the wall behind, "
     "repainted by the end of the 'before' clip, is kept. Seed 42 is next (1.31 / 3.09 to 0.37 / 0.31). On seed 44 the fault never showed (0.38 / 0.29 before, "
     "0.38 / 0.30 after). The fix does not sharpen fur: the detail line of its rule FAILED (+0.12/+0.18/-0.02 against a bar of +0.3), and the head drop did not "
     "change (0/13/13 px before, 0/9/15 after, seeds 42/43/44).")
_f["numbers"] += [
    _row(_f, "seed 43 before (picture in prompt): the fault is strongest here", "", "", "3.73/3.45/3.73", "", ""),
    _row(_f, "seed 43 after (text alone)", "head detail change +0.35/+0.16/+0.03", "", "0.58/0.37/0.31", "", ""),
    _row(_f, "seed 42 before", "", "", "3.37/1.31/3.09", "", ""),
    _row(_f, "seed 42 after", "head detail change +0.06/-0.08/+0.00", "", "0.62/0.37/0.31", "", ""),
    _row(_f, "seed 44 before: the fault never showed on this seed", "", "", "1.16/0.38/0.29", "", ""),
    _row(_f, "seed 44 after", "head detail change -0.06/+0.47/-0.08", "", "1.06/0.38/0.30", "", ""),
    _row(_f, "TT Console LightX2V per seed (not like for like)", "", "", "s42 2.83/1.41/0.76; s43 2.50/0.88/0.49; s44 0.89/0.18/0.16", "", ""),
]
_app(_f, "numbers_src", "; per-seed rows: " + TXT + "/t10/TABLE.txt")
LOOKED["erosmax-soft"] = LOOKED.get("erosmax-soft", "") + (
    " Seed 43 (this run): I opened the whole-frame sheet (frames 0, 120, 242), the diff stills (24, 60, 120) and the 2x sign crops. By frame 242 the 'before' clip "
    "has pushed in and the sign wall is replaced by wood panels, other posters and a plant shelf; 'after' keeps the wall. At frame 120 the 'before' diff row shows "
    "shelf edges and sign text lit across the background; the 'after' background is dark. The sign crops at frames 120-122 look the same in both rows. So the stills "
    "confirm the background and flicker rows, not a sharper picture. Seed 42's sheets and all videos were not opened.")

# (b) Mystic fur: seed 43 (the fix works) beside seed 44 (it misses)
_f = _BY["mystic-fur"]; _op = dict(_f["pair"])
_d43, _c43 = _made("mystic-fur-s43", "seed 43: "); _d42, _c42 = _made("mystic-fur-s42", "seed 42: ")
_MT = P + "/mystic-twopass"
_f["pair"] = dict(_op, before=_MT + "/clips/mys-ex4-10-H14-s43-raw.mp4", before_label="before, seed 43: one pass of 4, picture in the prompt (arm H14)",
                  after=_MT + "/clips/mys-ex4-10-H4x-s43-raw.mp4", after_label="after, seed 43: 4 small + 3 full, text alone (arm H4x)",
                  seeds="43 shown (the fix WORKS here: its rule holds), 42 beside it (holds); 44 is the seed where the fix MISSES (media with no seed in the label are seed 44)")
_f["diffs"] = _d43 + _d42 + _lst(_f, "diffs")
_f["crops"] = _c43 + _ex([(P + "/blur-textonly/mystic/crops/s43-f8-24-120.jpg", "seed 43: fur at frames 8, 24, 120 (the fix's own task's crop)")]) + _c42 + _lst(_f, "crops")
_f["extra"] = _ex([(_MT + "/pairs/pair-ex4-10-H14-s43--vs--ex4-10-H4x-s43.mp4", "side by side, seed 43 (the fix works)"),
                   (_MT + "/pairs/pair-ex4-10-H14-s42--vs--ex4-10-H4x-s42.mp4", "side by side, seed 42"),
                   (_op["before"], "before, seed 44 (the seed where the fix misses)"), (_op["after"], "after, seed 44 (miss)"),
                   (_MT + "/clips/mys-ex4-10-H14-s42-raw.mp4", "before, seed 42"), (_MT + "/clips/mys-ex4-10-H4x-s42-raw.mp4", "after, seed 42")]) + _lst(_f, "extra")
_app(_f, "status_text", " Shown on seed 43, where the fix works (its rule holds: fur detail 0.92/1.24/1.51 to 1.03/1.61/1.96, text flicker 3.10 to 0.82, kept_min 0.193 "
     "to 0.382), with seed 42 beside it (holds). Seed 44 is the seed where it MISSES: one frame in three stays soft (mod-3 phases 1.12/0.74/1.14), the frame-24 detail "
     "falls 0.87 to 0.80 and chest fur reads 0.76. Mystic fuse strength 0.75 was tried and is ruled out (worse than the served 0.25 on every row).")
_f["numbers"] += [
    _row(_f, "seed 43 before (H14): the fix works on this seed", "0.92/1.24/1.51", "3.24/3.10/1.96", "0.193", "-4.90", ""),
    _row(_f, "seed 43 after (H4x)", "1.03/1.61/1.96", "1.90/0.82/0.93", "0.382", "-0.70", ""),
    _row(_f, "seed 42 before (H14): the rule holds", "0.76/1.04/1.39", "3.92/2.19/2.45", "0.294", "-8.00", ""),
    _row(_f, "seed 42 after (H4x)", "1.07/1.73/1.48", "2.10/2.34/1.55", "0.522", "+1.30", ""),
    _row(_f, "seed 44 before (H14): the seed where the fix MISSES", "0.76/0.87/1.17", "1.64/0.91/0.67", "0.200", "-12.30", ""),
    _row(_f, "seed 44 after (H4x): mod-3 phases 1.12/0.74/1.14 miss the bar", "0.95/0.80/1.88", "1.89/0.40/0.36", "0.386", "-4.60", ""),
    _row(_f, "ruled out: fuse strength 0.75 against the served 0.25", "worse on every row (task #1418's rows; coordinator's update of 04:39 PST 12-07)", "", "", "", ""),
]
_app(_f, "numbers_src", "; per-seed rows: " + _MT + "/rows/table.txt; fuse rows: " + MC + "/rows/WAKE.final.txt")
LOOKED["mystic-fur"] = LOOKED.get("mystic-fur", "") + (
    " Seed 43 (this run): whole-frame sheet, diff stills and 2x head crops opened. 'Before' (H14) repaints the background by frame 120 and shows another scene by "
    "frame 242; 'after' (H4x) keeps the wall at 120 and mostly at 242. The 'before' diff row is lit across the whole background, 'after' is much darker. The fur is "
    "not visibly sharper in 'after', and at frame 8 its eyes are softer. So the stills confirm the background and whole-frame-change rows, not the fur-detail row. "
    "Seed 42's sheets, the fuse sheets and all videos were not opened.")

# (c) chunk join: too small to see; the step curve is the evidence
_f = _BY["chunk-join"]
_sc = FE + "/made/chunk-join/step-curve.png"
if _sc not in [p for p, _l in _lst(_f, "crops") + _made("chunk-join")[1]]:
    _f["crops"] = _ex([(_sc, "the measured step at the fade frame, before and after (the evidence for this block)")]) + _lst(_f, "crops")
_app(_f, "status_text", " The change is too small to see: the step at the fade frame falls from +0.27 to +0.04 of the neighbouring frames' change (about 0.2 grey "
     "levels over the float join before, 0.05 after). A difference video cannot show that, even at 8 times gain: the two diff videos below show no flash before or "
     "after. The evidence is the measured step curve. In the served x264 export the fix reads about level with the old join: the gain is in the frames before the encoder.")
if _f["numbers"]:
    _f["numbers"] += [_row(_f, "step at the fade frame as a share of the frames around it (leaves / grid / text): float join 0.997 / 1.002 / 0.965; before (job 366) "
                           "1.264 / 1.307 / 1.091; after (job 707) 1.035 / 1.046 / 0.981", "too small to see at 8 times gain")]
_app(_f, "numbers_src", "; tt-project/t1299/rows-device.txt, verdict.txt")
LOOKED["chunk-join"] = LOOKED.get("chunk-join", "") + " This run: I opened the step curve. A difference video cannot show a step this small; no video was watched."

# (d) pulse and head dip: the owner tasks' records
_f = _BY["pulse"]
_old = [(r[0] + " [on the sign text, by RULE-PULSE.txt]", "", "; ".join(r[1:])) for r in _f["numbers"][1:]]
_f["numbers"] = [("clip (hedgehog, seed 44)", "pulse amplitude in grey levels at the 17-frame period", "ratio R"),
                 ("ErosMax, 4 forwards as served", "+0.333", "2.91"), ("ErosMax fast 3+1", "+0.344", "3.01"), ("ErosMax, 5 full-size steps", "+0.318", "2.87"),
                 ("ErosMax full-steps file, 49 forwards", "+0.119", "1.99"), ("HyperFlow as served", "+0.103", "2.28"),
                 ("HyperFlow, every speed switch off", "+0.100", "2.25"), ("base H3, 49 forwards", "+0.055", "1.73"), ("old Eros as served", "+0.254", "2.10"),
                 ("old Eros, speed switches off", "+0.239", ""), ("Mystic as served", "+0.249", "2.66"), ("Chili", "+0.205", "1.80"),
                 ("Chili, second set (b5)", "+0.156", "1.89"), ("Chili, locked camera", "+0.160", "1.91"),
                 ("TT Console LightX2V (not like for like: crf 23 with B-frames)", "+0.017", "1.19"),
                 ("TT Console LightX2V, second set b5 (not like for like)", "+0.002", "1.01")] + _old
_f["status_text"] = ("No fix. Every model of ours pulses with a 17-frame period: a step at each chunk start and at each new latent frame. Chili's clips pulse at the "
                     "same phases. Turning every speed switch off changes nothing. The 50-step arms pulse less but are not free of it (R 1.7-2.0). TT Console's "
                     "LightX2V export reads nearly flat, but it is not like for like (crf 23 with B-frames). Owner: task #1432.")
_f["rule"] = PU + "/RULE.txt; " + _f["rule"]
_app(_f, "numbers_src", "; " + PU + "/TABLE-existing.txt (task #1432, 03:20 PST 12-07)")
_f["crops"] = _lst(_f, "crops") + _ex([(PU + "/look/" + n + "-s44-diff-f56-67.png", "difference strip, frames 56-67, seed 44: " + l) for n, l in (
    ("em-S", "ErosMax as served"), ("em-50", "ErosMax, 49 forwards"), ("hf-S", "HyperFlow as served"), ("my-S", "Mystic as served"), ("oe-S", "old Eros as served"),
    ("h3-50", "base H3, 49 forwards"), ("chili", "Chili"), ("chlk", "Chili, locked camera"), ("ttc", "TT Console LightX2V"))])
LOOKED["pulse"] = LOOKED.get("pulse", "") + (" This run: I opened one strip (ErosMax as served): one frame in four is nearly black. The other strips were not "
                                             "opened; the table is task #1432's.")
_f = _BY["head-dip"]
_f["status_text"] = ("No fix. Where the dip comes from is known: the 896x512 small pass draws it. Why is not. One pass of 8 at full size removes it (0 of 10 seeds "
                     "duck with the Euler step) at 16.7 s a clip against 14.3 s as served. Owner: task #1431.")
_f["numbers"] += [
    _row(_f, "8+3 with the Euler step, seeds 42 and 44", "18 / 0"),
    _row(_f, "one pass of 8 at 896x512, 10 seeds", "Euler: 3 of 10 duck; LCM: 5 of 10 (the dip is drawn in the small pass)"),
    _row(_f, "one pass of 8 at 1344x768, 10 seeds", "Euler: 0 of 10 duck (16.74 s a clip); LCM: 2 of 10 (17.82 s)"),
    _row(_f, "one pass of 8 at 1120x640, Euler, 10 seeds", "3 of 10 duck by 3-4 px (11.24 s a clip)"),
    _row(_f, "the card's ComfyUI code on CPU in fp32, seed 44, 22 frames", "0 (the head rises 14 px); our device twin 10; as served 2"),
    _row(_f, "arms that did not fix it", "Euler step; bicubic upscaler (14 against 18); size; clean start picture (no change); hold in the 3 full forwards (miss, "
         "14.71 s); hold in every forward (0 of 10 duck, but the clip moves less: miss); text-only request 0/9/15 against 0/13/13; 4+3 LCM 0/12/8"),
    _row(_f, "arms never rendered", "5/6-size small pass inside 8+3 (est. +4.1 s); the hold under LCM in two passes; hold in the small pass only; a fresh full-size "
         "encode before the refine; 12 small forwards (+2.5 s); the card's small-pass size 0.54 (needs code)"),
]
_app(_f, "numbers_src", "; " + P + "/head-dip/t1431/RECORDS.txt (task #1431, 03:05 PST 12-07)")

# (e) Mystic background repaint: the cause is the request text
_f = _BY["mystic-bg"]; _op = dict(_f["pair"])
_f["status"] = "cause"
_f["status_text"] = ("Cause located; no code fix. The request text asks for 'lush potted green plants on the metal shelving in the softly blurred background' while the "
                     "start picture shows a sign wall. On seed 44 the wall is swapped for plant shelves in one frame (frame 101 to 102), and the camera pushes in on "
                     "seeds 42 and 43. Sampler, grid and shift do not change it (arms S, L, KE and KL all show it). Cutting the plant clause and adding a tripod "
                     "sentence (arm NT), or pinning both pictures (arm Q), keeps wall and camera still on all three seeds; either change alone does not. This is a "
                     "text finding: serving's request text is unchanged. Mystic fuse strength 0.75 was tried and is ruled out (worse than the served 0.25 on every row).")
_f["fix"] = "No code fix. A request without the plant clause and with a tripod sentence (arm NT), or with both pictures pinned (arm Q), keeps the wall. Neither is served."
_f["rule"] = MC + "/RULE-1418.txt; " + MC + "/RULE-1418-ADDENDUM-PROMPTARMS.txt"
_f["pair"] = dict(_op, before=MC + "/clips/mys-ex4-10-S-s44-raw.mp4", before_label="as-served request text (arm S), seed 44: the wall is swapped at frame 102",
                  after=MC + "/clips/mys-ex4ncst-10-S-s44-raw.mp4", after_label="a test request, not served: plant clause cut and tripod sentence added (arm NT), seed 44",
                  seeds="44 shown (the swap is strongest here); 42 and 43 in the rows", like=False,
                  differs="the request text; same seed and shape; equal start noise was not checked here; blx04 jobs 472, 486 and 493 of task #1418")
_f["diffs"] = _ex([(MC + "/page/mys-ex4-10-S-s44-stack.mp4", "as-served request text, seed 44: colour over difference times 8"),
                   (MC + "/page/mys-ex4ncst-10-S-s44-stack.mp4", "plant clause cut + tripod sentence, seed 44: colour over difference times 8")]) + _lst(_f, "diffs")
_f["crops"] = _ex([(MC + "/look/prompt-s44-f101.png", "prompt arms at frame 101, seed 44"), (MC + "/look/prompt-s44-f102.png", "prompt arms at frame 102, seed 44 (the swap)"),
                   (MC + "/look/cut-s44-f102.png", "the cut at frame 102, seed 44"),
                   (MC + "/look/fuse-s44-f102.png", "ruled out: fuse strength 0.75 against 0.25, seed 44, frame 102"),
                   (MC + "/look/fuse-s44-f200.png", "ruled out: fuse strength, seed 44, frame 200"),
                   (MC + "/look/fuse-s43-f120.png", "ruled out: fuse strength, seed 43, frame 120")]) + _lst(_f, "crops")
_f["extra"] = _ex([(_op["after"], (_op.get("after_label") or "the earlier comparison clip") + " (not like for like)"),
                   (MC + "/page/mys-ex4-10-S-s43-stack.mp4", "as-served request text, seed 43 (the camera pushes in)"),
                   (MC + "/page/mys-ex4ncst-10-S-s43-stack.mp4", "plant clause cut + tripod sentence, seed 43")]) + _lst(_f, "extra")
_f["numbers"] += [
    _row(_f, "plant clause cut + tripod sentence (arm NT)", "0.850/0.852/0.841", "camera path s42/s43/s44 0.16/0.20/0.10 px/s; sign / leaves change 0.52 / 0.37"),
    _row(_f, "both pictures pinned + still-camera text (arm Q)", "0.753/0.754/0.753", "camera path 0.14-0.16 px/s; sign / leaves change 0.51 / 0.36"),
    _row(_f, "plant clause cut only (arm N)", "", "camera path s42/s43/s44 1.69/1.38/0.10 px/s: not still on seeds 42 and 43"),
    _row(_f, "tripod sentence only (arm T)", "", "camera path s42/s43/s44 1.19/0.29/0.10 px/s: not still on seed 42"),
    _row(_f, "as-served request text (arm S): camera path", "", "s42/s43/s44 2.40/4.08/0.20 px/s; sign / leaves change 1.94 / 1.10 (3-seed mean)"),
    _row(_f, "Chili, locked camera (not like for like)", "0.625/0.629/0.625", "camera path s42/s43/s44 1.07/0.46/0.51 px/s"),
    _row(_f, "ruled out: fuse strength 0.75", "", "worse than the served 0.25 on every row (task #1418's rows; sheets below)"),
]
_app(_f, "numbers_src", "; " + MC + "/rows/LOCKED.txt, WAKE.p.txt, WAKE.final.txt")
_f["unknown"] = "Whether serving changes the request text. Thin-line sharpness of the still-camera arms has no number yet."
WAITS["mystic-bg"] = "No fix clip: the cause is the request text. The second clip is a test request (arm NT), not what serving sends."
LOOKED["mystic-bg"] = LOOKED.get("mystic-bg", "") + (" This run: the stacks, the prompt-arm stills and the fuse sheets were not opened; the cause and the fuse "
                                                     "verdict are task #1418's reads, jobs 472 and 486 are read.")

# (f) new block: still camera against Chili
_n = _new("mystic-shimmer", "mystic-shimmer", id="still-chili",
          name="Mystic with a still camera against Chili's locked-camera clips (change on sign, leaves and fur)",
          models="Mystic (8 forwards, 10 s hedgehog clips) against Chili", status="nofault",
          status_text=("No flicker fault when the camera is still on both sides: our Mystic changes less than Chili's locked-camera clip on sign and leaves (0.51 / 0.36 "
                       "against 0.59 / 0.43, three-seed means) and on fur (0.98 against 1.62), and keeps more of the background (kept_min 0.753 against 0.626). "
                       "Sharpness on thin lines has no number yet. Ours sits about 2 grey levels darker at frame 120 (-5.7 against -3.7). The still camera is not what "
                       "serving sends: it needs the request text changed or both pictures pinned (see 'Mystic background repaint'). Not like for like: another model "
                       "and service."),
          fix="None on this measure. The still camera comes from the request (arm Q: both pictures pinned and still-camera text; arm NT: plant clause cut and a tripod sentence).",
          commits=[], switch="No switch: a request change, not a code path.",
          served="Not by default: serving sends the as-served request text (arm S), where camera and wall move.",
          rule=MC + "/RULE-1418-ADDENDUM-LOCKED.txt", rule_verdict="No verdict yet: the rule's own arm (LK) is still owed by task #1418.",
          pair=dict(before=CHS + "/chlk-s44.mp4", before_label="Chili, locked camera, seed 44", after=MC + "/clips/mys-ex4fs-10-Sk-s44-raw.mp4",
                    after_label="ours: Mystic, both pictures pinned, still-camera text (arm Q), seed 44", seeds="44 shown; 42 and 43 in the rows and below",
                    shape="10 s clips; ours 1344x768, 243 frames, 24 fps", tree="ours: task #1418's tree", date="12-06 and 12-07", box="ours: blx04 jobs 472, 486 and 493 of task #1418; Chili's clips from the chat agent's folder",
                    export="ours raw; Chili's file re-encoded once for the measure ('-re')", noise="not comparable (another model and service)", like=False,
                    differs="another model and service; only the camera is still on both sides"),
          diffs=_ex([(MC + "/page/chlk-s44-re-stack.mp4", "Chili, locked camera, seed 44: colour over difference times 8"),
                     (MC + "/page/mys-ex4fs-10-Sk-s44-stack.mp4", "ours (arm Q), seed 44: colour over difference times 8")]),
          crops=_ex([(MC + "/look/locked-s%d-f120.png" % s, "still camera, all arms at frame 120, seed %d" % s) for s in (44, 42, 43)]),
          extra=_ex([(MC + "/page/pair-mys-ex4fs-10-Sk-s%d-vs-chlk-s%d-re.mp4" % (s, s), "side by side: ours (arm Q) against locked Chili, seed %d" % s) for s in (44, 42, 43)]
                    + [(MC + "/page/pair-mys-ex4ncst-10-S-s44-vs-chlk-s44-re.mp4", "side by side: ours (arm NT) against locked Chili, seed 44")]),
          numbers=[("clip (3-seed mean)", "sign / leaves change", "flicker on fur", "fur detail f8/24/120", "kept_min", "camera path px/s s42/s43/s44"),
                   ("Chili, locked camera (re-encoded once)", "0.59 / 0.43", "1.62", "1.28/1.38/1.40", "0.626", "1.07/0.46/0.51"),
                   ("ours, both pictures pinned + still-camera text (arm Q)", "0.51 / 0.36", "0.98", "1.33/1.46/1.47", "0.753", "0.14-0.16"),
                   ("ours, plant clause cut + tripod sentence (arm NT)", "0.52 / 0.37", "0.81", "1.03/1.23/1.37", "0.848", "0.16/0.20/0.10"),
                   ("ours, as-served request text (arm S): camera and wall move", "1.94 / 1.10", "1.92", "", "0.442", "2.40/4.08/0.20"),
                   ("per seed (s44, s42, s43), sign / leaves", "Chili locked 0.54/0.40, 0.70/0.49, 0.54/0.41; ours arm Q 0.52/0.36, 0.51/0.35, 0.51/0.36", "", "", "", ""),
                   ("luma against the start picture at f24 / f120", "Chili locked -5.4 / -3.7; ours arm Q -6.1 / -5.7; ours arm NT -6.0 / -5.8", "", "", "", ""),
                   ("sharpness on thin lines", "no number yet", "", "", "", "")],
          numbers_src=MC + "/rows/LOCKED.txt (03:38 PST 12-07), WAKE.p.txt", seen="The user asked for it: 'Show me hyperflow and mystic shimmer-free, like chili.' (message id 3552)",
          seconds="No fix, so no cost. No speed job was run for this block.", unknown="Thin-line sharpness (no number yet). The rule's arm LK.")
WAITS["still-chili"] = "Not a before/after pair: Chili's locked-camera clip beside ours. The rule's arm LK is still owed by task #1418."
LOOKED["still-chili"] = ("I opened one sheet (all arms at frame 120, seed 44): all four columns keep the sign wall; thin-line sharpness cannot be judged from it. "
                         "No video was watched; the numbers are task #1418's.")

# (g) new block: the held 10 s text low-res cell
_n = _new("stream-blur", "stream-blur", id="lowres-cell", name="ErosMax 10 s text clip: more still-region flicker when the first 2 forwards run small (the held low-res cell)",
          models="ErosMax (low-step file, 4 forwards), 10 s text clips", status="candidate",
          status_text=("With the first 2 forwards at 2/3 size (the cell's default) the still regions flicker 12-14 % more than dense on all three hedgehog seeds. The "
                       "coordinator picked removal of the cell's default; that change is queued and is not on ltx-rt yet. VBench does not catch it: imaging quality "
                       "+0.022 on the moving scene and -0.004 on the hedgehog, both inside its line. The other arm, 3 small + 1 refine, is a miss on the moving scene "
                       "(imaging quality -0.035)."),
          fix="Candidate: remove the cell's default, so a 10 s text clip runs dense. Queued, not landed.", commits=[],
          switch="The cell's default for 10 s text clips (first 2 forwards small); arms: D dense, L first 2 small, T 3 small + 1 refine.",
          served="Not read in this task: whether serving's text jobs run this cell.",
          rule="the rule lines quoted in " + LR + "/table-vb.txt and table-hh.txt (no new rule here)",
          rule_verdict="By those lines: L holds on VBench imaging quality but flickers 12-14 % more than dense in still regions; T misses on the moving scene (-0.035, if the look shows it softer).",
          pair=dict(before=LR + "/pairs/hedgehog-L-s42.mp4", before_label="dense beside first 2 forwards small, hedgehog seed 42 (the fresh pair video of 12-07)",
                    after=None, after_label="", seeds="44, 42, 43 on two scenes (hedgehog, moving)", shape="10 s text clips, 4 forwards", tree="74d30a3909cd",
                    date="02:55 PST 12-07", box="blx04", export=RAW, noise="equal per seed: s44 756ec1996d, s42 3fde982783, s43 79fed4900c", like=False,
                    differs="only the size of the first forwards; the clips are side by side in one file, not two files"),
          diffs=_ex([(LR + "/pairs/hedgehog-L-s42-diff.mp4", "dense beside first 2 small, hedgehog seed 42: difference times 8"),
                     (LR + "/pairs/hedgehog-T-s42-diff.mp4", "dense beside 3 small + 1 refine, hedgehog seed 42: difference times 8")]),
          crops=_ex([(LR + "/crops/hedgehog-s%d-crops.png" % s, "crops of D, L and T, hedgehog seed %d" % s) for s in (44, 42, 43)]),
          extra=_ex([(LR + "/pairs/hedgehog-T-s42.mp4", "dense beside 3 small + 1 refine, hedgehog seed 42"), (LR + "/pairs/motion-L-s44.mp4", "dense beside first 2 small, moving scene, seed 44"),
                     (LR + "/pairs/motion-T-s44.mp4", "dense beside 3 small + 1 refine, moving scene, seed 44 (the VBench miss)")]),
          numbers=[("arm (4 forwards, 10 s text clip)", "still-region flicker s44/s42/s43", "VBench imaging quality against dense: moving / hedgehog scene", "device s/clip warm"),
                   ("D: dense", "0.340/0.335/0.325", "", "9.20"),
                   ("L: first 2 forwards small (the cell's default)", "0.381/0.382/0.368 (+12 %, +14 %, +13 %)", "+0.022 / -0.004 (holds: the line is -0.005)", "6.88"),
                   ("T: 3 small + 1 refine", "0.331/0.328/0.309", "-0.035 / +0.005 (moving scene at or under -0.010: a miss if the look shows it softer)", "6.29"),
                   ("both scenes, 6 pairs", "", "L +0.009 (holds); T -0.015 (at or under -0.010)", ""),
                   ("VBench subject / background consistency against dense, moving scene", "", "L +0.005 / -0.011; T +0.022 / -0.001", ""),
                   ("L against D", "PSNR 14.6-16.3 dB (another clip from the same noise); luma +3.4 to +4.9 grey levels", "", "")],
          numbers_src=LR + "/table-hh.txt, table-vb.txt", seen="Fresh pairs of 12-07 (coordinator's updates of 03:58 and 04:39 PST 12-07).",
          seconds=("Dense 9.20 s, first 2 small 6.88 s, 3 small + 1 refine 6.29 s a 10 s text clip on the device, warm (the jobs' own logs; no speed job was run for this "
                   "page). Removing the cell's default costs about 2.3 s a clip. The 8.0 s line is for the stream clip; as a text clip dense is 1.2 s over it."),
          unknown="Whether a viewer sees 12-14 % more flicker: no video was watched. Whether serving runs this cell.")
WAITS["lowres-cell"] = "No separate 'after' file: the pair videos hold both arms side by side. The removal of the cell's default is queued, not landed."
LOOKED["lowres-cell"] = "I opened one crop sheet (hedgehog seed 44): D, L and T look equally sharp in stills. The flicker is a change over time; no video was watched."

# (h) ErosMax fast against 49 forwards: seed 43, and the every-switch-off arm
_sub("(seeds 44 and 42 only)", "(seeds 44 and 42; seed 43 was added on 12-07 and has rows of its own)")
_sub("43 was not rendered at 49 forwards", "43 is on disk too since 12-07")
_sub(" Seed 43 at 49 forwards.", "")
_f = _BY["stream-blur"]
_f["numbers"] += [
    _row(_f, "seed 43 alone (added 12-07): S as served", "1.26/1.29/1.23", "1.06/0.54/0.39", "-6.17/-6.71/-6.39", "", "10.48"),
    _row(_f, "seed 43: F fast 3+1", "1.32/1.60/1.42", "1.39/0.45/0.38", "-5.78/-6.08/-5.86", "0.757", "6.53"),
    _row(_f, "seed 43: 5 full-size steps", "1.25/1.36/1.26", "0.92/0.51/0.37", "", "", "11.80"),
    _row(_f, "seed 43: 49 forwards (full-steps file)", "1.14/1.44/1.15", "0.75/0.14/0.11", "about -1.8", "0.759", "152.21"),
    _row(_f, "seed 43, F against 49 forwards by task #1422's rule", "detail holds (+0.18/+0.16/+0.27)", "flicker MISSES (+85 % / +221 % / +246 %)",
         "luma MISSES (+4.0/+4.3/+4.1)", "background MISSES (0.757 against 0.759)", ""),
    _row(_f, "O: as served with every speed switch off (my mean of the table's three seed blocks)", "1.13/1.30/1.44", "1.05/0.51/0.34", "-5.76/-6.15/-6.05", "",
         "13.0 against 10.2 as served: 2.9 s slower"),
    _row(_f, "O against S: not visibly sharper (task #1422's read)", "PSNR 30.5 / 30.8 / 30.1 dB, PCC 0.986 / 0.987 / 0.984 (s44 / s42 / s43)", "", "", "", ""),
]
_f["crops"] = _lst(_f, "crops") + _ex([(FV + "/crops/furOS-s44.jpg", "fur: as served against every speed switch off, seed 44"),
                                       (FV + "/crops/signOS-s44.jpg", "sign: as served against every speed switch off, seed 44"),
                                       (FV + "/crops/diffmeanOS-s44.jpg", "mean frame-to-frame change: as served against every speed switch off, seed 44"),
                                       (FV + "/crops/fur-s43.jpg", "fur, the four arms, seed 43 (added 12-07)")])
_app(_f, "numbers_src", "; seed 43 and arm O: " + FV + "/TABLE.txt; the chat agent's as-served files of 12-07 are in " + CB + "/b6 (byte for byte the 12-06 set)")
LOOKED["stream-blur"] = LOOKED.get("stream-blur", "") + (" This run: the crops of arm O (every speed switch off) and fur-s43.jpg were not opened; 'not visibly "
                                                         "sharper' is task #1422's read as the coordinator passed it on.")
_f = _BY["sign-shimmer"]
_f["numbers"] += [_row(_f, "stream clip, seed 43 alone (added 12-07), sign / leaves: as served; fast 3+1; 5 full-size steps; 49 forwards",
                       "0.54 / 0.39; 0.45 / 0.38; 0.51 / 0.37; 0.14 / 0.11")]
_f["crops"] = _lst(_f, "crops") + _ex([(FV + "/crops/diffmean-50-s43.jpg", "mean frame-to-frame change, seed 43, four panels (49 forwards among them)"),
                                       (FV + "/crops/sign-s43.jpg", "sign, the four arms, seed 43")])
LOOKED["sign-shimmer"] = LOOKED.get("sign-shimmer", "") + (" Seed 43 (this run): I opened diffmean-50-s43.jpg: in the 50-steps panel the sign text and block grid are "
                                                           "dark; in the other three they show faintly, as the rows say. sign-s43.jpg was not opened.")
_f = _BY["darkening-erosmax"]
_f["numbers"] += [_row(_f, "seed 43 alone (added 12-07): as served", "-7.02/-6.17/-6.71/-6.39", "0.54 / 0.39"),
                  _row(_f, "seed 43: fast 3+1", "-6.40/-5.78/-6.08/-5.86", "0.45 / 0.38"),
                  _row(_f, "seed 43: 49 forwards (full-steps file)", "about -1.8 at all four frames", "0.14 / 0.11")]

# (j) HyperFlow: the fix's own pair (blx04 job 503 against job 450 of task #1419), seed 42 first
_f = _BY["hyperflow"]; _f.pop("pair_is_not_the_fix", None); _op = dict(_f["pair"])
_d42, _c42 = _made("hyperflow-s42", "seed 42: "); _d44, _c44 = _made("hyperflow-s44", "seed 44: "); _d43, _c43 = _made("hyperflow-s43", "seed 43 (the fix shows least): ")
_hb = HP + "/clips/hfp-ex4s-n107-f8-a-s%d-raw.mp4"; _ha = D19 + "/clips/hfs-ex4s-n107-f8-a-s%d-raw.mp4"
_f["pair"] = dict(before=_hb % 42, before_label="before, seed 42: H3_SOL_ATTN=1 (3 dense forwards, then 5 sparse: the preset before commit 81d383b479ef)",
                  after=_ha % 42, after_label="after, seed 42: dense attention on every forward, as served",
                  seeds="42 shown (the flicker is strongest here before the fix), then 44; 43 is the seed where the fix shows least (7 %)",
                  shape="1344x768, 107 frames, 24 fps (4 s start-picture clip, hedgehog ex4, still camera)", tree="3170ed33b257 (both arms)",
                  date="04:19 PST 12-07 (before), 12-06 (after)", box="blx04 job 503 (before, this task), blx04 job 450 of task #1419 (after)", export=RAW,
                  noise="equal per seed: s42 983304346682b242, s44 291b63a011ae4d3c, s43 8507da4331f361f4; prompt f5588a0c87f7", like=True,
                  differs="only H3_SOL_ATTN (1 before, 0 after)")
_f["diffs"] = _d42 + _d44 + _d43 + [(p, "earlier 10 s clips, " + l) for p, l in _lst(_f, "diffs")]
_f["crops"] = (_c42 + _c44 + _c43 + _ex([(D19 + "/crops/switch-diff-n107-s%d.jpg" % s, "task #1419's switch arms, difference sheet, seed %d: no arm visibly steadier than served" % s)
                                         for s in (43, 44)]) + [(p, "earlier 10 s clips, " + l) for p, l in _lst(_f, "crops")])
_f["extra"] = _ex([(_hb % 44, "before, seed 44"), (_ha % 44, "after, seed 44"), (_hb % 43, "before, seed 43 (the fix shows least)"), (_ha % 43, "after, seed 43"),
                   (_op["before"], "earlier 10 s clips: " + (_op.get("before_label") or "")), (_op["after"], "earlier 10 s clips: " + (_op.get("after_label") or ""))]) + _lst(_f, "extra")
_h = _f["numbers"][0]
_old = [(r[0] + " [earlier 10 s clips: " + "; ".join(h.replace(GRAIN, "") + " " + v for h, v in zip(_h[1:], r[1:]) if v) + "]", "", "", "", "", "") for r in _f["numbers"][1:]]
_f["numbers"] = [("clip (4 s, the fix's own pair)", "head still-pixel flicker", "fur detail f8/24/96", "luma f8/24/96 against the picture", "kept_min", "device s/clip"),
                 ("seed 42 before (H3_SOL_ATTN=1)", "3.64 (44 % of pixels still)", "1.63/1.92/2.65", "-0.6/-0.8/-10.4", "0.852", "6.63"),
                 ("seed 42 after (dense)", "2.76 (46 % still): -24 %", "1.54/1.91/2.35", "-0.7/-0.7/-9.0", "0.856", "7.69"),
                 ("seed 44 before", "3.16 (50 % still)", "1.84/1.84/2.63", "-4.5/-4.5/-9.7", "0.844", "first clip of the job, left out"),
                 ("seed 44 after", "2.35 (56 % still): -26 %", "1.75/1.73/2.61", "-2.8/-2.8/-7.5", "0.839", "first clip of the job, left out"),
                 ("seed 43 before: the seed where the fix shows least", "2.29 (36 % still)", "1.67/1.97/2.81", "-1.9/-2.1/-10.1", "0.853", "6.49"),
                 ("seed 43 after", "2.14 (47 % still): -7 %", "1.84/2.03/2.90", "-2.3/-2.5/-10.3", "0.855", "7.97")] + _old
_f["status_text"] = ("On ltx-rt and served (commit 81d383b479ef): every HyperFlow forward runs dense attention at full size. The fix's own before/after pair is now "
                     "rendered: a 4 s start-picture clip on today's tree with only H3_SOL_ATTN changed. Dense attention lowers the still-pixel flicker in the head "
                     "window by 24 % (seed 42), 26 % (seed 44) and 7 % (seed 43), for about 1.1-1.5 s more a 4 s clip. Fur detail and the background measure do not "
                     "move in one direction. On stills the two arms look alike: the gain is a change over time, and nobody has watched the videos yet. "
                     + _drop(_f.get("status_text"), "job 503", "device line"))
_app(_f, "rule_verdict", " The fix landed with no rule verdict; its pair is shown as measured, under no new pass/miss rule.")
_f["numbers_src"] = ("before: " + HP + "/rows/hfp-ex4s-n107-f8-a-s*-raw.txt and " + HP + "/bgkept/; after: " + D19 + "/pf-fur/hfs-ex4s-n107-f8-a-s*-raw.txt; seconds: "
                     "render_s of the two jobs' own records (/var/log/tt-device-broker/2026-12-07_103252_503.log); earlier rows: " + (_f.get("numbers_src") or ""))
_f["seconds"] = ("The fix costs about 1.1-1.5 s a 4 s clip: 6.5-6.6 s before against 7.7-8.0 s after (render_s of the jobs' own records, seeds 42 and 43; the first clip "
                 "of each job is left out; no speed job was run). This is a 4 s HyperFlow start-picture job, not the stream clip the 8.0 s line is for. " + (_f.get("seconds") or ""))
_f["unknown"] = (_drop(_f.get("unknown"), "job 503", "not rendered", "own pair") + " Whether a viewer sees the 7-26 % flicker gain: no video was watched.").strip()
WAITS["hyperflow"] = ("The fix's own pair is rendered (blx04 job 503 against job 450 of task #1419). Open: a person watching the diff videos; the remaining gap to "
                      "tt-metal main, Parshwa's branch and the authors' code is task #1419's.")
LOOKED["hyperflow"] = (_drop(LOOKED.get("hyperflow", ""), "job 503", "not rendered") + " The fix's own pair (this run): I opened the seed 42 stills only (diff stills at "
                       "frames 24, 48, 96 and the 2x head crops at frames 8, 24, 96). The background is black in both diff rows and only the moving characters are "
                       "lit; at frame 24 the 'before' row has a slightly wider lit outline around the hedgehog; the head crops are equally sharp. So my stills do not "
                       "confirm the measured flicker gain: it is a change over time. No video was watched; the sheets of seeds 44 and 43 and the switch sheets of "
                       "task #1419 were not opened.").strip()

# (k) darkening: today's pair (blx04 job 504 against job 453 of task #1419), seed 44 first
_f = _BY["darkening"]; _op = dict(_f["pair"])
_d44, _c44 = _made("darkening-r-s44", "seed 44, today's pair: "); _d43, _c43 = _made("darkening-r-s43", "seed 43, today's pair: "); _d42, _c42 = _made("darkening-r-s42", "seed 42, today's pair: ")
_lb = HP + "/clips/lxe16-ex4s-n243-f4-a-s%d-raw.mp4"; _la = D19 + "/clips/lxs-ex4s-n243-f4-a-s%d-raw.mp4"
_f["pair"] = dict(before=_lb % 44, before_label="before, seed 44: bf16 VAE encoder (H3_VAE_ENCODER_BF16=1) on today's tree",
                  after=_la % 44, after_label="after, seed 44: float32 VAE encoder, as served",
                  seeds="44 shown (the head window is darkest here before the fix), then 43; on 42 the head window is brighter than the picture in both arms "
                        "(media with no seed in the label are the 12-02 pair, seed 44, jobs 132 and 153)",
                  shape="1344x768, 243 frames, 24 fps (10 s LightX2V start-picture clip, 4 forwards)", tree="3170ed33b257 (both arms)",
                  date="04:27 PST 12-07 (before), 12-06 (after)", box="blx04 job 504 (before, this task), blx04 job 453 of task #1419 (after)", export=RAW,
                  noise="equal per seed: s44 3cf73970d8b8d41b, s42 8373e3a61427c5c3, s43 43ac775f2b95f8c3; prompt f5588a0c87f7", like=True,
                  differs="only the VAE encoder's number format (bf16 before, float32 after)")
_f["diffs"] = _d44 + _d43 + _d42 + _lst(_f, "diffs")
_f["crops"] = _c44 + _c43 + _c42 + _lst(_f, "crops")
_f["extra"] = _ex([(_lb % 43, "before, seed 43"), (_la % 43, "after, seed 43"), (_lb % 42, "before, seed 42"), (_la % 42, "after, seed 42"),
                   (_op["before"], "the 12-02 pair: " + (_op.get("before_label") or "")), (_op["after"], "the 12-02 pair: " + (_op.get("after_label") or ""))]) + _lst(_f, "extra")
_f["numbers"] = [_f["numbers"][0]] + [(("12-02 pair, whole frame: " + r[0],) + tuple(r[1:])) if r[0].startswith(("before", "after")) else r for r in _f["numbers"][1:]]
_f["numbers"] += [
    _row(_f, "today's pair, head window, seed 44 before (bf16)", "-2.0/-3.7/-3.7/-2.4"), _row(_f, "seed 44 after (float32)", "-1.7/-2.2/-2.3/-3.2"),
    _row(_f, "seed 43 before", "-1.8/-2.8/-2.6/-4.4"), _row(_f, "seed 43 after", "-1.6/-1.3/-1.1/-4.4"),
    _row(_f, "seed 42 before: brighter than the picture in both arms", "-2.2/+2.7/+2.8/-0.2"), _row(_f, "seed 42 after", "-1.8/+4.0/+4.1/+1.9"),
    _row(_f, "today's pair, other measures before / after (s44; s43; s42)", "head still-pixel flicker 1.42 / 1.18; 1.54 / 1.19; 0.96 / 1.06. kept_min 0.819 / 0.833; "
         "0.791 / 0.802; 0.646 / 0.602"),
]
_app(_f, "status_text", " Today's pair (same tree, only the encoder's number format changed, three seeds): float32 lifts the head window at frames 8 and 24 by 1.3-1.5 "
     "grey levels on every seed and frame 0 by 0.2-0.4; frame 120 is mixed (-0.8, 0.0, +2.1). That is too small to see on stills or in a difference video: the "
     "evidence is the measured luma rows. Seed 44 stays 2.2-2.3 under the picture after the fix (partial, as its rule says).")
_app(_f, "numbers_src", "; today's pair: " + HP + "/rows/lxe16-ex4s-n243-f4-a-s*-raw.txt, " + D19 + "/pf-fur/lxs-ex4s-n243-f4-a-s*-raw.txt")
_app(_f, "seconds", " Today's pair: 11.1-11.4 s a clip before against 11.2-11.5 s after (render_s of the jobs' own records): no time difference. This is a 10 s "
     "LightX2V start-picture job, not the stream clip the 8.0 s line is for.")
_f["unknown"] = (_drop(_f.get("unknown"), "42") + " Whether a viewer sees a lift of 1.5 grey levels: no video was watched.").strip()
WAITS["darkening"] = "The 'before' arm on today's tree is rendered (blx04 job 504). Open: the shadows stay about 2 grey levels under the picture after the fix."
LOOKED["darkening"] = LOOKED.get("darkening", "") + (" Today's pair: I opened the seed 44 2x head crops (frames 0, 8, 24, 120): the two rows look the same brightness; "
                                                     "a lift of about 1.5 grey levels is too small to see. The sheets of seeds 43 and 42 and all videos were not opened.")

# (l) old Eros reference-picture clips: not a fade
_sub("they darken late: luma", "not a fade: the job paints another, darker scene from frame 0 and stays level (whole-frame mean luma, reference clip against the "
     "start-picture clip at frames 0/24/96: s44 109.8/110.9/108.1 against 120.9/122.0/123.7; s42 94.8/96.7/101.3 against 121.1/122.2/122.5; s43 113.0/114.9/110.5 "
     "against 121.3/122.8/123.4). The head-window offsets against the start picture compare another scene: luma")
_sub("darken late", "show another, darker scene from frame 0")
_f = _BY["olderos-soft"]
_f["crops"] = _lst(_f, "crops") + _ex([(P + "/blur-olderos/regress/dark/luma-s44-R-S.png", "reference clips (R) against start-picture clips (S): mean luma per frame"),
                                       (P + "/blur-olderos/regress/dark/stills-s44-R-S.png", "reference clip against start-picture clip, seed 44: stills")])
_app(_f, "numbers_src", "; " + P + "/blur-olderos/regress/dark/luma-s44-R-S.csv")
LOOKED["olderos-soft"] = LOOKED.get("olderos-soft", "") + (" This run: I read the luma csv beside the two sheets (the reference clips are darker from frame 0 and "
                                                           "stay level); the sheets themselves were not opened.")

# (m) new block: repeated pose (held frames), open
_n = _new("pulse", "pulse", id="held-frames", name="Repeated pose (held frames): a frame that barely differs from the one before",
          models="Mystic, LightX2V, HyperFlow and ErosMax first+last clips (hedgehog, seed 44)", status="none",
          status_text=("Open: no fix, and the cause is not located. On the hedgehog clip of seed 44, 6-14 % of the frame steps are 'held' (the frame changes by under a "
                       "quarter of its neighbours' change): Mystic as served 13.8 % (whole frame) and 10.3 % (head window) on raw frames, LightX2V 7.8 / 9.1 %, "
                       "HyperFlow as served 6.9 / 9.1 %, the ErosMax full-steps first+last clip 6.0 / 7.8 %. It is in the raw frames, before the export. Seeds 42 "
                       "and 43 are free of it (0-0.9 %). TT Console's LightX2V shows it too (8.6 / 9.5 %), and so does tt-metal main's tree, so this branch did not "
                       "bring it in. Chili's locked-camera clip has none; base H3 at 49 forwards 0.4 / 0.9 %. In LightX2V, HyperFlow, TT Console and the ErosMax "
                       "first+last clips the held steps sit on one frame in four; in Mystic on one frame in three. Owner: task #1432."),
          fix="None yet.", commits=[], switch="None known.", served="The fault is in served clips (seed 44 of the hedgehog); there is no fix to serve.",
          rule=PU + "/RULE-held.txt", rule_verdict=("By line H1 of its rule (present at 5 % or more of the steps on raw frames, free at 2 % or less): present on seed 44; "
                                                    "free on seeds 42 and 43. Lines H2 and H3 (in the latents or after them; at which forward) are not answered yet."),
          pair=dict(before=MC + "/clips/mys-ex4-10-S-s44-raw.mp4", before_label="a Mystic as-served clip of seed 44, raw export (the arm of the table's first row)", after=None,
                    after_label="", seeds="44 (42 and 43 are free of it)", shape="1344x768, 243 frames, 24 fps", tree="see the table's own rows", date="12-06 and 12-07",
                    box="blx04 (task #1418's and task #1432's jobs)", export=RAW, noise="", like=False, differs="no 'after': there is no fix"),
          diffs=_ex([(MC + "/page/mys-ex4-10-S-s44-stack.mp4", "Mystic as served, seed 44: colour over difference times 8 (a held step is a near-black difference frame)")]),
          crops=_ex([(PU + "/look/my-S-s44-diff-f56-67.png", "difference strip, frames 56-67, Mystic as served, seed 44"),
                     (PU + "/look/em-S-s44-diff-f56-67.png", "difference strip, frames 56-67, ErosMax as served, seed 44")]), extra=[],
          numbers=[("clip (hedgehog)", "forwards, frames measured", "held steps, whole frame W %", "held steps, head window M %", "count of held steps by frame number mod 4"),
                   ("Mystic as served, seed 44", "8, raw", "13.8", "10.3", "5/6/6/7 (mod 3: 0/23/1)"), ("Mystic as served, seed 44, x264 export", "8, export", "16.4", "13.4", ""),
                   ("Mystic as served, seed 42", "8, raw", "0.0", "0.0", ""), ("Mystic as served, seed 43", "8, raw", "0.0", "0.9", ""),
                   ("Mystic, Chili's grid with the Euler step (arm KE), seed 44", "8, raw", "10.8", "11.6", "7/7/8/5 (mod 3: 0/26/1)"),
                   ("Mystic, LCM step, seed 44", "8, raw", "5.6", "5.6", "0/6/0/7"), ("Mystic, static-camera request text, seed 44", "8, raw", "10.8", "11.2", "5/7/7/7"),
                   ("ErosMax first+last as served, seed 44", "4, raw", "0.9", "4.7", "0/0/0/11"), ("ErosMax first+last as served, seeds 42 and 43", "4, raw", "0.0, 0.0", "0.9, 0.9", ""),
                   ("ErosMax full-steps file, first+last, seed 44", "49, raw", "6.0", "7.8", "1/0/1/16"), ("ErosMax start picture, seed 44", "4, raw", "0.0", "0.0", "0/0/0/0"),
                   ("LightX2V start picture, seed 44", "4, raw", "7.8", "9.1", "0/1/0/20"), ("HyperFlow as served, seed 44", "8, export", "6.9", "9.1", "0/1/0/20"),
                   ("base H3 dense, seed 44", "49, export", "0.4", "0.9", "0/0/1/1"), ("TT Console LightX2V, seed 44 (not like for like)", "4, export", "8.6", "9.5", "0/1/0/21"),
                   ("Chili, locked camera, seed 44", "8, export", "0.0", "0.0", "0/0/0/0"), ("Chili, seed 44", "8, export", "0.4", "1.7", "1/1/0/2")],
          numbers_src=PU + "/TABLE-held-existing.txt (task #1432, 04:05 PST 12-07)", seen="Task #1432's addendum of 04:05 PST 12-07; coordinator's update of 04:39 PST 12-07.",
          seconds="No fix, so no cost.", unknown="The cause: in the latents or after them, and at which forward it enters. Why only seed 44 of the hedgehog shows it.")
WAITS["held-frames"] = "No 'after' clip: no fix exists. Owner: task #1432."
LOOKED["held-frames"] = ("The numbers are task #1432's table; no video was watched. I opened one difference strip (ErosMax as served, frames 56-67): one frame in "
                         "four is nearly black, the pattern the table counts. The Mystic strip and stack were not opened.")

# === t1428 run 5181 section: coordinator's update of 05:08 PST 12-07 (HyperFlow: ltx-rt as served against tt-metal main, 4 s, same noise) ===
_f = _BY["hyperflow"]
_LM = "tt-metal main 87a83b29395d, blx04 job 505, rendered 04:33 PST 12-07"
_LS = "ltx-rt as served 3170ed33b257, blx04 job 450, rendered 23:23 PST 12-06 (07:23 UTC 12-07)"
_mn = D19 + "/clips/main-hf-ex4s-n107-f8-a-s%d-%s.mp4"; _sv = D19 + "/clips/hfs-ex4s-n107-f8-a-s%d-%s.mp4"
_f["pair"]["date"] = "04:19 PST 12-07 (before), 23:23 PST 12-06 (after)"
_mx = _ex([(_mn % (s, k), "seed %d, %s: %s; same noise as the served clip of this seed" % (s, kl, _LM))
           for s in (44, 42, 43) for k, kl in (("raw", "clip"), ("diff", "task #1419's diff video"))]
          + [(_sv % (s, "diff"), "seed %d, task #1419's diff video: %s" % (s, _LS)) for s in (44, 42, 43)])
_mc = _ex([(D19 + "/crops/fur-n107-s44.jpg", "seed 44, head at the start picture and at frames 8, 24, 96; rows: tt-metal main (87a83b29395d), ltx-rt as served "
            "(3170ed33b257), speed defaults off; blx04, 12-07. The three rows look equally sharp"),
           (D19 + "/crops/main-diff-n107-s44.jpg", "seed 44, task #1419's difference sheet of the main and served clips (two rows, no labels on the sheet): the rows "
            "look alike, the background is black, only the moving figures are lit"),
           (D19 + "/crops/fur-n107-s43.jpg", "the same fur sheet, seed 43: the three rows look equally sharp"),
           (D19 + "/crops/main-diff-n107-s43.jpg", "the same difference sheet, seed 43: no row is darker overall"),
           (D19 + "/crops/fur-n107-s42.jpg", "the same fur sheet, seed 42 (not opened)")])
for _k, _add in (("extra", _mx), ("crops", _mc)):
    _cur = _lst(_f, _k); _i = next((i for i, (p, l) in enumerate(_cur) if l.startswith("earlier 10 s clips")), len(_cur))
    _f[_k] = _cur[:_i] + _add + _cur[_i:]
_i = next(i for i, r in enumerate(_f["numbers"]) if r[0].startswith("seed 43 after")) + 1
_f["numbers"] = _f["numbers"][:_i] + [
    ("tt-metal main, seed 44 (87a83b29395d, blx04 job 505, 04:33 PST 12-07; same noise as 'seed 44 after', which is ltx-rt as served 3170ed33b257)",
     "2.35 (55 % still): equal to served", "1.69/1.73/2.90", "-3.0/-3.1/-8.6", "0.840", "first clip of the process, left out"),
    ("tt-metal main, seed 42", "2.97 (49 % still): served is 7 % lower", "1.48/1.82/2.23", "+0.1/+0.1/-10.2", "0.857", "not a timing: host load about 72"),
    ("tt-metal main, seed 43", "3.40 (55 % still): served is 37 % lower", "1.78/2.03/2.90", "-0.6/-0.7/-11.6", "0.855", "not a timing: host load about 72"),
    ("3-seed mean, main | served (task #1419's rows, also: sign-text flicker 0.226 | 0.228, leaves 0.208 | 0.205, frame-0 luma offset -1.7 | -2.6)",
     "2.91 | 2.42", "1.65/1.86/2.68 | 1.71/1.89/2.62", "-1.2/-1.2/-10.1 | -1.9/-2.0/-8.9", "0.851 | 0.850", "not compared")] + _f["numbers"][_i:]
_app(_f, "status_text", " Against tt-metal main from the same noise (4 s clip, seeds 44, 42, 43; main 87a83b29395d on blx04 job 505, 04:33 PST 12-07): "
     "the served tree is not worse than main on any measure. Head-window flicker is equal on seed 44 (2.35 | 2.35) and lower as served on seeds 42 "
     "(2.97 | 2.76) and 43 (3.40 | 2.14); sign-text flicker (0.226 | 0.228), leaves (0.208 | 0.205), fur detail and the background measure are equal within "
     "4 %. On the sheets of seeds 44 and 43 the two look alike.")
_app(_f, "numbers_src", "; main against served: " + D19 + "/pf-fur/main-hf-ex4s-n107-f8-a-s*-raw.txt, " + D19 + "/first/, " + D19 + "/bgkept/ and the records "
     "/home/smarton/fasth3/data/t1419/out/mhf/main-hf-ex4s-n107-f8-a-s*.json (task #1419; the 3-seed means are the coordinator's rows of 04:58 PST 12-07)")
_app(_f, "seconds", " Main against served has no timing: the main clips ran with host load about 72 and their records give the whole call, not the render.")
_app(_f, "unknown", " Which window the frame-0 luma row (-1.7 | -2.6) of task #1419 uses: in the head window I read -2.1 | -1.9 at frame 0. Whether the lower "
     "head flicker of the served tree on seed 43 (37 %) can be seen: its stills do not show it.")
WAITS["hyperflow"] += (" Served against tt-metal main at 4 s is on the page (task #1419's clips, blx04 job 505); Parshwa's branch and the authors' code are "
                       "still task #1419's.")
LOOKED["hyperflow"] += (" Main against served (about 05:12 PST 12-07): I opened the fur sheets and the difference sheets of seeds 44 and 43. Fur: the rows main, as "
                        "served and speed defaults off show the same pose and look equally sharp at frames 8, 24 and 96. Difference sheets (two rows without "
                        "labels): the background is black in both rows and only the hedgehog and the rabbit are lit; on seed 44 the rows look alike, on seed 43 "
                        "each row is the brighter one in some panels and no row is darker overall. So the stills agree with 'main and served look alike' and do "
                        "not show the 37 % head-flicker gap of seed 43: that is a number only. The seed 42 sheet was not opened and no video was watched.")
USER_READ += (" The chat agent's as-served files of 12-07 are in /home/smarton/chat-run/cb/b6 (HyperFlow, LightX2V and ErosMax clips of seeds 42, 43, 44 "
              "with crops; read only). By the coordinator's note of 03:47 PST they are byte for byte the 12-06 set, so they add no new clip here.")

# every fur-detail header keeps its mark, the new block's too
for _f in FAULTS:
    if _f["numbers"]:
        _h = _f["numbers"][0]
        _f["numbers"][0] = tuple(c + GRAIN if (("detail" in c or "fur" in c) and "flicker" not in c and GRAIN not in c) else c for c in _h)
        assert all(len(r) == len(_h) for r in _f["numbers"]), _f["id"]
