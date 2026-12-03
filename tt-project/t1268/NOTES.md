# Task 1268 notes (o426 account: X1-X6, C, P) — records only, nothing rendered

Run 4610, started 13:00 PST 12-03. Account read: tt-project/t1263/O426-ACCOUNT.txt l.208-224 (section X).

## Found so far

X6 (settled): account l.222-224. task 1123's table /home/smarton/fasth3/private/lightx2v-10eros/TABLE.txt l.66
"ErosMax full 0.79/0.76/0.72" is read by tt-project/t1123/same1123.py l.24-29 from
full-steps/clips/v1n-ex4s-10-f49-d-s44.mp4 = task 1143's arm D (defaults off), whose own script gives
0.86/0.83/0.79 (full-steps/VERDICT.txt l.42-44). Same clip, two scripts (two scales). Not different arms.
0.80/0.74/0.69 is arm C (defaults on). Both say soft. Chat check: todo.

X1 (partly): VERDICT.txt l.59-61 (11:07 PST 12-02, task 1143): "NOT met. Neither B nor D passes line 5 ...
base H3 full (E) is the one that looks right ... Sulphur 3 at 50 steps (task 1140) is sharp on the hedgehog
(1.04, 1.11, 1.10) but cuts to a new shot at frame 114." against TABLE.txt l.53-54 (task 1123, 10:46 PST 12-03):
"Plain Sulphur 3 (task #1140): the sharp one; it is the full-steps baseline that exists." Todo: 1239 cite, chat.

C (mostly): card = no full-steps recipe.
- full-steps/FILES.txt l.20-28 (card README of TenStrip/10Eros-Max as read by task 1143, 03:45 PST 12-02):
  '"raw" version is non-turbo for use with pika or other turbos.'; sampling setups for beta_5 all 4-8 steps;
  "No sampler, step count, shift or guidance is given for a non-turbo build." l.28: we run base H3's recipe
  (50 steps = 49 forwards, Euler, shift 12/3, no guidance), 1344x768, one pass.
- tt-project/t1166/SOURCES-card.md (summary made by two fetch agents 12:20-12:45 PST 12-02; not a raw copy)
  "## Answer" l.8-10: no source names a 50-step recipe or any recipe for the non-turbo file.
  "## Settings" l.14-21: steps ours 50, card none, users "20-30 steps" (D#64); sampler ours Euler, card none
  for non-turbo; scheduler ours shifted linear (ends 0.338028, 0.2, 0.0) vs ComfyUI simple (0.339077,
  0.204712, 0.0); shift 12/3, D#61 author "the normal model and b5 run 12"; guidance none.
  "## Sources" l.29-61: "No workflow JSON in the repository."; linked two-pass workflows are turbo only
  (lcm, pass 1 simple 8 steps, pass 2 linear_quadratic 3 steps at denoise 0.3).
  "## Not read" l.63-66: 18 closed threads, Civitai page, rest of the two workflow files.
- run 4311 (task 1166) cells_unrunnable: "card-recipe": "no source read (card, file list, discussions, example
  workflows) names a 50-step recipe or any recipe for the non-turbo file, so no run of ours can render 'the
  card's recipe' (tt-project/t1166/SOURCES-card.md)". Ran: ComfyUI CPU ref R (22 frames 448x256, 50 steps),
  device twin T (blx04 job 293), base H3 yardstick Y (job 294). R 0.66/0.66/0.65, T 0.65/0.66/0.66, Y 1.10/1.28/1.31.
- run 4335 (task 1183): v1n at 20 and 30 steps, hedgehog seed 44, 10 s 1344x768, Euler, 12/3, no guidance,
  four switches off; blx04 job 307 (one job, both arms, 235.4 s per its record). Both SOFT:
  0.90/0.86/0.86/0.88 and 0.89/0.86/0.85/0.82 against base 1.16/1.26/1.24/1.22.

P (partly): VERDICT.txt l.3-4 "no clip was watched in motion"; l.35-36 alley "the camera moves there, the
windows are not still and the difference video was not read: not decided". l.33 difference frame is hedgehog only.
Clips in /home/smarton/fasth3/private/full-steps/clips (bytes):
 10 s alley: h3-alley-10-f49-d-s6 7741562; v1n-alley-10-f49-a-s6 6914267; v1n-...-d-s6 7697362;
 v1nm025-alley-10-f49-a-s6 7774429; -d- 8278245; -t- 8278245; -of- 7491287; -og- 7674959; -oq- 7934256; -ox- 8102946.
 6 s alley (task 1159): v1n-alley-6-f49-a/n seeds 6-10; v1nm025-alley-6-f49-a/n-s6.
Todo: ls diff/, pages/, t1159/, clips/served.

## Todo
X1-X5 cites + chat checks (ttp said); C: can it run today; P listing; W; ttp notes; result.json.

## C answered (13:25 PST)
Raw card on disk: /home/smarton/fasth3/data/t1111/dl-card/tenstrip-README.md (88 lines, 7076 bytes, sha256 43ad266b8e41...,
same bytes as /home/smarton/fasth3/data/t1030/card/README.md). Workflow files: /home/smarton/fasth3/data/t1030/card/workflow/
SampleWorkFlowTwoPassOptimized/{Newer Ref2va ErosMax,Previous Hybrid ErosMax}/H3_Turbo_2Pass_ErosMax_v1_*.json (turbo, two-pass).
Card l.19-20 "WORKFLOW:" link; l.25 (v1.0) "Samples LCM/simple, 8-12 steps ... Using an upscale pass like in the workflows is
still optimal but single pass is better than the beta7 version. First pass MP resolution around 0.4-0.6"; l.36 (beta_7)
"12/3 shift, 8 step Euler/Simple or Er/SGM to start with on "8stepTurbo" versions. "raw" version is non-turbo for use with
pika or other turbos."; l.48 (beta_5) "It allows for a non-turbo version which is avaliable."; l.50 "Non-turbo full step audio
will always be better than audio on turbo versions."; l.52-65 "Some working sampling setups": er_sde/beta 4; er_sde/beta57 4-6;
res_multistep/simple 6-8; LCM/simple 6-8; LCM/beta 4-6; Euler/simple 4-8. No step count, sampler, shift, pass count or
upscaler for the non-turbo file anywhere on the card.
Can it run today: nothing to run (no recipe). Our 50-step and the users' 20/30-step runs fit 600 s jobs per records
(job 307: 235.4 s for both arms, run 4335; 10 s 50-step clips 103.6-145.9 device s, run 4232 table).

## P answered (13:25 PST)
No still-camera or slow-camera alley clip; no motion-compensated read (post1143.py l.230 and judge1159.py l.31,88-90 only make
frame-minus-previous x8 and |a-n| x8 videos). Difference videos exist for every alley arm:
/home/smarton/fasth3/private/full-steps/diff (1.7G): diff-{h3,v1n,v1nm025,s3}-alley-10-f49-*-s6.mp4 (47-68 MB each),
diff-v1n-alley-6-f49-{a,n}-s{6..10}.mp4, diff-v1nm025-alley-6-f49-{a,n}-s6.mp4, cross-v1n-alley-6-f49-a-s{6..10}.mp4,
cross-v1nm025-alley-6-f49-a-s6.mp4, diff-served-*-alley-s6.mp4. Not read for the alley: run 4232 message "did not read the
alley difference video"; VERDICT.txt l.35-36. RULE.txt l.21 windows "as near the end of the alley as they fit, since the
camera moves"; TABLE.txt l.2-3 "no stillness measure there". Run 4307 (task 1159): plants and wall windows 0.88-1.05 of
every step on the 6 s cache pairs. clips/ 208M; clips/served: served-{erosmax8,erosmaxfull,h3full,mysticfull}-alley-s6.mp4
(11623272, 6963482, 7602178, 7818615 bytes). Page: full-steps/pages/index.html.

## X answered (run 4614, after the host reboot; run 4610 was cut off)
Chat checks: `ttp said` gave back only the user's own messages, so they rest on a pattern scan of the `message` field of
runs 4120-4609 (result.json; posted verbatim to chat c3897f6). Times below are PST, from the result.json file times.
X1 baseline: VERDICT.txt l.59-61 (task 1143: no finetune is a baseline, base H3 full is) against lightx2v-10eros/TABLE.txt
 l.53-54 (task 1123), sulphur3/tip-vs-main/TABLE-TVM.txt l.101-102 and run 4579 (task 1239), run 4368 (task 1123).
 Decided for plain Sulphur 3: task 1143's rule tested arms B and D only (ErosMax, Mystic) and set Sulphur 3 aside for the cut at
 frame 114; run 4579: "cut 114 in main, job 142 and tip (331)", so the cut is in tt-metal main too. Chat: run 4232 message
 (about 11:15 PST 12-02) "As the baseline the 4 and 8 forward versions are judged against: base H3 full. Sulphur 3 at 50 steps
 is the sharp finetune (1.04-1.11 on the hedgehog) but cuts to a new shot at frame 114 there." Run 4368 (20:15 PST 12-02)
 "Plain Sulphur 3 stays the full-steps baseline". Ledger o426 line of task 1166 (16:57 PST 12-02) corrects its receipt text the same way.
X2 band: TABLE-TVM.txt l.13, l.50-52 (d331 OUTSIDE the band on B2 alone: leaves 0.209 against 0.20) against l.63-64, l.101-102
 (can serve as baseline). Same record, no conflict: RULE-TVM.txt l.74-76 (written first) "yes if step 1 stops or the look shows
 the gap is content and not flicker"; t1239/NOTES.md l.12-15: one content event at frames 32-53 (a hand enters the corner), 0.131
 with the corner left out. Decided: can serve. Chat: run 4579 has no message; 0.209 appears in runs 4507, 4589, 4602 messages
 as a number only. Not affected.
X3 device vs CPU: run 4284 (task 1140; same sentence in run 4238): Sulphur 3 + LightX2V 4 forwards 448x256, 28.8 / 29.0 dB,
 "So at this size our pipeline reproduces the authors' code." (11:34 and 15:26 PST 12-02). Run 4433 (task 1188, 01:23 PST 12-03;
 sulphur3/cpu-full/CONCLUSION.txt; t1188/NOTES.md l.137-144): 50 steps, not the same clip (latent PCC 0.99664, frames PCC 0.9783,
 hedgehog box 24.1 dB), same scene and quality. Run 4499 (task 1214, 06:12 PST 12-03): "Fed ComfyUI's own input, all 49 device
 forwards reproduce ComfyUI's output: error 2.7% to 6.0% (median 3.0%), PCC at least 0.9991"; conclusion undecided by its rule,
 reads as growth of small differences. Both stand (two recipes); for full steps task 1188's applies. Chat not affected.
X4 missing cells: run 4284 cells "s3-full-ex4 | done: blx04 jobs 142, 156, 163"; t1177/INVENTORY.md l.15-21 six rows "valid clip",
 l.39-40 "task 1140's hand-off named its cells differently ... not that the clips failed"; run 4334 message (18:19 PST 12-02)
 "Every open row already had a valid clip, so nothing was rendered twice." Decided for task 1177. Chat not affected.
X5 receipts: run 4232 summary "receipts are on o426 (and its three milestones)" against run 4368 and run 4433 summaries
 ("progress and no receipt") and the ledger (`ttp obligation show o426`): due 18:00 PST 12-03, "held open: #1123's hand-off is
 marked 'partial: 13 of 19 cells ...', acceptance not met". Task 1143's entries are on the ledger (lines 3-10) but the order is
 open. Decided for the ledger. Chat: run 4232's message has no receipt sentence; run 4182 (task 1143, 07:39 PST 12-02) said
 "The receipts for the Mystic full pair are refiled on the order with the corrected reading." No message says the order is closed.
X6: see top. Chat: no run message carries 0.79/0.76/0.72; run 4232 and run 4602 messages give 0.86/0.83/0.79. Not affected.

## W (not read or not found)
- Messages the coordinator wrote itself in the chat (only run hand-off messages were scanned; `ttp said` returns the user's).
- Card side: Civitai JSONs, the workflow JSONs' contents (names only), the 18 closed discussion threads no task read.
- No ffprobe run; sizes are from ls. Whether the 6 s alley clips of seeds 7-10 have a moving camera is not on record.
- Whether the ledger ever showed o426 as received and reopened.

## Times (correction, 13:20 PST 12-03)
The "answered (13:25 PST)" stamps above were estimates and are wrong: run 4610 was cut off by the host reboot at about
13:12 PST, so C and P were answered and the ledger was read before that. X was written at 13:19 PST in run 4614.
Sulphur 3 alley clips (ls, bytes): /home/smarton/fasth3/private/sulphur3/clips/ s3-alley-10-f49-a-s6.mp4 14419599,
s3-alley-10-f49-d-s6.mp4 15720787, s3h-alley-10-f49-e-s6.mp4 13220153. Hand-off: run 4614 result.json.
