# Task 1412 notes for the next run

## Where things are
- Rule (read only): /home/smarton/fasth3/private/blur-olderos/cardref/RULE-CARDREF-OLDEROS.txt
- Drivers (this folder): ref1412.py (the card's workflow through ComfyUI's own code on CPU), ref1412.sh (one piece),
  refchain1412.sh (pieces of one forward each until the clip is whole), measure1412.py, post1412.sh.
- Data: /home/smarton/fasth3/data/t1412 (ledger entry 7582 on blx04, ends 12-13 18:00 PST). comfy-models/ holds hard
  links of task 1342's VAE and text-encoder files. Results for keeping go to the rule's folder (clips/, run/, rows.jsonl,
  table.txt, crops-*.jpg, SHA256SUMS.txt).
- Render output: /home/smarton/fasth3/data/t1412/ref/ex4-s44-f39-card-olderos
  run.log (every piece appended; `p1 sigmas [...]`, `p2 sigmas [...]`, `pN forward k/n computed in S s`),
  pieces.log (`piece N rc R in S s`, `projection: ...`), frames/0000.png..0038.png, done.json when whole.

## The chain's exit codes (tt-project/state/runs/5097/refchain1412b.rc; the first start's refchain1412.rc holds 1, the load failure)
- 0: the clip is whole (done.json, 39 PNG frames).
- 20: the first forward of a pass projected the whole chain past 20 h: STOP-20H.txt has the numbers. By the spec: post
  the projection and the cut proposed (fewer frames: 22 holds frame 8 only; or the first pass alone), hand off.
- 75: less memory free than a piece needs (240 GB before the text is encoded, 110 GB after) or under 60 GB while a
  piece ran. Restart the same command: it resumes from the pieces on disk.
- other: a piece failed twice in a row with that code: read the last 20 lines of run.log and its first error line.
  Restart resumes: `ttp detach refchain1412c --cores 4 --mem-gb 240 --resumable -- /home/smarton/fasth3/tt-metal/tt-project/t1412/refchain1412.sh`

## Next step once the rc is 0
1. `tt-project/t1412/post1412.sh` (one fasth3-cpu call, about half a minute): Console's row first as the script check
   (exit 7 if not 2.45 / 2.13 to 0.02), exports of the card clip (lossless ffv1, checked bit-exact, and the raw x264
   veryfast crf 17 mbtree=0), rows of card raw, card lossless, served sv, b41, f24, e8, table.txt, crop sheets,
   SHA256SUMS.txt, the run's JSON records copied to run/.
2. Look at crops-fur-look-a.jpg (card, Console), -b (card, served), -c (b41, f24): does the window sit on the head at
   frames 8 and 24 in every clip? A row whose window is off the head cannot be decided.
3. Verdict by the rule (STATE.md has this run's windows). Quote the run's sigma lists from run/p1-done.json and
   run/p2-done.json. Note `ROWS olderos-cardref` (verdict words first), then result.json with `message` for the chat.
   (A): name the card setting no device arm copied (er_sde with sgm_uniform 8 at 736x416, then simple 3 from sigma
   about 0.84 on the learned upscale) and the one device arm that would copy it, sized in seconds a clip.
   (B): the line 'old Eros softness is the model's own on this evidence' with its limits (one seed, 39 frames, an AI
   look, er_sde has no same-noise device twin).

## Result (17:05 PST 12-06, run 5105)
Chain rc 0; `post1412.sh` rc 0. Verdict by the rule: (B), the softness is the model's own on this evidence: card on CPU
1.00 / 1.52 at frames 8 / 24 against b41 1.04 / 1.57 and f24 0.96 / 1.37 (served 1.14 / 1.54, Console 2.45 / 2.13).
Everything is in /home/smarton/fasth3/private/blur-olderos/cardref/ (table.txt, crops, clips, run/, SHA256SUMS.txt).
The task is finished: no step is left. The data folder /home/smarton/fasth3/data/t1412 is ledger entry 7582 on blx04
(ends 12-13 18:00 PST).
