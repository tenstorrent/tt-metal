# Task #1386 notes (run 4983, written 20:29 PST 12-05)
Order of work: the coordinator's updates of 19:36, 20:02, 20:15 and 20:24 PST 12-05 (the newest wins). Budget stop: $30 spent.
## Done
- Step 1, the pair on served Mystic (clips of blx04 job 156, task #1380's mys chain; equal noise by the clip records): rows in /home/smarton/fasth3/private/blur-textonly/mystic/TABLE.txt, AI look in /home/smarton/fasth3/private/blur-textonly/mystic/LOOK-MYSTIC.txt, pairs in /home/smarton/fasth3/private/blur-textonly/mystic/pairs/. By the rule: B misses (kept line on 1 of 3 seeds), F misses (head fur frame 120 -18.5%), K, Z, L and M(b) hold, M(a) waits for dynamic_degree.
- Rule file /home/smarton/fasth3/private/blur-textonly/mystic/RULE-MYSTIC-TEXTONLY.txt is read-only (chmod u+w, append a dated line, chmod a-w; log each sha256 in RULE-MYSTIC-TEXTONLY.sha256); sha256 87b6808f34c1524b40b8fbb243391e350672ebe426e5724e088cc7fa18f5d131 after the step 1b addition.
- Notes out: ROWS mystic-textonly, ROWS mystic-author-plan (step 3 on paper; a device job waits for the coordinator's go), pairs.
## Running (detached, run folder state/runs/4983)
- dd1386: fasth3-score --list /home/smarton/fasth3/private/blur-textonly/mystic/vb/list-dd.txt (six clips, dynamic_degree). When all six logs have a VB line: rerun table1386.py (python -I table1386.py > TABLE.txt.tmp, then mv), post ROWS mystic-motion (three-seed mean and per-seed, tree against text-only, M(a): not lower by more than 0.10 on the mean; the prompted action is seen in all six clips, LOOK-MYSTIC.txt), then at once the ONE sulphur note: ttp note --reply 225e7f3275c94fe1 with the motion rows, pass or fail, kept / flicker / head-fur rows one line each, commit 3170ed33b257 and key MINIMAX_H3_PROMPT_KEYFRAMES=0, ending [Authored by AI].
- chain1386: step 1b's one blx04 job. spec-lxtext.txt, job id in lxtext.state, end marker lxtext.done (0 = plan kept). Clips: /home/smarton/fasth3/data/t1386/out/v1nm025lx/v1nm025lx-ex4s-10-f4-2p-s{42,43,44}-x (arm XF, text-only) and the same names without -x (arm TF, optional plan, same job). Driver drive_t1386.py = task 1372's driver + a token tail -x for the text-only prompt; run1386.sh sets MINIMAX_H3_PROMPT_REUSE=0.
## Next steps
1. Step 1b read: check noise_sha256 of XF = TF = task 1372's clips (/home/smarton/fasth3/data/t1372/out/v1nm025lx/v1nm025lx-ex4s-10-f4-2p-s*.json), prompt_arm (0 against 1 pictures) and that prompt_sha256 differs; rows as post1386.sh makes them (point a copy at these clips, results folder /home/smarton/fasth3/private/blur-textonly/mystic-fullfile/): kept, head and chest fur, flicker, brightness, head drop, seconds, strips looked at (REPAINTED or not, sign readable at 50% and 100%), served Mystic's and TT Console's rows beside; verdict by the rule's step 1b addition (RULE-BG part 5 a to f against served Mystic's row); note ROWS mystic-fullfile-textonly; dynamic_degree through fasth3-score --list.
2. Step 1c (after step 1b's job has ended): from /home/smarton/fasth3/data/t1386/../t1380/out/mys/mys-ex4s-10-f8r3l-text-s44.yuv, CPU only (fasth3-cpu), the frame where the wall sign starts to change; a dated rule line; at most one blx04 job (chain1386.sh <unit> with spec-<unit>.txt), seed 44, same noise, arms in one model load (keyframe strength or noise level stronger; the small pass changed by existing switches); an arm with no existing switch is skipped and named; note ROWS mystic-s44-swap.
3. Obligation o497: progress at least every 2 h; receipt once the rows are delivered and checked.
## Added 20:31 PST 12-05
- motion1386.sh --post posts ROWS mystic-motion and the one sulphur note (reply to 225e7f3275c94fe1) once all six scores are in (exit 3 while one is missing; marker files motion-note.posted and sulphur-note.posted beside the table: never post twice). It is this hand-off's on_pass_cmd.
- The driver sets MINIMAX_H3_PROMPT_REUSE=0 per clip (the run script's line was not added). After the job check every clip record has prompt_arm (a missing one means a kept prompt copy was uploaded).
- Budget: the $30 stop leaves room for the motion notes only; step 1b's read and step 1c need a continue follow-up or a raised stop.
## Hand-off of run 4983 at 20:36 PST 12-05
- Posted: ROWS mystic-author-plan (20:31 PST). Step 1b = blx04 job 175 (state: lxtext.1 job 175; driver copy in the job tree carries the prompt-reuse line: 1; clip records on disk: 0).
- Handed off waiting on the scoring (dd1386.rc); on_pass_cmd = motion1386.sh --post. The light wake only checks /home/smarton/fasth3/private/blur-textonly/mystic/motion-note.posted and sulphur-note.posted (else runs the script once) and hands off done.
- Step 1b's read by the rule's dated addition, the note ROWS mystic-fullfile-textonly, its dynamic_degree list and step 1c are in the continue follow-up of that hand-off (the 30 dollar stop). Do not file it twice.

## Run 5004 of task 1392 (2026-12-05 about 23:10 PST): motion rows and step 1c done

ROWS mystic-fullfile-motion posted 22:43 PST (rows-note-motion-1b.txt). Step 1c: blx04 job 197 (unit mys1c), measures by
post1386c.sh, table by table1386c.py -> /home/smarton/fasth3/private/blur-textonly/mystic/swap44/job197/TABLE.txt;
ROWS mystic-s44-swap posted (rows-note-1c.txt): no arm holds; the swap on seed 44 follows the hold of the start picture
(H: kept lowest 0.83 against 0.29), not the first small steps (S4 0.37, SE 0.41), and H is no fix (fur -10% / -8% at
frames 8 / 120; seed 42 control 0.23 against 0.54). No further arm. The rest of task 1392 is in t1392/NOTES.md.
