
## Run 5004 (2026-12-05, hand-off about 23:10 PST): part A done, step 1c done, part B's first job submitted

Posted (ttp note): ROWS mystic-fullfile-textonly; ROWS mystic-fullfile-motion (22:43 PST); ROWS sulphur-note mystic-fullfile
(note 114ccb0601b6d6b7 to sulphur, text t1392/sulphur-note-fullfile.txt; 3 pair files under
/home/smarton/fasth3/private/blur-textonly/mystic-fullfile/pairs/); ROWS mystic-s44-swap (text t1386/rows-note-1c.txt).

Step 1c (blx04 job 197, table /home/smarton/fasth3/private/blur-textonly/mystic/swap44/job197/TABLE.txt): no arm holds.
Seed 44 kept lowest: base 0.29, H (first latent held) 0.83, S4 0.37, SE 0.41 (line 0.78). H worsens head fur at frames
8 / 120 (-10% / -8%) and lowers the seed 42 control (0.23 against 0.54). SE's "VOID?" in the table is only the driver's
mixed-arm warning; its Euler small pass ran. End condition met: no further arm, nothing lands.

Part B (the Mystic author's setup; arm AU, and AU4 if the load and the 600 s allow): blx04 job 212, chain chain1392b
(state/runs/5004/chain1392b.log and .rc; unit log t1392/au.log, done marker t1392/au.done; out dir
/home/smarton/fasth3/data/t1392/out/au, ledger entry #7488). Rule file
/home/smarton/fasth3/private/blur-textonly/mystic-author/RULE-AUTHOR.txt (never rewritten).
CPU measures: t1392/post1392b.sh, detached as post1392b (state/runs/5004/post1392b.log and .rc): it waits for the chain's
rc, then export, bgkept, perframe fur window, first.py, pairs (served Mystic text-only left), 2x fur crops, look sheets
and t1392/table1392b.py -> /home/smarton/fasth3/private/blur-textonly/mystic-author/job212/TABLE.txt, log/post.log.
The two scripts have NOT run on real clips yet: check log/post.log for FAILED lines (clip names; the served clips' path
.../mystic/clips/mys-ex4s-10-f8r3l-text-s<seed>-raw.mp4), fix and rerun `bash t1392/post1392b.sh` (resumable).

Next step, once post1392b.rc is there: read au.log (a failed job: its last 20 lines and first error line; known risk:
drive_t1392.py line 645 passes weights=None to policy.step_cache_default for AU), TABLE.txt (capped), the noise hashes
against job 156, an AI look on crops/s*-fur-f8-24-120.jpg beside Console's; then the end condition: A1 not met at any
frame -> no further job. Post ROWS mystic-author (every line holds or misses, the TT Console row, served Mystic's
tree-request and text-only rows, the differences from the author's workflow, seconds, crops, pairs). A1 met: at most 2
more blx04 jobs (3 for part B in all). Then tp-commit (au.state, au.log and au.done are left uncommitted while the
chain runs), obligation o497 progress, hand-off with the spend of task 1386 and of this task.
Dollar stop of task 1392: $40; about $38.5 spent at this hand-off, so part B's read goes to a continue follow-up.
