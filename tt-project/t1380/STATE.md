# STATE task #1380 (read only this header on a wake; NOTES.md is the long record of run 4966, append nothing there)
Updated 19:45 PST 12-05 by run 4981.
DONE
- 8+3 ErosMax shape (jobs 127 srv, 129 full): rule, equal-noise proof, tables, pairs, ANSWER.txt (VBENCH section stale).
  Folder /home/smarton/fasth3/private/blur-textonly/t10 (TABLE.txt, pairs/, clips/, look/, vb/).
- Rule additions through 19:08 PST (motion M1/M2, further shapes M3); hash 8c60a996... in RULE-TEXTONLY.sha256.
- Notes sent: ROWS head window, ROWS chest fur, ROWS flicker+background (18:50), FIRST (18:37), ROWS head drop (18:12).
- drive_t1380b.py + run1380.sh labels mys/ero + chains1380b.sh written, checked (check, collect, token parse), committed 98bee4257097.
RUNNING
- detached t1380b (run 4981): chains1380b.sh = chain mys (served Mystic 8+3, 6 clips) then chain ero (18 clips:
  stream 3+1 Euler, stream as served 4 Euler, start picture 4+3 LCM). rc: tt-project/state/runs/4981/t1380b.rc
  clips: /home/smarton/fasth3/data/t1380/out/{mys,ero}/<label>-<token>.{yuv,json}; logs tt-project/t1380/{mys,ero}.log
- detached t1380dd (run 4966): dynamic_degree of job 127's six clips, exabox job 259194; logs t10/vb/*.dd.log
NEXT (in order)
1. ROWS motion note for the 8+3 shape (dd scores, M2 correlations, look at pairs) -> rebuild TABLE.txt, ANSWER VBENCH.
2. First sulphur note (job 127 rows; draft sulphur-note.txt, replace VBENCH_LINE), check task 1385 for a landed key.
3. post1380b.sh <shape> (mys8, st31, st4, ero4): export, measures, pairs under t10/pairs/<shape>/; per shape one
   ROWS note + one sulphur note (never bundled). ROWS pairs note after motion rows and the Mystic pair.
4. Hand-off: message-draft.md (@@VBENCH@@, @@SPEND@@), spend of tasks 1315 1339 1342 1345 1380, tp-commit --check.
NOTES SENT THIS RUN: update ack 19:30.
