# Task 1361 notes (background kept on start-picture clips; order o497, message id 3283)

Times PST. Rule file: /home/smarton/fasth3/private/bg-kept/RULE-BG.txt (never rewritten; ADDITION 1 11:42, ADDITION 2 12:15).
Second rule for the Mystic arms: /home/smarton/fasth3/private/blur-mystic/RULE-MYSTIC-ADD-1.txt lines a-f with
/home/smarton/fasth3/private/blur-mystic-1352/RULE-MYSTIC-ADD-3.txt (seconds line 14.10 s).

## FINAL STATE at 14:25 PST 12-05 (run 4935): task done, nothing left running
- Answer: /home/smarton/fasth3/private/bg-kept/ANSWER.txt (sha256 in ANSWER.sha256), 14 sections, checked against the tables.
- (a) Mystic repaint: cause = the weights as served (v1tm025 = low-step ErosMax v1t + Mystic 0.25). Not two passes, not
  the sampler, not the refine strength, not the port, not the attention mode. No fix candidate (no arm reaches RULE-BG 5a
  or 5b on any seed). Why Chili keeps the sign: unknown.
- Mystic arms judged twice (job 039): Euler small + LCM refine, Euler both, one pass 8 LCM all MISS RULE-BG part 5 and
  RULE-MYSTIC-ADD-1. Nothing went to sulphur; no per-pass sampler key follow-up. Table: private/bg-kept/add1/TABLE.txt;
  darkening source: add1/dark-s44.txt (the Euler small pass's own decode, -14.2 at frame 120).
- (b) ErosMax 4 forwards seed 43: a regression of the served recipe (4 small + 3 full on f301/f302), not of the tree.
  Job 040 same-noise pair: one pass 4 Euler 0.61 KEPT, 4+3 0.19 REPAINTED. Table: private/bg-kept/erosmax4/TABLE.txt.
  Option (PARTIAL by part 5, a proposal for the coordinator): steps-4 start-picture jobs back to one pass 4 Euler.
- Stack read (CPU only, l0_stacks.sh -> /home/smarton/fasth3/data/t1361/m1/stacks.tsv, sheets stacks-s44.jpg and
  stacks-full-s44.jpg): on seed 44 ErosMax FULL + Mystic 0.25 keeps the sign at 49 forwards and with HyperFlow 8 /
  LightX2V 4; Sulphur 3 cuts on its own. One seed, clips on record as not clean (blur): the next lever, not a candidate.
- TT Console head row (console_head.sh -> /home/smarton/fasth3/data/t1361/console-head/rows.jsonl): D 6 / 9 / 6 px
  (s44 / s42 / s43), a tool row nobody looked at.
- Pairs: /home/smarton/fasth3/private/bg-kept/pairs/ (17 + PAIRS.txt; extra_pairs.sh made the 2 stack pairs and the 3
  Chili pairs; pairs1361.py the 12 job pairs). Sheets: private/bg-kept/sheets/ (10 + .key files).
- Device: blx04 jobs 039 (12:28-13:10 PST) and 040 (12:29-13:15 PST), both exit 0. The task's cap is used: no more jobs.
- Next lever (needs its own task and the coordinator's go): v1nm025 (/home/sulphur/models/v1/v1nm025.safetensors) with
  HyperFlow 8 and LightX2V 4, and through 8+3, seeds 42/43/44 from the same noise, all part-5 rows on the rule's export.

## Earlier state at 12:35 PST 12-05 (run 4904), kept for the record

- Steps 1-3 done: recipes table (recipes-raw.md), CPU read (M1 table /home/smarton/fasth3/data/t1361/m1/all.tsv,
  `python_env/bin/python3 -I /home/smarton/fasth3/data/t1361/m1c.py '<regex>'`; sheets /home/smarton/fasth3/data/t1361/sheets/
  mystic-s42/43/44.jpg and erosmax-s43.jpg, all read; classes are AI looks). FIRST note posted (see the task notes).
- Step 4: two broker jobs queued on blx04 at 12:28-12:29 PST, tree f08d45a1ebf1 (data/t1361/tree-f08d45a1ebf1):
  - chain a (detached chain1361a): job 039, label v1tm025, plan PLAN-a.txt (2e x s44/42/43, 2m x s42/43), optional OPT-a.txt
    (se s44, lc x s44/42/43). Clips land in /home/smarton/fasth3/data/t1361/out/v1tm025/.
  - chain b (detached chain1361b): job 040, label v1t, plan PLAN-b.txt (f4-2p and f4-eu on s43, s42; f4-2p s44), optional
    f4-eu s44. Clips land in /home/smarton/fasth3/data/t1361/out/v1t/.
  - One job per chain, cap 2 for the task. Chain logs: a.log, b.log here; rc files in the run folder of run 4904.
  - Page cache warmed before the submit (46.7 G of the v1tm025 cache leaves read in under 2 min; v1t leaf by detached warm1361).
- post1361.sh (CPU rows after each job; written by a helper during run 4904): see its header. If the chain did not run it
  (file missing when the job ended): `tt-project/harness/bin/fasth3-cpu bash tt-project/t1361/post1361.sh <label>`.

## Findings so far (CPU read; classes are AI looks on strips)
(a) Mystic repaint: not made by the small pass. Own one pass 8 Euler from the same noise loses the sign on 3 of 3 seeds
    (kept_min 0.37/0.14/0.14, seeds 42/43/44) as does own 8+3 (0.20/0.25/0.20). Two passes change the manner (camera tilts,
    sign slides up and out instead of plants growing over it) and make it earlier on seed 43. Serving 11-29 one pass: s42
    REPAINTED, s43 KEPT (0.56), s44 REPAINTED; 12-05 two passes: all three MOVED/REPAINTED. Chili KEPT 3 of 3; what Chili runs:
    unknown. Earlier records: the Mystic LoRA repaints at every strength 0.15-1.0 (t1109, t1110, t1112). Text jobs keep their
    own background (0.83-0.87), so it is tied to the start picture.
(b) ErosMax 4 forwards seed 43: served 11-28 (one pass) 0.58 KEPT -> served 12-05 (4+3) 0.23 MOVED/REPAINTED. ErosMax 8 of seed
    43 stays KEPT in serving on all three dates. Own 8-forward clips seed 43: full size one pass 0.54 (Euler) / 0.58 (LCM)
    KEPT; small pass alone 0.15 (LCM) / 0.23 (Euler); 1120x640 0.35. Points at the small pass of the two-pass recipe on this
    seed (a recipe change, not a code regression); job 040's own pair f4-2p against f4-eu on seed 43 decides (RULE-BG part 3).

## Next step (on wake)
1. `tail -3 tt-project/t1361/a.log tt-project/t1361/b.log`; `ls /home/smarton/fasth3/data/t1361/out/*/`; seconds per clip from
   the clips' .json (render_s) and run.log.
2. If /home/smarton/fasth3/data/t1361/post-<label>.done is missing, run post1361.sh for that label (above).
3. Judge: RULE-BG part 5 (m1/arms.tsv + sheets arms-s*.jpg as AI looks) and ADD-1 a-f + 14.10 s
   (/home/smarton/fasth3/private/bg-kept/add1/TABLE.txt); ErosMax seed 43 by part 3 (erosmax4/TABLE.txt, sheet erosmax4-s43.jpg).
4. Write /home/smarton/fasth3/private/bg-kept/ANSWER.txt (cause known or not for (a) and (b); candidate rows beside served
   and the TT Console LightX2V row; what serving must send; Chili look; model-card list; the sized CPU ComfyUI run as a
   proposal), pairs in /home/smarton/fasth3/private/bg-kept/pairs/.
5. Notes: to sulphur only if Euler in both passes passes both rules; follow-ups: per-pass sampler key if the Euler small pass
   passes both; ErosMax 4-forward recipe follow-up if job 040 confirms the small pass loses the sign on seed 43.
6. `ttp obligation progress o497` (every 2 h), receipt once ANSWER.txt is checked; result.json with `message` = the chat answer.

## post1361.sh (written 12:30-12:55 PST by a helper, checked on the clips that existed)
- Mystic rows: /home/smarton/fasth3/private/bg-kept/add1/{TABLE.txt,seconds.txt,dark-s44.txt} (TABLE's C and 2m-s44 rows equal task
  1352's table); pairs /home/smarton/fasth3/private/bg-kept/pairs/mystic-<arm>-s<seed>.mp4 with PAIRS.txt; sheets
  /home/smarton/fasth3/data/t1361/sheets/arms-s{42,43,44}.jpg (1400 px wide).
- ErosMax rows: /home/smarton/fasth3/private/bg-kept/erosmax4/{TABLE.txt,clips/}; pairs erosmax4-s<seed>.mp4; sheets erosmax4-s<seed>.jpg.
- Both: /home/smarton/fasth3/data/t1361/m1/arms.tsv (background-kept rows), post-<label>.log, post-<label>.done.
- Not checked on real clips: the 2e, 2m-s42/43, lc, se paths and the v1t clips (none existed). Read post-<label>.log first.
- chain1361.sh runs it after each job; the chain's rc in the run folder comes after it.
