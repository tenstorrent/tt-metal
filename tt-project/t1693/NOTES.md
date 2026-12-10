# Task 1693 notes (Flash 10 s text: LoFi on forwards 5 and 6, four-arm look folder)

State at 05:18 EST 12-10 (end of run 6531)

Done
- Rule committed before any clip: root commit f59a6e9b084f, `tt-project/t1693/{RULE.md,RULE-1686.md,ALLOW-rule.json}`.
- Toolkit committed on the task branch (head 21a394924d20 + this note): worktree `tt-project/t1693/` (chain1693.sh,
  job1693.sh, drive_flash1693.py, sec1693.py, stockeq1693.py, rows/qual/pack/fetch/probe scripts, RUN.md).
  Dry runs and self-test pass; nothing of it has run on a device before the chain below.
- One tree: ltx-rt d9649bb06011aba0e8272a4565e38fc8c6602122, build key a29b7b89691c.
- Change ledger: #8966 on yyz2-c21u08 (job folder t1693 in FastH3's lane folder).

Running
- Chain `j12-1693` (pid 4151216, started 05:15 EST by run 6531): stages j1 j2 pic on yyz2-c21u08, each device job
  under `ttp lock yyz2-c21u08`, at most 570 s, one job per stage (device jobs used: up to 2 of 6).
  j1 = fl1693a-stock + fl1693a-lofi-56; j2 = fl1693b-lr23 (arm B) + fl1693b-lr23-lofi-56 (arm D by the driver hook);
  pic = picture rows on yyz2-c31u02.
- Log `/home/smarton/fasth3/tt-metal/tt-project/state/runs/6531/j12-1693.log`, end file `.../6531/j12-1693.rc`.
  Check: `ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/6531/j12-1693.rc`.
- End lines: `CHAIN_DONE ...` rc 0; rc 6 = an arm failed; `CHAIN_FAIL stock-differs` = stock is not 1686's bytes
  (hand off blocked with both hashes from /home/smarton/fasth3/data/t1693/post/STOCK-EQ.txt); rc 75 = lane busy 15 min
  (launch again).

Finding (from code, not measured)
- The key MINIMAX_H3_SDPA_LOFI_FORWARDS does nothing after a low-res first forward on this tree (the full-size pass is
  a 5-step window and `lofi_steps` needs 6). Arm D is made by a driver hook that sets LoFi on clip forwards 5 and 6.
  Not yet known: whether the hook's LoFi takes effect on the device (the record's sdpa lines and the clip hashes
  against arm B will show it).

Next steps (next run; read small pieces only)
1. Read the chain's end line (tail -3 of the log), `/home/smarton/fasth3/data/t1693/post/STOCK-EQ.txt` (first line),
   the RULE-*-vs-fl1693a-stock.txt verdict lines. By-eye read of the look videos by a fresh subagent BEFORE numbers.
   `ttp note "FIRST: ..."` with per-seed rows and the verdict of forwards 5 and 6.
2. If 5,6 misses a seed: `BOX1693=yyz2-c21u08 ttp detach j3-1693 --idle-ok "waits on the lane lock" -- tt-project/t1693/chain1693.sh j3 pic`
   (arm C = forward 6, D = lr23 + forward 6).
3. Seconds: `[LOFI1693=6] BOX1693=yyz2-d30u08 ttp detach s1-1693 --idle-ok "waits on the lane lock" -- tt-project/t1693/chain1693.sh s1`
   (blocks A B C D A B C D in one process; add a change-ledger entry for yyz2-d30u08 first). Cut short: a second job
   with `PLAN1693S="A D C B A" LABEL1693S=fl1693t-blocks`.
4. Look folder `/home/smarton/fasth3/private/flash-look-1210/` (+ `ttp machines change add`): arm clips for seeds
   42/43/44, info text (prompt, seed, keys, tree, box, render time; how D was made), picture rows with background-kept
   share, background-stability rows (`/home/smarton/fasth3/private/background-stability/TOOL`), audio own-quality rows
   (1640's audio1640.py), VBench rows through fasth3-score --list (detached), side-by-side pairs stock left.
5. `ttp note "ROWS ..."`, rows into `/home/smarton/fasth3/private/flash-cuts/FLASH-BEYOND.txt`, obligation receipt o569,
   `ttp checks --target origin/ltx-rt`, ponytail review, hand-off with no_push.
Budget: $44 of $80 spent at 05:18 EST (the toolkit build cost about $35): keep subagents small.
