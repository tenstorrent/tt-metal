# Task #1421: land every finished, reviewed fix still off ltx-rt; judge the dropped records

State at 23:15 PST 12-06, against origin/ltx-rt 74d30a3909cd. Finished; nothing is left running.

## Result
- Inventory: `scratch/INVENTORY.md` (117 refs of the last 21 days off ltx-rt, 97 finished code tasks
  whose landing record did not read as on ltx-rt). Built by `scratch/classify_refs.py`,
  `scratch/classify2.py` and `scratch/inventory.py` (shared git helper: `scratch/reflib.py`); its last
  section and seven rows were edited by hand after the build (a rerun of `inventory.py` keeps the
  corrected rows, not the last section).
- Class b (reviewed pass, code not on ltx-rt): none. Nothing was landed; no device job, no push.
- Records fixed with `ttp task FastH3 superseded` (15): #647, #769, #1104, #1327, #1022, #932, #706,
  #701, #702, #708, #720, #722, #822, #858, #1071. Table with heads and shas: last section of
  `scratch/INVENTORY.md`. Each reads "is on origin/ltx-rt" in `ttp landed --task <id>`.
- Upstream note c08ffca8c3ae5794: acked. None of the four ordered records was that fault.
- Notes posted: `scratch/note-inventory.txt` (22:47 PST), `scratch/note-done.txt` (23:12 PST).

## How the records were fixed
- `superseded` needs `refs/heads/<the task's recorded branch>`. For 11 tasks whose branch was archived,
  a local branch of that name was made at the recorded head, the record written, the branch deleted.
  No such branch is left.
- With `--ref origin/ltx-rt` a sha that is an ancestor of the branch head is refused; for a task
  whose own push landed part of its head (#1327, #1022, #932) the call without `--ref` records it.
- `scratch/holds.py <head> <sha>...` asks the harness's own half-the-lines rule (`ttp.landed._holds_part`), read-only.

## Corrections to the first inventory note (22:47 PST)
- f7838db0744 and 2aa2c934a83 are not on ltx-rt. The landed forms are 3fc308b8b8e4 (#702),
  62b9774ca86f (#708), 837397d5d01e (#720) and 6d1c59388101 (#722).
- The LTX draft PRs the inventory's refs belong to are 60209, 65293, 65294, 65295, 65339 and 66518.

## Left for the coordinator (class c, nothing with a passed review) and held (class d)
See the class c and d rows of `scratch/INVENTORY.md` and `scratch/note-done.txt`.

## Correction to the landing-done note (23:25 PST 12-06)
- Task #916's LightX2V LoFi ring default (head b797970ec7f1, commit 54ca1fdc3976) is not a decision
  item. A narrower form landed as c5ee48578d76 on 11-29 and ltx-rt withdrew the LoFi defaults on
  12-02 (e1d48ddcc360, 8b988449e157). `scratch/INVENTORY.md` has it as class a now, with three
  rows that had no code off ltx-rt (see its last section). Tally of the 117 refs: a 51, c 31, d 5,
  main 13, notes 17.
- Posted as `scratch/note-correction.txt`.

## Second correction and part B (23:41 PST 12-06)
- Three more refs are class a, not c: ttp/t767 and ttp/t840 (code on ltx-rt as 5cb1f0c2f2ef), ttp/t865-wip (landed
  form 2bf2a954ea51). First table: a 54, c 28. Four class c rows hold fewer lines off ltx-rt than the table said
  (#791 138, #900 31, #901 336, #1039 15). Details: scratch/INVENTORY.md, last sections; scratch/percommit.py.
- Coordinator's decision (update of 23:30 PST 12-06): nothing of class c lands, except task #1405 part B (f1bfedcc79a4) if its hold
  no longer stood. It still stands: note ROWS part-b (scratch/note-part-b.txt). No commit, no device job, no push.
- Nothing landed in this task; no device job ran. The notes branch is on origin (39b42930ecfd since
  23:50 PST, 71956bcaf95d since 23:56 PST 12-06; two earlier tries failed in the leak scan, whose git fetch of
  main's tip ran past 180 s). A later notes commit is pushed the same way at hand-off.
- Hand-off written 23:55 PST 12-06 (scratch/mkresult.py makes result.json). Nothing is left to do in this task;
  part B waits for the coordinator's decision.
- The hand-off check sent it back once (00:00 PST 12-07): its scan of the scratch scripts counted a git helper
  copied into four of them, a copy of the harness's holds rule, module-level tables and bare numbers. Fixed: one
  helper in scratch/reflib.py, holds.py calls the harness's rule, the bodies are in functions, the numbers have
  names. The scripts give the same rows as before (checked on one ref each). Hand-off written again after that.
