# Task 1226 notes (times PST)

Goal: does the pick (arm `mlev085`: tone match, then detail levelled to 0.85, on the fed-back picture only) keep a chained
LightX2V stream level over 16 clips on the hedgehog picture (ex4) and over 8 clips on a second picture (ex6)?
Rule written before any clip: `RULE-EXT.txt` (04:33 PST 12-03, sha256 3a00bdcc8206...). Never rewrite it.

## Set-up (done 04:38-04:50 PST 12-03)
- Copies of task 1205's driver and scripts, renamed: `drive_t1226.py`, `run1226.sh`, `chain1226.sh`, `blx04-submit.sh`.
  What differs is in each file's header: a plan token may carry its case (`ex6_<arm>-k<clip>`), clips go to 16, arm `mlev080`.
- Own data folder `/home/smarton/fasth3/data/t1226` (blx04 change ledger #7162), built by `prep1226.sh` from task 1205's
  folder, read only: tree at ltx-rt 51a4e808fa4c, the same weight-cache leaf links, jit copy, kept clips `lxhc-a-k1` and
  `lxhc-mlev085-k8`, frames ex4/ex6, cases.json. Nothing is written in task 1205's folders.
- Second picture: ex6 (live action, outdoor daylight, a woman on a rock beside a white yak; the hedgehog is a bright 3D
  indoor render). The inputs folder has ex1..ex6 only.
- CPU checks passed: `check1226.py` (plan tokens; the patched tone match + levelling reproduce task 1205's kept start
  picture of clip 8 pixel for pixel), `run1226.sh ... check`, the collect-only run.

## Jobs
- Chain `chain1226a` (label lxhc, plan `plan-abc.txt`: ex4 pick clips 9-16 first, then ex6 as served 1-8, then ex6 pick
  2-8; up to 3 jobs, exit 7 = the next job renders the rest). State: `chain1226a.state/.log/.results/.ran/.done`.
- (d) target 0.80 on ex4 (`mlev080-k2..k16`) only if the pick passes 1.6 in clips 9-16.

## Next step
1. When `/home/smarton/fasth3/data/t1226/out/lxhc/lxhc-mlev085-k16.json` exists: fold (a) on CPU, look at stills 8/12/16
   and the joins, `ttp note` rows first, ONE `ttp notify` starting 'pick over 16 clips:'.
2. When `chain1226a.done` exists: fold ex6's two rows, the same-noise pair, 1220's refold, REPORT.md line P and STATE.txt.
3. The second note to sulphur (reply to fd77ed7fa3f37dac): proposal if both hold, else the rows and what fails.
4. `ttp obligation receipt o473`, result.json.
