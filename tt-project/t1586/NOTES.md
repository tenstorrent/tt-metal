# t1586 notes (warm seconds HyperFlow 8-step / LightX2V, two trees, switch)

## State 2026-12-09 00:20 EST
- Coordinator update 00:13 EST: runs on blx04 (not exabox). One FastH3 job in the broker at a time; third in line after
  tasks 1577 and 1584. Submit nothing until `test -x tt-project/harness/bin/fasth3-blx04-turn`. Jobs <= 600 s,
  preemptable, own copy of blx04-submit.sh (names only changed). At most 6 jobs.
- Step 1 done: old rows in /home/smarton/fasth3/private/h3-warm-seconds/TABLE.txt (all from blx04).
  Add Console row: TT Console LightX2V 16-17 s per 10 s start-picture clip by its own job timestamps (relayed, 20:57 PST 12-08).
- Trees: 48f9f6a47a13 is an ancestor of tip 632e733c6260 (14 commits); HyperFlow 8-step and LightX2V code same in both.
- Driver to copy: tt-project/t1584/drive_flash1584.py (+ t1581/run1581.sh label `served*`, t1581/time1581.py table).
  Tokens `[w][h|l]<scene>s-n243-f<8|4|6>-<t|a|e>-s<seed>`; swap tokens swaph / swapf; rows results.jsonl, setup.jsonl.
- Prompt ex4 + pictures: /home/smarton/fasth3/data/t1429/cases.json, frames/ex4-first.png, ex4-last.png. Seeds 42,43,44.
- As served (records): H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_DYNAMIC_LENGTH=0; HF shift 12/3 8 fwd; LX 6/3 4 fwd.

## Next step
Write run1586.sh + drive copy + chain; plan: job A/B = tree 48f9 HF / LX, C/D = tip HF / LX, E = switch HF->Flash->HF.

## 00:22 EST 12-09 (after compaction 5)
- Step 1 done: /home/smarton/fasth3/private/h3-warm-seconds/TABLE.txt (old rows). Console row still to append (16-17 s).
- Gate tt-project/harness/bin/fasth3-blx04-turn absent at 00:22 EST: nothing submitted.
- Job script model: t1581/run1581.sh label `served*` already does h... and l... tokens (one process per adapter) with
  build worktrees/t1442-build + tree copy /home/smarton/fasth3/data/t1581/tree-<sha12> (mktree1581.sh), driver
  drive_flash1581.py; switch tokens swaph/swapf are in t1584/drive_flash1584.py.
- Next: check t1442 build matches 48f9f6a47a13 and 632e733c6260 (git diff --quiet $BUILD <sha> -- ttnn tt_metal),
  write t1586/{run1586.sh,mktree,drive1586.py,blx04-submit.sh,chain1586.sh}, lint, commit, wait for the gate.

## 00:27 EST 12-09 (after compaction 6): builds, jit, tokens

- Gate `tt-project/harness/bin/fasth3-blx04-turn` still absent at 00:26 EST: nothing submitted.
- Two builds (the tip has C++ changes over 48f9):
  - 48f9f6a47a13 -> `tt-project/worktrees/t1442-build` (74d30a3909cd; ttnn/tt_metal equal to 48f9). jit source `/home/smarton/fasth3/data/t1581/jit` (18G).
  - 632e733c6260 -> `/home/smarton/fasth3/data/builds/f1d42f712847` (`.fh-build-ok`). jit source `/home/smarton/fasth3/data/t1526/jit` (21G).
  - `/home/smarton/fasth3/data/builds/1544d8031e07` (key of 48f9) is unfinished: not used.
- Script models: `tt-project/t1581/{run1581.sh,prep1581.sh,chain1581.sh,drive_flash1581.py,time1581.py}`; submit template `harness/templates/blx04-submit.sh`.
- Driver tokens: `[w][h|l](ex4|mo)s-n243-f(4|6|8)-(e|a|t)-s(42|43|44)`; text needs scene `mo`, pictures `ex4`; `swapf`/`swaph`; `T1205_FIRST=hyperflow|lightx2v|flash`. COLD_S[243]=110, WARM_S[243]=30.
- `MiniMaxH3FlashPipeline.release` exists at 48f9 (pipeline_minimax_h3_flash.py:255); the driver's `_swap` back to HyperFlow does not call it.
- Jobs (at most 6, TIMEOUT=600, budget 570): A 48f9 HyperFlow, B 48f9 LightX2V, C tip HyperFlow, D tip LightX2V, E switch on 48f9, one spare.
- Next: write prep1586.sh, run1586.sh, drive1586.py, blx04-submit.sh, chain1586.sh in `tt-project/t1586/`; prep through fasth3-cpu; check + collect on CPU; device-lint; tp-commit; chain waits on the gate.
