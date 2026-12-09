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
