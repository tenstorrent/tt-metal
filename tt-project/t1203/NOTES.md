# task #1203 notes (times PST; written 23:52 PST 12-02)

Scope since the coordinator's steer of 23:41 12-02: only the chained test. Four first+last-frame clips, 10 s, 1344x768,
each from the previous clip's last frame, LightX2V (h3-fast as served) against h3-10eros (10Eros-Max as served).
Weights belong to task #1204, the single-clip pair against main to task #1205. no_push: renders, measures, notes only.
Limits: at most 6 blx04 jobs and 60 box-minutes in all (T1203_CAP=6 in after1203.sh), 600 s preemptable, never 1200.

## Done
- Rule written first: /home/smarton/fasth3/private/lightx2v-served/chain4/RULE.txt (sha256 in a ttp note, about 23:45 12-02).
- Leaf compare (leafcheck.py; started before the steer, left to end): detached `leaf1203a`, rows in
  /home/smarton/fasth3/private/lightx2v-served/leafcheck-fl2v-v1.3.jsonl, table step1-weights.txt beside it
  (leafsum.py; after1203.sh writes it again at its end). At 23:52 PST 12-02: 60 leaf tensors read, 60 equal a fresh host merge
  with stochastic rounding, 0 plain, 0 equal to the base, 0 elements differ from our own leaf (data/t772).
- LightX2V chain: scripts are copies of task #1205's (drive_t1203.py, run1203.sh, prep1203.sh, blx04-submit.sh,
  chain1203.sh) plus a `clip_of` wrapper in the driver: token `ex4s-n243-f4-e-s44-k<1..4>`; clip 1 = ex4 first picture
  to last picture, seed 44; clip k = starts from clip k-1's last lossless frame, seed 44+k-1, end picture alternating
  (last, first, last, first). Label `lxhc` (served switches MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0, dynamic length
  off), tree ltx-rt 51a4e808fa4c on build worktrees/t1140-land. Prep and check passed; collect log t1203/collect.log.
- Launched about 23:46 12-02: `ttp detach --idle-ok "waits on the blx04 broker" chain1203 -- bash t1203/after1203.sh`
  (rc: state/runs/4413/chain1203.rc; chain log t1203/lx.log, state t1203/lx.state, job ids t1203/lx.ran).
  after1203.sh waits at most 10 min for task #1205's second job to be in line, runs `chain1203.sh lx lxhc <plan> - 3`,
  exports /home/smarton/fasth3/private/lightx2v-served/chain4/lx-chain4.mp4 (export1203.sh: each clip x264 veryfast
  crf 17, joined without re-encode) and sends the ttp notify with the path; a notify at 00:25 12-03 with the state if
  the chain's own has not gone out; then runs t1203/phase2.sh if that file exists; then touches t1203/after1203.done.
  Clips: /home/smarton/fasth3/data/t1203/out/lxhc/lxhc-ex4s-n243-f4-e-s44-k<k>.{yuv,json,start.png,rows.npy}.
- The tt-metal main build of mine (worktrees/t1203-main) was stopped: the steer names the built tree under data/t1186.

## Not done (next run, in this order)
1. h3-10eros chain: no driver yet. Serving's mode `h3-10eros` loads model_codes.Q7_FILE (sulphur ltx_server/h3.py lines
   87-160: 10Eros-Max with its 8-step distill baked in). #1194's and #1205's run scripts know only the labels hf* and
   lx*. Find an earlier task of ours that rendered 10Eros as served (`ttp task FastH3 list --all`), add a label to
   run1203.sh/drive_t1203.py (weights, steps, served env of that mode), and write t1203/phase2.sh that runs
   `T1203_CAP=6 bash t1203/chain1203.sh er <label> <plan> - 3`, exports er-chain4.mp4 and notifies. If phase2.sh exists
   before the LightX2V chain ends, after1203.sh runs it; else launch it detached yourself.
2. Serving's chain code was not read (ltx_server/h3_stream.py, streams.py, h3.py, hotswap.py; read only): how a stream
   takes clip k's last frame (decoded frame or file, re-encode, TEMPORAL_VF), which end picture and which seed clip k+1
   gets. The chain above uses the lossless last frame, seed+1 and alternating end pictures: write down what differs.
3. Measure script by RULE.txt (join change, brightness step and drift, flashes, static flicker in the two windows,
   sharpness) on the exports; difference video under the colour video at each join; crops; look at them before any
   claim. Tools to borrow: /home/smarton/chat-run/method.py, /home/smarton/fasth3/private/lx-fl-pops/repro/pops.py.
   CPU batches through harness/bin/fasth3-cpu.
4. Verdict line, notes to tasks #1204 and #1205 if LightX2V is worse, the report, `ttp obligation receipt o463`.
5. If jobs are left: the LightX2V chain on tt-metal main (built tree under /home/smarton/fasth3/data/t1186), same noise.
