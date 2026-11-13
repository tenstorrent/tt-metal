# t636 notes (H3 Turbo extras onto merged ltx-rt 3528cdce107)
- Ported: 9acec520340 -> 963d3377f9a (worktree branch ttp/t636-...), gate MINIMAX_H3_RECAPTURE_KEEPS_AUDIO (default on).
- Not ported: adaln-table (no host-table hooks on merged tree; #635), warm-scope (bucket-ladder/keyframe walk replaced by dynamic_length on 4x8), hyperflow-warm (no 3-step warm pass any more: common_av.py:505).
- Build: state/runs/2456/build636.log/.rc. Chain: tt-project/t636/chain636.sh (detached chain636 in run 2456) -> chain636.done, chain636.results, compare636.txt.
- Outputs: /home/smarton/fasth3/data/t636/out_{on,off}/home/h3_turbo_artifacts/*.mp4 (+ _t3s.png).
- Next: read compare636.txt, view the still, run ttp checks with the CPU test id, ttp push --own --detach.
## Run 2464 (2026-11-13 00:10 PST)
- chain rc=8 in run 2456: wrong test id; real id test_turbo_end_to_end[NOTSET-4x8-5s] (bf741989bc1). Build rc 0.
- Relaunched chain636 (run 2464): blx04 job 441 (on arm) queued, preemptable.
- ttp checks: 4/4 pass on 963d3377f9a (state/runs/2464/checks.log), after harness fixes 0cff07f5 + b25db766
  (ltx-unit/ref checks: unit dir on PYTHONPATH; tree ttnn.comparison for child interpreters) — base ltx-rt 3528cdce107 failed them, not our change.
- Next: on chain end read t636/compare636.txt + chain636.results, view out_on still, then ttp push --own --detach.
## Run 2468 (2026-11-13 00:27 PST)
- Round 1 jobs 441/444/447 failed exit 4 at collection: under the broker the id prefix is the device arch, not NOTSET. Now selected by -k (ba92ecc50ca); chain exits with its failure count; round r2 job 450 submitted.
