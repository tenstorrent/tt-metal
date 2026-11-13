# t636 notes (H3 Turbo extras onto merged ltx-rt 3528cdce107)
- Ported: 9acec520340 -> 963d3377f9a (worktree branch ttp/t636-...), gate MINIMAX_H3_RECAPTURE_KEEPS_AUDIO (default on).
- Not ported: adaln-table (no host-table hooks on merged tree; #635), warm-scope (bucket-ladder/keyframe walk replaced by dynamic_length on 4x8), hyperflow-warm (no 3-step warm pass any more: common_av.py:505).
- Build: state/runs/2456/build636.log/.rc. Chain: tt-project/t636/chain636.sh (detached chain636 in run 2456) -> chain636.done, chain636.results, compare636.txt.
- Outputs: /home/smarton/fasth3/data/t636/out_{on,off}/home/h3_turbo_artifacts/*.mp4 (+ _t3s.png).
- Next: read compare636.txt, view the still, run ttp checks with the CPU test id, ttp push --own --detach.
