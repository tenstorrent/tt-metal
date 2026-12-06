# Task 1385: per-request key for a text-only prompt on H3 frame requests

State (19:36 PST 12-05):
- Piece 1 code: branch ttp/t1385-h3-start-picture-jobs-a-per-request-key- head 3170ed33b257 (one commit on ltx-rt 17a93d75a765).
  Key MINIMAX_H3_PROMPT_KEYFRAMES: 0 = text-only prompt, 1 or unset = keyframes in the prompt (today's), else ValueError.
- CPU tests pass on the head; fail on the base (3 failed, 4 passed). ttp checks passed on 3170ed33b257. Ponytail review pass. Slop: none.
- Device test: chain `k1` (chain1385.sh, detached as chain1385a in run 4977), blx04 job 157, one load, 600 s, preemptable.
  Plan: ex4-10-unset-s43, unset-s44, unset-s42, zero-s43, zero-s44, zero-s42, optional one-s43.
  Output: /home/smarton/fasth3/data/t1385/out/srv (renders.jsonl, <name>.json, <name>.yuv, run.log).
- Compare against task 1380 job 127 (same tree base, /home/smarton/fasth3/data/t1380/out/srv):
  tree s42 crc ecad9bf0 latent 91b112e038af43a6; s43 8bcb13ab / 3c55131015720f8d; s44 a1b1961e / 7c84733e30954915
  text s42 crc ec926b4f latent c5de0d1a4bd345af; s43 59241e14 / 1f62b68aeae61fb1; s44 6d72ec85 / c1dbfe1f22ca0615
  unset must equal tree, zero must equal text, one must equal unset. If hashes differ: PCC on the yuv files via fasth3-cpu.
- Warm answer: read the first zero clip's program_cache_misses and seconds against later zero clips.

Next step:
1. When chain k1 ends: read renders.jsonl, compare hashes, read warnings.
2. Land piece 1: `ttp push` from the worktree, `ttp note "landed: <sha> ..."`, note to sulphur.
3. Piece 2 only when task 1380's `ROWS motion` note holds (dynamic_degree three-seed mean not lower by more than 0.10
   and the look finds the prompted action). Else hand off piece 1 and say piece 2 needs those rows.
