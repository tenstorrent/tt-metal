# Task #1150 notes (order 2483: the four speed defaults off, ErosMax + Mystic 8 forwards, split, cost)

Times are PST, 2026-12-02.

## State (07:58)

- RULE.txt written 07:33, before any clip was opened: `/home/smarton/fasth3/private/four-defaults/RULE.txt`. Never rewrite it.
- The four env names and values are right in the render tree (ltx-rt 9cf21b09f31b): `MINIMAX_H3_AGMM_MODE=accurate`,
  `MINIMAX_H3_QKV_MM_FIDELITY=hifi2`, `MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2`, `MINIMAX_H3_SDPA_MM_FIDELITY=hifi2`.
  In serving they are `BASE_MATMUL_ENV` (sulphur `ltx_server/h3.py`), part of the DiT build env: set at worker
  start or model swap, never per request; `BASE_MATMUL_BOXES` is empty (on no box).
- Task #1125 renders the v1t four-off arm (its job 165 done: hedgehog 8 forwards; its job 187 in the line: alley
  8 forwards, optional 4 forwards). Not rendered here.
- Files: `drive_t1150.py` (driver), `run1150.sh` (job), `prep1150.sh` (data folder, done), `chain1150.sh`,
  `blx04-submit.sh`. Data folder `/home/smarton/fasth3/data/t1150` (ledger entries 6964, 6967; `jit` is a
  hard-link copy of t1143's).
- Labels: `v1tm025.b` = four off; `v1tm025` = four on (own-driver twin of arm A); `.ox` ring SDPA off only,
  `.og` matmul mode accurate only, `.of` FF-up hifi2 only, `.oq` to_qkv hifi2 only (the other three named on).
- Clip tokens: `ex4s-10-f8-a-s44` (hedgehog start frame, seed 44), `alley-10-f8-a-s6`; optional f4 of both.
- Proof of an arm from its record (`out/<label>/setup.jsonl` field `applied`, each clip's json): `agmm_pins` True =
  balanced, False = accurate (bucketed path); `agmm_mode_resolved`; `ff1_fidelity`, `qkv_fidelity`,
  `sdpa_fidelity`; `fidelity_env`; `ring_matmul_lofi`.

## Chains (detached from run 4183)

- `mb`: `chain1150.sh mb v1tm025.b ex4s-10-f8-a-s44,alley-10-f8-a-s6 ex4s-10-f4-a-s44,alley-10-f4-a-s6`
- `ma`: the same with label `v1tm025`
- Logs `mb.log`, `ma.log`, results `mb.results`, `ma.results`, end markers `mb.done`, `ma.done` in this folder.
- 07:48: every submit refused by FastH3's disk check (data folder 1158 G over the 1150 G line). The chains retry
  each minute (up to 1000 tries). Coordinator alerted (high) 07:52; user told the line is in the way (high relay
  07:56 and a queued notify).

## Next steps

1. `post1150.py` (from `t1143/post1143.py`): export crf 17, pairs (A left, B right), difference videos,
   method.py numbers on hedgehog pairs, face crops frames 150-154 box 760,380 224x256 on alley pairs,
   `clips/index.jsonl` from job records.
2. When `mb` and `ma` have clips: pair B with the front-door A clip and with the twin; `ttp notify` each pair.
3. Split on the worst pair (order `.ox`, `.og`, `.of`, `.oq`), four jobs at most (task cap 8 jobs).
4. Cost table from job records only; sulphur note the moment a pair shows the gain by RULE.txt.
5. TABLE.txt and pages/index.html under `/home/smarton/fasth3/private/four-defaults/`.
6. Obligation o423: progress every 2 h (`ttp obligation progress o423 "<evidence>"`).
