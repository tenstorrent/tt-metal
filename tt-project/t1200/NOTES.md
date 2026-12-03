# Task 1200 notes (Sulphur 3 + HyperFlow 8: what dissolves the banner)

All times PST. An AI reads stills, crops and difference sheets; nobody watches motion or listens to sound.

## State at 23:20 PST 2026-12-02 (run 4396): paused by the coordinator for user order 2698

- Paused: update of 23:14 PST (user message id 2698, the LightX2V first+last-frame order). No leaf build, no blx04
  job, no CPU reference until `/home/smarton/fasth3/private/urgent-2698-answered` exists. Then take the spec up at
  step 2.
- Nothing of this task ran on the device: 0 blx04 jobs, 0 box-minutes. No weight leaf was built. The CPU reference
  was never started. Nothing was deleted.
- Chain A (`chain1200.sh`, detached as `chain1200`, pid 702912) started 23:14 PST and ended by itself the same
  minute, before any submit: `s3hfc.done` = 13 (input check failed), `s3hfc.ran` and `s3hfc.state` are empty.
  It only read Sulphur 3's transformer files once (page cache) through fasth3-cpu.
  Cause, from `s3hfc.log`:
  `fatal: cannot change to '/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1108-main': No such file or directory`
  The main build tree (tt-metal main ef845e9eb28a, task 1108's) passed `runm1200.sh ... check` about 22:55 PST and
  was gone at 23:14 PST. `git worktree list` no longer has it, and no other checkout is at ef845e9eb28a.
  `tt-project/t1108/build1108.done` and `COMMIT.build` are still there. I did not remove it.
- Broker at 23:17 PST: job 360 running (sulphur), 362 queued (quad); none of mine.
- /home free: 448 G at 22:54, 385 G at 23:06, 384 G at 23:10, 386 G at 23:17 (leaf gate: 380 G).

## First steps when the pause ends

1. Main build: find where a build of tt-metal main ef845e9eb28a is now (`git worktree list`, task 1108's record,
   the urgent task's hand-off). If none: rebuild it in an own worktree on cores 16-31,48-63, then point `W` and the
   build checks in `runm1200.sh` at it. `bash runm1200.sh ef845e9eb28a370e7f7c19f3cba6dd46803dddc5 check leaf` must
   pass before the chain starts.
2. Check origin/ltx-rt's head against `OURS` in `chain1200.sh` (51a4e808fa4c). If it moved: say what differs under
   models/tt_dit, re-run `prep1200.sh`, set the new head.
3. Pre-checks (read only): `fasth3-box-health blx04`, `ttp occupancy blx04 --step test`,
   `ttp machines change list blx04`, `df /home` (380 G for the leaf).
4. Launch chain A:
   `ttp detach chain1200 --resumable --idle-ok "waits on the blx04 broker" -- bash tt-project/t1200/chain1200.sh`
   (leaf, like-main clip, flips if the banner stays, second seed pair; ends with `s3hfc.done`).
5. CPU reference (step 4 of the spec): still to write `ref1200.py` (copy of `t1194/ref1194.py` plus .npy saves)
   and `refrun1200.sh` (from `t1194/refrun1194.sh`; start only with MemAvailable 216 GB or more and task 1188's
   reference ended: no `/proc/*/cmdline` with `t1188/ref1188.py`; floor 60 GB). Launch right after the like-main
   job is submitted.
6. Twin drivers (448x256, 22 frames, per-forward states, main and ours) and, if like-main still changes, the
   first-forward compare: still to write.

## Done so far

- Rule: `/home/smarton/fasth3/private/sulphur3/hf8-cause/RULE.txt`, written 22:45 PST before any job,
  sha256 0565f001f74870fff01b43460f44f38a6cbdd802cf14cb74c08b326fe24111f6, read-only, never rewritten.
- Ledger on blx04: #7116 (data folder `/home/smarton/fasth3/data/t1200`), #7117 (result folder).
- Switch check against both trees (every main setting found has a switch on ours):

  | setting | main ef845e9eb28a | like-main job on ours |
  | --- | --- | --- |
  | dynamic-length path | on (`MINIMAX_H3_DYNAMIC_LENGTH`) | `MINIMAX_H3_DYNAMIC_LENGTH=1` |
  | attention matmul mode | balanced | `MINIMAX_H3_AGMM_MODE=balanced` |
  | to_qkv / FF-up / SDPA matmul fidelity | HiFi2 (hard-coded) | `MINIMAX_H3_QKV_MM_FIDELITY=hifi2`, `MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2`, `MINIMAX_H3_SDPA_MM_FIDELITY=hifi2` |
  | sparse attention | none | `H3_SOL_ATTN=0` |
  | low-res steps | none | `MINIMAX_H3_LOWRES_STEPS=0` |
  | step cache | none | `MINIMAX_H3_STEP_CACHE=0` |
  | AdaLN precompute | none | `MINIMAX_H3_ADALN_PRECOMPUTE=0` |
  | VAE encoder | bf16 | `H3_VAE_ENCODER_BF16=1` |
  | VAE decoder matmul fidelity | HiFi2 | unset (HiFi2) |

  Flips: f1 `MINIMAX_H3_DYNAMIC_LENGTH=0` (also puts audio trace and the encoder's dynamic length back),
  f2 `MINIMAX_H3_AGMM_MODE=accurate`, f3 the three matmul fidelities hifi4 plus `H3_VAE_DECODER_MM_FIDELITY=HiFi4`.
  Candidate with no switch if like-main still changes: `_mmrs_pin` (only with dynamic length) and whatever else
  differs under models/tt_dit.
- Heads: ours origin/ltx-rt 51a4e808fa4c (differs from job 343's b6a77fd244e6 only in a comment in `policy.py` and
  3 test lines, so job 343 stands as today's all-off leg); main ef845e9eb28a.
- Scripts here, each self-tested on CPU and clean under `ttp killscan`: `blx04-submit.sh`, `runm1200.sh` (main:
  leaf, e42), `runo1200.sh` (ours: lm, f1, f2, f3, d42), `drive_main1200.py`, `drive_ours1200.py`, `prep1200.sh`,
  `post1200.py` (export), `banner1200.py` (banner numbers), `diff1200.py`, `legs1200.py`, `chain1200.sh`.
- Known legs (task 1186, not re-rendered): main job 334 keeps the banner (lowest pcc 0.999); ours all-off
  job 226 = job 343 bit for bit, banner gone from about frame 129 / 125.

## Caps used

blx04 jobs 0 of 10, box-minutes 0 of 90, flips 0 of 3, first-forward compares 0 of 2, notifies 0 of 3.
