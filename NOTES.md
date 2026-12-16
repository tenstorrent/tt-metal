# Task 1968: low-res start rows (and start noise) on the host thread for text and reference requests

Base a4828ebf596f (task 1962). Code 0fde3bc76deb, tests 46d127a38cd9 (branch ttp/t1968-h3-low-res-start-rows-on-the-host-thread).

## Form table (draw 1 = start noise ~0.032 s, draw 2 = low-res rows ~0.066 s; "before" = a4828ebf596f)
| request form | before | where the shape / stage size is known | now |
|---|---|---|---|
| text (no pictures) | noise on thread, rows in line (`lowres` was False without keyframes) | `_lowres_stage` is host-only: stage known before the encode; no condition rows | both on the thread |
| first + last pictures (stream) | both on thread only when the request names the stage by env | same | unchanged |
| reference pictures, anchored (first/last) | both in line after the reference encode | shape (1, lh, lw) known before the prompt encode | both on thread, shape guard after the encode (mismatch -> in line) |
| voice only | both in line | no condition noise (shapes ()) | both on thread |
| voice + first + last (served) | both in line | as anchored pictures | both on thread |
| free picture / video reference | in line | shape only after `encode_references` | stays in line (cannot overlap the encode) |

Tests: `test_the_request_noise_is_drawn_on_the_host_while_the_prompt_is_encoded[text|voice+first+last]` fail on a4828ebf596f (`[False] == [True]`), pass on the head; full lowres file 196 passed; host-test set 785 passed, 3 skipped.
`ttp checks --tests <file>` gave "no verdict" (the project's pytest check is the fixed multi-file h3-host-tests.sh), so the narrowed run used `$TTP_RUN_DIR/narrow.sh` (project python_env, --noconftest, the two fasth3 plugins).

## Device kit (tt-project/t1968/, copy of task 1962's): drive1968.py (T1968_FORM text|voice), run1968.sh, chain1968.sh, blx04-submit.sh, env1968.yaml
Data: /home/smarton/fasth3/data/t1968 (job/, tree-head = a4828ebf596f's tree + head's two files). Arm `main` = tree before the cut:
text -> `_draw_request_noise_beside` called with no low-res stage; voice -> `h3_request_noise` executor runs in line. MINIMAX_H3_PROMPT_REUSE=0 so every clip encodes.
Blocks main/thread/thread/main, seeds 42-44, first clip of a block untimed (15 clips).

## Next
1. device-lint, text job, voice job (<=2 blx04 jobs, <=600 s), chain `bash chain1968.sh <name> text:1` etc. (run1968.sh args: budget label form).
2. Pairs: group timed clips by (round, seed); sha and audio_sha equal across arms.
3. Pass line >=0.05 s/clip and all pairs identical. Then ponytail lane, ttp checks, land branch, notes, gap-row, result.json.
