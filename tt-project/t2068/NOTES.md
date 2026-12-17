# Task 2068 notes (records only; no_push)

## Part A done (10:5x PST 12-17)
ROWS: 32 manifests rewritten (26 of task 2058/2064 in /home/smarton/fasth3/private/t2058/pairs, 6 of task 2065 in .../t2065/pairs); each earlier file kept beside it as manifest.earlier-copy.json. Wrong before: (1) 12 vo manifests held prompt_error KeyError 'vo' (the case is in cases2064.json); (2) 9 vo manifests (e, r, v) named the hedgehog ex4-first.png instead of first.png/last.png and no roles, 3 voice manifests named no voice.wav; (3) `switches` was the process env at load: in task 2065 the 12 Sol-on entries (nosink and sink arms, 6 clips) read H3_SOL_ATTN=0 although the request keys ran Sol on (tau 1.25, dense 0/0, sinks off/on); the 6 ohd entries (Sol off) were right; (4) no sound binding. Added per arm: `effective` (tree, forwards, Sol on/off, tau, dense steps/layers/blocks, sinks, weights), `sound` (raw .audio.npy + sha256), inputs with sha256 (prompt, pictures with roles, voice). No clip, frame, row or posted number changes (frames_sha256 of every arm asserted equal to its row).
Script fixes: tt-project/t2058/pair2058.py (+ manifest2068.py) so new folders are right; one-time rewriter tt-project/t2068/fixmanifests.py, report fixmanifests-report.json.
Tree binding: 2058/2064 ours 0f426385c2fe, proxy a1a797985f28 ("proxy; Console deployed identity unverified"); 2065 on 11f4a10239ba (ohd from 2058 on 0f426385c2fe).
Read back: vo-n243-v-s44 (voice), vo-n243-r-s43 (references, proxy+ours), vo-n243-e-s42, ex4 same-submit (proxy pair), flash-st1 text, hyperflow-ex4 (ohk tau 1.0), 2065 ex4 e s42 (Sol on) and st1 t s43.
Side find: raw sound sha of 2065 `nosink` (ex4 e s42) equals task 2058 `ohc` and same-submit `poc1` (prefix 670a1493f1): sinks off is bit-identical to the older tree.

## Next: parts B, C, D, then final ROWS line, ttp note --reply d891bd55d1ee8778, result.json
