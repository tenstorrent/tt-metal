# Task 2068 notes (records only; no_push)

## Part A done (10:5x PST 12-17)
ROWS: 32 manifests rewritten (26 of task 2058/2064 in /home/smarton/fasth3/private/t2058/pairs, 6 of task 2065 in .../t2065/pairs); each earlier file kept beside it as manifest.earlier-copy.json. Wrong before: (1) 12 vo manifests held prompt_error KeyError 'vo' (the case is in cases2064.json); (2) 9 vo manifests (e, r, v) named the hedgehog ex4-first.png instead of first.png/last.png and no roles, 3 voice manifests named no voice.wav; (3) `switches` was the process env at load: in task 2065 the 12 Sol-on entries (nosink and sink arms, 6 clips) read H3_SOL_ATTN=0 although the request keys ran Sol on (tau 1.25, dense 0/0, sinks off/on); the 6 ohd entries (Sol off) were right; (4) no sound binding. Added per arm: `effective` (tree, forwards, Sol on/off, tau, dense steps/layers/blocks, sinks, weights), `sound` (raw .audio.npy + sha256), inputs with sha256 (prompt, pictures with roles, voice). No clip, frame, row or posted number changes (frames_sha256 of every arm asserted equal to its row).
Script fixes: tt-project/t2058/pair2058.py (+ manifest2068.py) so new folders are right; one-time rewriter tt-project/t2068/fixmanifests.py, report fixmanifests-report.json.
Tree binding: 2058/2064 ours 0f426385c2fe, proxy a1a797985f28 ("proxy; Console deployed identity unverified"); 2065 on 11f4a10239ba (ohd from 2058 on 0f426385c2fe).
Read back: vo-n243-v-s44 (voice), vo-n243-r-s43 (references, proxy+ours), vo-n243-e-s42, ex4 same-submit (proxy pair), flash-st1 text, hyperflow-ex4 (ohk tau 1.0), 2065 ex4 e s42 (Sol on) and st1 t s43.
Side find: raw sound sha of 2065 `nosink` (ex4 e s42) equals task 2058 `ohc` and same-submit `poc1` (prefix 670a1493f1): sinks off is bit-identical to the older tree.

## Next: parts B, C, D, then final ROWS line, ttp note --reply d891bd55d1ee8778, result.json

## Part B (follow-up 25230): the 0.91 s reference-encode bucket of first+last with a voice (records only)

Tree 0f426385c2fe (task 2058, jobs 414 Sol ovc, 415 dense ovd; 10 requests at once NOT used here: single-clip rows, warm clips seeds 42-44, seed 41 is the cold clip and is dropped).
Bucket = row `sections.vae_encode` = log line `ref2va: reference encode` (whole `encode_references` call + keyframe rows).

| clip kind (single-clip, warm, s42/43/44) | dense ovd (job 415) | Sol ovc (job 414) |
|---|---|---|
| first+last with a voice, bucket | 0.928 / 0.901 / 0.915 (mean 0.915) | 0.909 / 0.923 / 0.912 (mean 0.915) |
| first+last, no voice twin (same job) | 0.175 / 0.186 / 0.191 (mean 0.184) | 0.188 / 0.190 / 0.187 (mean 0.188) |
| difference voice - twin (ceiling for voice work) | 0.731 | 0.727 |

Split (all in seconds; "by difference" = not timed by a line of its own):
| part | dense | Sol | source |
|---|---|---|---|
| picture encode (2 pictures, key hash, one batch, host posterior + keyframe rows) | 0.184 | 0.188 | no-voice twin of the same job (same pictures, same code path minus the voice) |
| voice load (wav read) + pad to 604 hops + media key hash | <= 0.007 | <= 0.007 | task 1722's host preparation, 7 ms, other tree (cross-job) |
| voice encode (device forward, 2 channels as batch) + `.cpu()` transfer + normalise | 0.724 | 0.720 | by difference; bounds from STAGE-TABLE-1707.md: audio 0.683 (tree 2714361fe8e8, job 683/688) and task 1722's forward 0.741 of 0.748 |
| cache hits | 0 | 0 | by construction: the driver forgets `_reference_rows`, `_keyframe_reuse`, `_prompt_reuse` each clip (row field `forgot`); `cache_misses` 0 in all warm rows (no compile) |
| sum | 0.915 | 0.915 | bucket mean 0.915: residue 0.000 by construction (the voice-encode line is the remainder) |

Reading: the sum within 0.02 s holds only because the voice encode/transfer/normalise line is taken by difference. The three of voice encode, device-to-host transfer and normalise are not separated in any log. The 0.72 s over the 0.19 s twin is a ceiling for all voice work (it also holds any picture-side difference between the two kinds); it sits inside the cross-job range 0.683-0.741 s for the audio encoder forward alone, so the forward is the bulk and transfer + normalise are under about 0.04 s together (upper bound from 0.741 vs 0.72: not resolvable).
Missing timer lines (none exist in the tree at 0f426385c2fe; `encode_references` references.py:244 logs only the whole call): picture key hash + picture `encode_clips`; `reference_media_key` of the waveform; wav load + pad; `encode_audio` device call (synchronised); `.float().cpu()` transfer; normalise; per-part cache hit/miss.
One device job that would give them (NOT run): same tree 0f426385c2fe with timers added in `encode_references`, ovc and ovd voice form, seeds 42-44, one clip each after a dropped cold clip, one job on blx04 through the broker, about 5 min device time (cold clip 40 s + 6 clips x 0.6 min incl. decode); both arms in one job.
