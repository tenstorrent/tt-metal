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

## Part C (follow-up 25228): who builds the Sol mask rows of the reference tokens, receipts, the 0.196 s per forward (records only)

"4934" is the whole always-dense prefix of the references clip (text + condition + audio rows in front of the video), not reference media alone: 2016 of its rows are condition (picture) rows (log `2016 condition rows`), the other 2918 are text and audio-target rows (4934 - 2016).

Our tree 0f426385c2fe (owner chain, top to bottom):
- `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py`: call at line 5282 passes `sink_tokens = l_len + num_cond + num_cond_audio + a_target`; `_set_sol_attention` (line 4644-4695) keeps the sink only if `schedule.sinks` (default True; the HyperFlow preset sets `sinks=False` in policy.py:97, but job 410 and 414 ran H3_SOL_* env, sink logged 4934 / 5449).
- `models/tt_dit/models/transformers/minimax_h3/transformer_minimax_h3.py:979-1003` `set_sol_request` and `_sol_route_constants`: one `SolRouteConstants` per padded rows/device, `.set(geo, sink_tokens)`.
- `models/tt_dit/models/transformers/minimax_h3/sol_prepass.py`: `build_constants` (line 111-175; sink columns = blocks whose first token is before the sink, line 153-158), `route_constant_factors` (226-250: `sink_cols`, `prefix_rows` = query blocks in the prefix), `SolRouteConstants.set` (304-345). Block = 64 tokens (BLOCK, line 57). `dense_prefix_queries` default True (line 115/274): the prefix's own query blocks attend all keys.
- per-layer: `attention_minimax_h3.py:381-410` (`set_sol_request`; Sol is off when `dynamic_length` is on, line 392).
Rule in words: reference rows are exact for every query (key side sink) AND their own queries are dense; the other rows go through the routed mask at tau; the 4 padding blocks (77824 - 77510 = 314 rows: 4 empty blocks, one ragged block of 6 tokens) are never exact.

Proxy tree (tt-metal main a1a797985f28; on disk data/t2058/tree-a1a797985f28; proxy; Console deployed identity unverified):
- `pipelines/minimax_h3/pipeline_minimax_h3.py:3462-3473`: `sink_ranges = _row_runs(cat[text_indices, audio_indices])` for ref2va, `sink_tokens = video_start`; `transformer_minimax_h3.py:735-749` `set_sol_request` uses the ranges only when `sol_config.keep_video_reference_dense` is False; `sol_attn.py:36-76` `MiniMaxH3SolConfig` (keep_video_reference_dense default True, `dense_prefix_queries` default False, env MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE); `sol_prepass.py:73-175` `sink_ranges`, `build_constants` (sink columns = blocks that touch a range, `_touches`).
- Job 418 (hvs, picture references) ran with MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE=0 (job2058.sh line 97) and the load log's sol_config `keep_video_reference_dense=False, dense_prefix_queries=False, length_tensor=True`: only text and audio rows (2918 of them, as ranges) are exact; the 2016 picture rows are routed like video rows. Ours (job 410) keeps all 4934 exact and their queries dense.

Saved receipts for the picture-reference arm (what exists; no per-block mask or block-dispatch dump was ever saved by either tree: `report_density=False` in the proxy, nothing in ours):
| item | ours ovc job 410 (0f426385c2fe) | proxy hvs job 418 (a1a797985f28) |
|---|---|---|
| packed / padded | 77510 / 77824 (9728 rows/device) | 77510 / 90368 (11296 rows/device) |
| condition rows | 2016 | 2016 |
| exact (sink) rows | 4934 (log `sink 4934`) | 2918 as ranges (derived from text + audio counts; the range list itself not logged) |
| Sol line / config | `Sol-Attn (tau 1.25, dense steps 0, dense layers 0, 9728 rows/device, logical 77510, sink 4934)` | load-log `sol_config=...tau=1.25, k_chunk=256, dense_prefix_queries=False, band=1, keep_video_reference_dense=False, length_tensor=True` |
| lengths per block | not saved; derivable: 64-token blocks, 152 per device (8 devices), 1211 full + 1 ragged (6 tokens) + 4 empty; sink touches blocks 0-77 (all on device 0) | not saved; 64-token blocks, 176.5 per device rounds to 177, padding 12858 rows |
Files: data/t2058/out/ovc/run-vr-1217-060527.log, data/t2058/out/hvs/run-vr-1217-065908.log, setup.jsonl of each arm, rows in results.jsonl.

Can the records attribute the 0.196 s per forward (ours 1.856 vs proxy 1.660 s a forward, single clip, 6 forwards = 1.18 s a clip)? No. Four things differ at once between the trees: reference rows exact-and-dense-queries (ours) vs routed (proxy); 77824 vs 90368 padded rows (the proxy runs 16% more rows per forward, which should make it slower, not faster); the tree code (our ring and Sol program vs main's); host load 47-48 vs 49-51. The proxy's reference rows being sparse and ours exact points the same way as the gap, but the records carry no per-component time. The earlier same-job dense-vs-Sol A/B (ovd vs ovc, 15.03 vs 11.26 s denoise on references, same tree) says Sol saves 3.8 s a clip there, which says nothing on the reference rows alone.
The one same-job arm that would (NOT run): ours at 0f426385c2fe, picture references, seeds 42-44, 6 forwards, two arms in one job from the same noise, padding 77824, sinks, tau 1.25, weights fixed: arm A = reference rows exact (today: sink 4934), arm B = reference rows sparse (sink 2918 as ranges, `dense_prefix_queries` off). Needs a code switch for B (ours has no keep_video_reference_dense), so it is a build task first; about 6 min device time on blx04 once built (arms as blocks, first clip of each dropped).
