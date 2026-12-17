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

## Part D (follow-up 25176): the changed conditioning rows of proxy jobs 374 and 386 (records only)

Tree: proxy (tt-metal main a1a797985f28 + tt-inference-server PR 5712 switches; Console deployed identity unverified), blx04, single-clip driver, HyperFlow (hhs, 8 forwards) and HyperFlow-Flash (hfs, 6 forwards), first + last, 10 s 243 frames 1344x768, seed 42.
What the records hold:
| | job 374 (hhs p10 try 1) | job 386 (hfs p10 try 1) |
|---|---|---|
| log | data/t2058/out/hhs/run-p10-1217-032424.log line 1497 | data/t2058/out/hfs/run-p10-1217-040523.log line 1290 |
| error | `578 of 2016 video conditioning rows changed during denoising` | `615 of 2016 ...` (same text) |
| clip that tripped | hhs-ex4-n243-e-s42 (s41 first + last passed) | hfs-ex4-n243-e-s42 (s41 passed) |
| process before | 4 text clips n243 (s41-s44, bucket 76800, 0 condition rows) | same |
| sol_config at load | tau 1.25, dense_prefix_queries False, keep_video_reference_dense True, length_tensor True, trace_denoise on | same |
Which rows: all 2016 are the video conditioning block, `video_rows[:num_cond]` against a clone `anchor_rows` taken before the loop (pipeline_minimax_h3.py:3314, check 3655-3661); first + last has one block of rows_per_frame (1008 = 42 x 24) rows per anchor, 2 x 1008 = 2016, inside a cap of 2112 (line 2409, 410). Counted by row, not by index: the guard prints only `int((current != anchors).any(dim=-1).sum())`. Not recorded: the index range (the first 1008 against the second 1008, the first or the last picture), which of the two conditions the changed rows belong to, and a per-forward compare. The guard runs once, after the last forward (both loops finished: the `denoise breakdown` line is printed, 7 steady steps in 374, 5 in 386), so "at which forward" is not recoverable: only "by the end of the loop of the second first + last clip". The rows are read back from device (`local_device_to_torch`) only for [num_cond:] and the guard compares the host copy of [:num_cond] taken from the same array, so the record shows that the host rows in the array moved, not whether the device wrote them.
What differs in process state after text clips (all from the logs; the same driver, same arm, same tree):
| | failing: 374 and 386 (4 text clips, then first + last) | passing: 377 and 388 (first + last only) |
|---|---|---|
| e-s41 program cache misses | encoder 74, vae_encode 129, denoising 25, vae 0, audio 0 (text clips had built the denoising, VAE and audio programs) | encoder 84, vae_encode 132, denoising 104 (377) / 95 (388), vae 88, audio 208 (cold process) |
| `capturing trace` line (DEBUG, utils.tracing) | one, in the first text clip only (386 line 255); none in the first + last bucket before s42 | one, inside e-s41 (377: 11:36:40; 388: 12:12:58), then replay at s42-s44 |
| bucket states | rung 76800 (text) warm with a captured trace, then rung 82688 new (`_buckets.setdefault(rung)`, `release_traces()` when not warm, pipeline lines 983-986) | rung 82688 only |
| first step of e-s41 / e-s42 | 2.2 / 1.5 s (386); 15.4 / 1.6 s (374, includes a program build) | 3.3 / 1.6 s (388); 3.6 / 1.7 s (377) |
| result | s42 trips | s42, s43, s44 pass (377 four clips, 388 two) |
The one visible difference at the clip that trips is the trace: in the failing order the log shows no trace capture for the new bucket 82688 and the code sets `traced = trace_denoise and state.warm` (line 984), warm being set at the end of the first clip of that bucket; s42 is the first clip that takes the traced path there. In the passing order s42 is also traced but a capture is logged in s41. The records do not say whether s42 replayed a trace captured for rung 76800, a fresh one or none: that needs the one job that prints it (follow-up (b) of the 04:14 PST note: the changed row indices per condition and the trace state per bucket, same order, a text-then-first+last process; not run). The steady step times (1605 against 1623 ms hhs, 1514 against 1520 ms hfs) do not separate traced from untraced. Dense proxy arm with text before (job 371) and ours with his Sol settings (job 383) passed in the same order, so the trip has so far only been seen with his Sol set and the Flash/HyperFlow first + last order above; nothing was sent to him.

## Driver and env identity of the cited jobs (sha256; the same files serve every job: they are tracked in tt-project/t2058/ and equal the copies in data/t2058/job/)
- drive2058.py 01bbaa9969d9dbe84eab04bc7dd811dd89234ba2b782b526c8ac7ead1448cfe7
- job2058.sh 54c4b3d9060fac25dce1dc36c4f87525e35c99980a7a8000b97a64d556473c13
- env2058-his.yaml (proxy arms) ea3bfb4e2f2facca4e43de39d167817268ffa047ae6735625e8da662b0be7bbf
- env2058-ours.yaml (our arms) c1b395dbac468ddc6f959f6b54d91a27400fb3acbad6cb1c35f834646b8ba322
- the per-job spec (job id, file in data/t2058/job/, sha256):
  - 374 job-hhs-p10-1.spec 5a668a21c0836c8baba7e26948d683cffa7f915773b34e6422bd5e92b7e6d388
  - 377 job-hhs-p10-2.spec 8161ee7231b29892c12fabafd0287488b83e3c4576c39adba58d68aa214440bf
  - 386 job-hfs-p10-1.spec 663749be57a4f14ec50287113a8887b0fb71d1f1841a58ae50164f75e465923c
  - 388 job-hfs-p10-2.spec b722b6c35c9877db3632ce81766c14327426cd5b4e046ff953ee391e0a050d1a
  - 410 job-ovc-vr-1.spec 4b9f72a85bbcd59a5a98a034c96fe8d0cc3b61df93f25616d61aceb50a780681
  - 413 job-ovd-vr-1.spec ff4177a51c326f4fd5efd7c0149ecbba67a8a6b05837f8410d313bd10804d686
  - 414 job-ovc-vv-1.spec 67a8234b699a8fc518c8631ff145db83453ddcc10406682831009330d8e4341b
  - 415 job-ovd-vv-1.spec f09cfeaa9c3707d590038a4afaa34cf5af6b210753b979ae34511815ccb3d367
  - 418 job-hvs-vr-1.spec 59991db84cd16f741c1a537e1b386cdb53ccbb8b6dccbe17fe72b72ca4171ac2
  - 420 job-hvs-vt-1.spec b316ad5d3f31a176d05b0a6215891635b19411e591f6ccc34b9bd2df481f609f
  - 422 job-ovc-vb-1.spec 556e3bd8b3d201fd9a262bc414eeb237d313e4e9cdb4c294f3214d9b077c3672
  - 425 job-ovd-vb-1.spec 242ae58a2b2efe89b0a12924e2ca15ea1ad1c0f912c0e686f059d034d55b5584
  - 427 job-bf-br-1.spec fa8e1786a030996857793e264ab3f865e36ed2c35fb548b33b52a3838e2e502c
  - 428 job-bf-bw-1.spec aac0a1eba55f326db417a32f31bbc35275a92be4a4b10ccb7471ad2e39077a88
  - 357 job-hfs-p4-1.spec fda508ca876dbfaa9201a41e6ae70fe0f4768cad8839633aa38f945b9792f440
  - 365 job-hfs-p4-2.spec c463bdb28db631f1e6bfff329b2cdb9f5bc50343c8b1d6bedadc2dad389521f1
  - 367 job-ofc-p4-1.spec 8d8d53a25e80859f0cf80b277772134220cc82e316b0abfe68a2e40c267c8edb
  - 371 job-hhd-p10-2.spec f3c7e323028dc8506edfa99693e1330b944b55232d203ca2ec227bfe4cf7044a
  - 383 job-ohc-p10-1.spec 4cef484cb0923ba8587840f567a0af25325181d9eee1ca519c2818ab80de8539
  - 384 job-pair-pt-1.spec 3e398b195d05bb1e13ea02945005214bc8068ec1d25cb6e8ee9737697a5c84bd
  - 390 job-ofc-p10-1.spec b0e863eadd6a3f9e895d2568a3ef748f650eb94eccd5027c0be74522b27192b8
  - 395 job-pair-pe-1.spec 508612311d765a056bb82d7390c0b191a4c23c30d776eed155ff3b19aced5f75
- jobs 369 (hhd p10 try 1, spec job-hhd-p10-1.spec): a00cae098cb44bd3d32232980de3383c1ca6e8b21fd2bf398abef9ede50d2583. Jobs the specs above do not cover (box-side broker command line only): not saved.

## Final ROWS (task 2068, records only; nothing run)
- A: the pair manifests were corrected (per-call settings, pictures, voice, raw sound bound to each arm); ROWS note 61f14f1d7fccc366, report `fixmanifests-report.json`.
- B: first+last with a voice, ours 0f426385c2fe, single clip: the voice adds about 0.73 s; picture encode about 0.19 s, voice load+pad+key at most 0.007 s, voice encode+transfer+normalise about 0.72 s by difference (a ceiling, no timers exist inside `encode_references`).
- C: ours keeps all 4934 sink rows exact; the proxy (a1a797985f28, hvs job 418, keep=0) keeps 2918 exact and the 2016 picture rows sparse; no per-block receipt was saved; the 0.196 s per forward (1.18 s a clip) cannot be attributed from records, one same-job arm (reference rows exact vs sparse) would, not run.
- D: proxy jobs 374 (578 of 2016) and 386 (615 of 2016) tripped on the second first+last clip (s42) after four text clips; index range, which picture and which forward are not recorded; cause not established; one job printing changed indices and trace state would settle it, not run.
- ab-check: each bucket beside the earlier A/B of the same stage (task, saving per step); profiler overhead a bucket; a gap is reconciled or named: no profile bucket reported.
- gap vs 8.0 s: 10 at once with his Sol settings, picture references 13.77 s (5.77 s over), first+last with a voice 13.32 s (5.32 s over); open cuts (estimated, unmeasured here): voice encode up to 0.72 s a clip, tree difference up to 1.18 s a clip; gap left about 4.9 s and 4.6 s.
- sent: `ttp note --reply d891bd55d1ee8778` = note ad67d3911e86521e.
