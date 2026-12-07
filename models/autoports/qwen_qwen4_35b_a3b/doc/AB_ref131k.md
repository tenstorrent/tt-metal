# fp32 reference at accuracy_long (131072): long131 (ref131k agent, branch qwen4-ab)

## What
- Text `long131` (reference/texts.long131_prompt): 131200-token prompt = system + one user turn: a call-flow + review
  request, then huggingface_hub's download path pasted (file_download, _snapshot_download, _local_folder, constants,
  errors, utils/_http, _headers, _validators, _xet, _cache_manager, hf_file_system; files start at tokens 61 .. 74338)
  then hf_api.py cut at the budget, + generation scaffold (A's long2 recipe). Response = the port's own greedy (device
  sampling, top_k 1) continuation, B 1, prompt prefilled as served (tools/acc131k.py gen): every response position is
  >= 131199 > 131072.
- fp32 reference (reference/accuracy/make_reference.py long131, phase prompt then resume): logits at every response
  position + 256 user-text prompt positions evenly spaced over 32768 .. 131198. Data in /home/ubuntu/bringup/ref_ab
  (README there).
- Scorer: tools/acc131k.py score (one device job) + tools/acc131k_rows.py (CPU rows, intervals, bounds).

## Bounds (set before any device number)
- Response row (model-written, >= 131072): A's long rule, skill rule "within ~2 pt of short-context top-1, similar KL":
  KL mean <= 1.25 x short pooled KL, top-1 >= short pooled - 2 pt, where short pooled = reasoning + code + agentic
  (A's texts, from the first assistant token) measured in the SAME job on the same build.
- All long131 rows, if the v1 CPU emulation of long131 exists (precision_study long131 dense8_exp8_gr16, run after the
  fp32 reference if the CPU budget allows): A's v1 rule KL <= max(1.25 v1, v1 + 0.02), top-1 >= v1 - 1.5 pt.
- Prompt rows (user text) without v1: reported with intervals, no bound (user text is not comparable to assistant
  short rows; A's served user-text rows at 2-32K were KL 0.16-1.6).

## ETA history
- 10:47Z: fp32 prompt phase started 10:23Z (10 threads, nice 10, RSS ~17 GB, host load 15-26). Measured: GDN layer
  over 131200 tokens 87 s idle .. 220-250 s loaded; QSA layer 905 s (dense masked attention, quadratic). Estimate
  30 x 240 + 10 x 905 = 4.5 h -> prompt state ~14:55Z; resume over the response (~1-2K tokens) ~0.5 h -> fp32
  long131.pt ~15:30-16:00Z (needs the device response first). Then the v1 emulation (same cost) -> ~21:00Z if run.
  A sparse (gather) QSA path was tried and dropped: per-query gather of 2051 K/V rows costs as much as the dense GEMM
  at 131K (~0.25 s per 64 queries at 4 threads), no gain.
- 10:55Z: lead moved the CPU reference to qb2-120-p05t05 (16 idle CPUs, 228 GB RAM; its boards not used). Copied
  there under the same paths: the checkpoint snapshot (106 GB, ~17 min at 105 MB/s), ref_env, this worktree's model
  folder (git archive), long131_prompt.json. Chain there (ref_ab/remote_prompt.sh): fp32 prompt phase at 14 threads,
  then the v1 emulation prompt phase. The p06t04 run (at layer 5 of 40) is stopped once the remote one runs.
- 11:33Z: the copy took 42 min (23-35 MB/s, not 105). By then the p06t04 fp32 prompt run (niced 10) was at layer 14
  of 40 with the host load down (GDN 75-90 s, QSA 700-745 s per layer): ETA ~13:10Z, earlier than a restart on p05t05
  (~13:40Z), so it is kept; p05t05 instead runs the v1 emulation prompt phase (precision_study long131, 14 threads,
  started 11:31Z, GDN ~50-65 s per layer there; ETA ~13:00Z). Same prompt ids checked on p05t05.
  The device response (r131_gen) is still waiting for the board lock (queued 10:27Z).
- 13:04Z: device response (r131_gen, 12:55-13:04Z, snapshot e3dd893f58e = A's release code): generator init 238 s,
  served prefill of 131200 tokens in 129 chunks 232 s, 2048 greedy decode steps 7.2 ms/step. The response did not end
  within 2048 tokens (all thinking): it traces the download flow (snapshot_download -> hf_hub_download ->
  _get_metadata_or_catch_error -> ... -> _chmod_and_move) and lists candidate bugs citing functions from files that sit
  60-130K tokens back: coherent, no garble. Frozen as ref_ab/accuracy/long131_response.json (2048 tokens; N = 133248).
- fp32 prompt phase done 13:03Z (9591 s on p06t04). Resume over the response started 13:06Z on p06t04 (niced; short).
  v1 prompt phase on p05t05 at layer 31 of 40 at 13:05Z; its resume is chained there.
  Dry run of the scorer on A's build queued (r131_dry, skeleton positions, no logits needed).
- 13:08Z: **fp32 reference done**: /home/ubuntu/bringup/ref_ab/accuracy/long131.pt (1.1 GB; N 133248, stored 2304 =
  256 prompt + 2048 response positions, scored 2303). Resume over the response took 280 s. Sanity: fp32 top-1 vs the
  port's own response 97.1 % (NLL 0.22), i.e. the fp32 model at 131K agrees with the port's greedy text; on the sampled
  user-text prompt positions 38.8 % (fp32 argmax is <|endoftext|> at 25-40 % of them, at every range 32K-131K; A's
  long2 / long3 references show the same at 2-32K: a chat model does not model user text, so those rows are noisy).
- 13:40Z: **v1 emulation done** (p05t05: prompt 7365 s at 14 threads, resume 288 s), copied to
  /home/ubuntu/bringup/ref_ab/v1/long131_dense8_exp8_gr16.pt. v1 vs fp32 on long131 (reference/accuracy/score.py):
  response (assistant, n 2048) KL 0.0092 / p95 0.045 / top-1 97.17 %; prompt user text (n 255) KL 0.667 / p95 3.26 /
  top-1 77.65 % (32768-65536: 0.625 / 77.65 %, n 85). So the v1-rule bounds on this text: response KL <= 0.0292,
  top-1 >= 95.67 %; prompt 32768-131200 KL <= 0.834, top-1 >= 76.15 %. (A's v1 on 32K texts: long2 0.0073 / 97.07 %,
  long3 0.0096 / 96.46 %: the response row at 131K is in the same range, i.e. weight quantization costs no more at
  131K than at 32K.) The response row is checked against both rules (long rule from the same job's short pooled).
