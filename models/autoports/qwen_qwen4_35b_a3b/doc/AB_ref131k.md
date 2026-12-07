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
