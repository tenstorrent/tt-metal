## c. The route comparison on CPU: our pre-pass against NVIDIA's route on the same Q and K (task 1880, 12-14)

Short: on the one fixture with Q and K, the two routes pick the same blocks wherever the threshold decides
(@@AGREE@@ % of @@FREE@@ triples; every difference comes from NVIDIA keeping its key centroids in bf16). The final
masks differ only by two policy rules of ours: the first key block of each device shard is always kept, and the
short last key block is never kept exact. D and S keep everything on the fixture's block class; only P is sparse
there. The one class where S is sparse has no fixture, and neither has the first + last + voice case.

### What ran, and what did not

- Fixture: task 1843's dump, Flash text case, seed 42, 4 s 1344x768, forward 1 of 6, original block 0, authors'
  code on CPU: Q and K after norm and rotary, 32712 tokens (text 100 + audio 356 + video 32256), 56 heads of 128.
  yyz2-d30u08 `/mnt/raid/smarton/fasth3-t1843/b0steps-bf16/{qr,kr}.pt`. It is the only saved Q and K: 512
  blocks of 64 tokens, the last one with 8.
- NVIDIA's `route_and_compact` was read, not run. It and the three kernels that feed it are Triton GPU kernels
  (NVlabs/Sana branch `sol-engine` at b4f23614124d, `models/minimax_h3/Sol-H3/h3_runtime/bsa_metadata.py:11-102`
  with the OR of hit, band and sink at `:82-89` and its wrapper `route_and_compact` at `:106-177`,
  `third_party/sol_attn/preprocess.py:102-241`, score and sink in `sparse_attention.py:740-835`); our hosts have
  no CUDA and no Triton. The comparison runs a line-by-line torch transcription of them:
  `tt-project/t1880/route_cmp1880.py` (branch fasth3-opt), with `python -I`, nothing of that repository executed.
- Ours is the CPU golden the device kernel is tested against at 98.5 % or better
  (`test_sol_prepass_minimax_h3.py:48-74` with `sol_prepass.py:108-180` at origin/ltx-rt bd5ff4ccf50e: band 1, first
  block of each shard forced, prefix query blocks dense). So the rows compare the two routes' arithmetic and
  policy. They are not NVIDIA's binary and not our device kernel's bits.
- Sample: the files sit on a box where this task may run no CPU work and the copy route is slow, so @@NBLK@@ of the
  512 blocks were copied (8 prefix blocks, the short last block, @@NVID@@ video blocks spread over the sequence,
  with our forced key blocks among them). A score of a sampled (query block, key block, head) triple is exact.
  The threshold also needs the mean and variance of all 512 key centroids; these are estimated from the sample
  and given to both routes alike. So the agreement rows do not hang on the estimate; the hit-rate rows do
  (row "each half of the sample").
- P's mask here is our tree's route (the arms of tasks 1736, 1762 and 1801 in section a). Parshwa's own tree
  (task 1791 `hs`) ran with dense prefix query rows off; that variant was not run here.
- No decoded clip was read and no flicker figure is cited in this section.

### Rows

@@TABLE@@

### Where the two routes differ

1. Arithmetic: NVIDIA stores the key centroids in bf16 (the buffer at `preprocess.py:348-352`, filled by the
   kernel at `:102-134`), ours keeps fp32. That flips @@DIFF@@ of @@FREE@@ threshold-only triples at tau 1.25,
   all close to the threshold. Read side by side, NVIDIA's formulas for mean, variance and threshold
   (`preprocess.py:142-241`) and for the score (`sparse_attention.py:782`) are the same as ours
   (`test_sol_prepass_minimax_h3.py:64-69`), so with fp32 centroids the hits are equal by construction: the script
   models this one difference and is not an independent test of the formulas.
2. Policy, ours only: the first key block of each device shard (blocks 64, 128, ..., 448: 7 beyond the sink) is
   always kept exact. NVIDIA keeps it only on a hit (@@RFORCE@@ % of the time on this fixture).
3. Policy, ours only: the short last key block 511 (8 tokens) is never kept exact. NVIDIA keeps it on a hit
   (@@RLAST@@ %), always for the band neighbour, and for prefix query blocks.
4. The same in both: the band of one block each side, sink key blocks 0..7, prefix query blocks 0..7 keep every
   key block.
5. Not compared: what each route does with the key blocks it does not keep (the pooled term), and the device
   kernel's own bits against the golden.

