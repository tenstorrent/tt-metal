# fp32 CPU reference (text path of gemma-4-12B-it)
Files: ref_model.py (standalone torch fp32 model, per-layer API: RefModel.embed / layer(i,h,cache,start_pos) / head; query-chunked
attention, `new_cache(trim_sliding=True)` keeps only the last 1023 sliding K/V for long runs), make_goldens.py (gen: model-written
texts; gold: per-layer goldens), long_ref.py (long run), accuracy.py (KL/top-1 per bucket, role filters, PCC+gain). Goldens format: /home/ttuser/bringup-gemma4-12b-p300/goldens/README.md.
Threads: torch.set_num_threads(12); RSS ~70 GB for the fp32 weights (embedding stored fp32 and bf16).

## Validation vs HF (Gemma4UnifiedForCausalLM, fp32, eager attention; text weights loaded into the text config)
4 prompts (32, 48, 39, 1300 tokens; the 1300 one passes the 1024 sliding window): relL2 of logits 0 / 0 / 6e-7 / 2.4e-7,
max |dlogit| <= 7.6e-5, KL mean <= 1e-9, top-1 100%. (goldens/hf_validation.txt is the raw log; script: validate_vs_hf.py (hf|ref modes))
HF quirk quantified: HF scales the embedding by embed_scale.to(weight dtype). In the bf16 checkpoint dtype that is bf16(61.9677)=62.0 and the
product rounds to bf16. Reproducing it (RefModel(embed_scale="bf16")) vs exact fp32: relL2 0.3-1.9%, KL mean 7e-5..1e-3 (7e-3 on the
repetitive 1300-token text, top-1 97.4-100%). Goldens use "exact". The device must pick one knowingly: exact 61.9677 scale is the fp32 truth.

## Timing (CPU, 12 threads, host shared/loaded ~30)
prefill ~25-28 tok/s at 2K chunks; decode ~1.8-2.8 s/token (fp32 weights 48 GB read per token); gen of 4 texts 2h; 4096+256 long run 776 s (prefill 160 s).
Long run: long32k.* 32768-token prompt (python source files in chat template + question) + 256 sampled tokens; see log.

## accuracy.py
compare_logits(tt, ref, role=, offset=, ref_rows=) -> per-bucket (0-128,128-512,512-2K,2K-8K,8K-32K,32K+) KL mean/p95, top-1,
and the same on non-tool-output targets and on model-written targets only (row at pos p scored by role[p+1]).
compare_hidden(tt, ref) -> pcc, gain (LS fit tt~gain*ref), rel_l2, rel_l2_after_gain, row_pcc_min, max_abs.
long32k.safetensors: ids [32768+256], tail_logits [256,V] (row j = position 32767+j, predicts token 32768+j), sample_pos/sample_logits (random
positions across buckets up to 32K); .json has n_prompt and seconds. For tail rows use compare_logits(..., offset=32767, role=json role).
