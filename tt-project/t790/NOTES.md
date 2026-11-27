# t790 notes (FastH3 Preview v1 on TT, plan #775 task D, order o93)

## State (00:35 PST 2026-11-27)
- Code: worktrees/t790, branch ttp/t790-nvidia-s-sparse-trained-4-step-h3-checkp, commits 53f09ef0e83c and 349d4a3f814b (review fixes:
  a test the base already passed is dropped, one docstring) on f5a3c0431f34 (ltx-rt tip). Loader takes FastVideo `.diff`/`.diff_b` keys; the Turbo pipeline reads the bundle's
  rungs [999, 749, 500, 250] from adapter_manifest.json (4 forwards, video shift 12, audio shift 3).
  CPU: `bash tt-project/t790/cpu790.sh` 54 passed, 1 skipped at 349d4a3f814b; on the base the new tests fail.
  `ttp checks` on 53f09ef0e83c stopped at ltx-unit-tests.sh: 7 failures, all in test_ltx_dit_trace_reload.py
  (AttributeError), a file this change does not touch; run 3004's checks show the same file failing.
  Ponytail review (opus): no block finding; its fix (the redundant test) and nit (docstring) are in 349d4a3f814b.
- Weights: /home/smarton/models/fasth3-preview-v1-lora (revision f509e629374c; dense-datafree and vsa-datafree, sha256
  checked by dl790.sh). Licence: both repos carry MiniMax's H3 licence terms (see hf-meta in data/t790).
- Real adapters on CPU (check790.py): dense-datafree merges 447 targets, none missing, none of a wrong shape.
  vsa-datafree is refused: 50 `to_gate_compress.set_weight` keys belong to the VSA-H3 attention we do not have.
- FastVideo source read: data/t790/src/FastVideo (a04639f), fastvideo/attention/backends/video_sparse_attn_h3.py.

## What the tip lacks for VSA-H3 at 90% (the vsa90-step cell cannot be measured yet)
1. video tokens regrouped into (4,4,4) cubes of 64 (ours: 64 consecutive tokens, frame-major; #768 regroups for Sol)
2. top-k per head and query tile (k = ceil(0.1 * video tiles)) in place of Sol's mean + tau * std threshold
3. the gate branch: per block `to_gate_compress` (Linear 5376 -> 7168, no bias) times softmax(coarse scores) @ pooled V
4. fine softmax over the kept tiles only (Sol adds a pooled K/V term for the dropped ones)
5. partial edge tiles (variable block sizes)

## Device run (blx04 broker, chain790)
- `ttp detach --idle-ok "waits on the blx04 broker" chain790 -- bash tt-project/t790/chain790.sh tt-project/t790/main.plan`
- Units: fasth3 (dense-datafree adapter, bundle rungs) and eros4 (10Eros-Max, 5 points), 158 and 243 frames,
  1344x768 t2va, seeds 0-4, dense attention. One cold eager gen, then 5 timed gens, each saved as seed<k>.mp4.
- Python from worktrees/t790 (pinned by COMMIT.t790), binaries from worktrees/t764 (else t772), kernels data/t772/jit.
- Converted weights: /home/smarton/fasth3/cache-t790 (links to #772's entries plus the merged FastH3 transformer,
  about 64G). TEMPORARY, outside ~/fasth3/data because that folder is at 690G of the 700G every chain enforces.
  Remove it when the device work is judged: `rm -rf /home/smarton/fasth3/cache-t790`, then close the blx04 ledger entry.
- The first fasth3 job writes the cache and is expected to end with exit 7 (out of time); the chain resubmits.
- Outputs: data/t790/out/<model>_f<frames>/{results.jsonl,run.log,seed<k>.mp4,done.r5}; chain state and results in
  data/t790/chain/main.*; after the last unit post790.sh writes data/t790/vb/*.log, data/t790/sheets/*.jpg,
  sheets/audio.txt and data/t790/summary.txt.

## Next step
1. `bash tt-project/t790/probe790.sh` exits 0 when the chain has ended. Read data/t790/chain/main.results and
   data/t790/summary.txt, look at data/t790/sheets/*.jpg (fasth3 on top, 10Eros-Max below).
2. A failed job: quote its last 20 log lines and first error line (data/t790/out/<unit>/run.last.log) before a cause.
3. Verdict, rows and clips to sulphur (`ttp note --to sulphur`), remove the cache, o93 receipt, final hand-off.
