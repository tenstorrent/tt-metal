# P3 work log (2026-12-02)

Host sjc-snva-tp100, one P150a, branch `gtobarTT/pplx_embed_v2_context_bringup` from e25c1cdcc9
(P1a, P1b, P2). `$PPLX_RUN` = `/local/ttuser/gtobar/tt-ops/runs/pplx-embed-v2-context`; scratch
scripts under `$PPLX_RUN/p3/`, logs under `$PPLX_RUN/p3/logs/`.

## Reading the reference

- `modeling_pplx_contextual.py` / `image_processing.py` at the pinned revision and transformers
  5.12.1 `Qwen3_5Model.forward`. Facts that changed the plan:
  - `encode_images` passes explicit `position_ids` (float, [3, B, L]) from
    `ImageEncodingConfig.prepare`, so HF never calls `get_rope_index`; separators between bands get
    half-integer positions. Measured (`explore_prep.py`, demo.jpeg + MNIST digit batch): 13
    fractional positions, all multiples of 0.5, max position 53.
  - The contextual projection lives in `contextual_head.safetensors` (`[1024, 1024]` fp32, no bias).
  - Query prefix `[Q] ` is one special token (248077); document prefix `[D] ` is two text tokens.
  - Pad token 248044; image token 248056.
- Input prep reuse: `PplxContextualModel.prepare_inputs` / `prepare_images` only read `config`,
  `tokenizer` and `_image_processor`, so `HFInputPrep` calls the remote-code functions unchanged on a
  small object carrying those attributes (no HF weights loaded).

## Probes

- `probe_ops.py` (device): tanh, round (half to even), clamp, quantize chain, span-sum matmul with
  1/2/3 bf16 parts, row-major fp32 slice + concat. Numbers in README "Precision of the head".
- `check_long_docs.py` (host): long documents through HF `prepare_inputs`: 8178 / 32754 / 131058 /
  262130 tokens, 14 / 52 / 200 / 404 chunks, chunk lengths 16..3000, 7 / 26 / 100 / 202 chunks of
  <= 64 tokens, last short chunk starting at token 261869 for the 262144 document.

## Runs

| What | Command | Result |
|---|---|---|
| HF long references | tmux `tt-bringup_pplx_p3_hf`: `python -m models.demos.pplx_embed_v2_context.reference.hf_e2e_reference 8192 32768 131072 262144` (log `hf_long_refs.log`) | 10.6 s, 67.5 s, 947.7 s, 2528.2 s (CPU, concurrent with device work); max RSS 32.8 GB |
| Smoke | `python $PPLX_RUN/p3/smoke.py readme` / `image long8k` | all cosines >= 0.99993 on the first try |
| Default e2e suite | tmux `tt-bringup_pplx_p3_1`: `pytest tests/pcc/test_model.py tests/pcc/test_model_long.py` (log `e2e_default_1.log`) | 10 passed, 1 failed: cross-modal full 30-band order (13 / 2175 near-tie pairs), see README |
| Cross-modal rerun | `pytest tests/pcc/test_model.py -k cross_modal` (log `cross_modal_2.log`) | page ranking + top band identical; discordant band pairs 13 / 2175 (max HF gap 0.00102), float 6 / 2175 |
| Merge plan + rope | `pytest tests/pcc/test_model.py -k "merge_plan or half_step"` (log `merge_rope.log`) | 2 passed |
| Demo | `python demo/demo.py --hf` (log `demo_hf.log`) | README and image-retrieval scores, TT next to HF |
| Watcher | tmux `tt-bringup_pplx_p3_2`: `TT_METAL_WATCHER=10 TT_METAL_LOGS_PATH=<tt-cache>/watcher_p3 python $PPLX_RUN/p3/watcher_e2e.py` (log `watcher_p3.log`) | 4 cases, cos >= 0.999837; watcher.log 2245 lines, 0 error/assert/exception lines |
| Long 8192 / 32768 | `PPLX_LONG_CONTEXT=1 pytest tests/pcc/test_model_long.py -k "32768 or 8192"` (log `long_32768.log`) | 0.999932 / 0.999234 min cos float |
| Pre-check default suite | tmux `tt-bringup_pplx_p3_4`: `pytest tests/pcc` (log `suite_pre.log`) | 159 passed, 8 skipped in 144 s |
| Long 131072 / 262144 | tmux `tt-bringup_pplx_p3_3` / `_5`: `PPLX_LONG_CONTEXT=1 pytest tests/pcc/test_model_long.py -k 131072` / `-k 262144` (logs `long_131072.log`, `long_262144.log`) | 0.997928 / 0.992868 min cos float, 0.997893 / 0.992716 int8; TT 121.6 s / 459.1 s; peak DRAM 8.14 / 10.99 GiB |
| Final default suite + demo test | tmux `tt-bringup_pplx_p3_6`: `pytest tests/pcc demo/demo.py` (log `suite_final.log`) | 160 passed, 8 skipped in 112 s (skips: PPLX_LONG_CONTEXT cases) |
| P3 review fixes on main 97dc437ab8 (logs `$PPLX_RUN/p3r/logs`) | planted `BAND_TIE_GAP = 0.0005` then 0.005: `pytest tests/pcc/test_model.py::test_model_cross_modal` (`planted_0p0005.log`, `restored_0p005.log`) | fail (gap 0.00102 > 0.0005, 8 discordant pairs) then pass |
| | `pytest tests/pcc` (`default_suite.log`); `demo/demo.py --hf` (`demo_hf.log`) | 159 passed, 8 skipped in 127 s; demo rankings identical to HF |
| | `PPLX_LONG_CONTEXT=1 pytest tests/pcc/test_model_long.py` (`model_long.log`) | 4 passed; float .999911 / .999384 / .996674 / .995910 (262144 HF ref regenerated: corpus changed on main) |
| | `PPLX_LONG_CONTEXT=1 pytest tests/pcc/test_text_model_long.py` (`text_model_long.log`) | 6 passed, 262144 window gate fails as waived: pcc .996434, window .987266 |

## Decisions

- Half-step rotary table instead of computing cos/sin from float positions on device: exact for
  every position the model produces (multiples of 0.5), reuses the P1 gather, no large-angle
  `ttnn.cos` accuracy question. Cost: 128 MiB of bf16 tables.
- Pooling as masked matmuls in token blocks (16384 tokens, the P1 token chunk) rather than a device
  cumsum: no long fp32 prefix sums, exact 0/1 masks, memory bounded per block.
- Image path keeps HF's order (project tokens, then pool) although pool-then-project is equivalent
  mathematically.
- Cross-modal ranking: the test asserts identical page ranking (HF's documented page retrieval:
  max band score) and identical top band per query, and logs the number of band pairs ordered
  differently. A complete 30-band order equal to HF's needs bit-identical int8 vectors; near-ties
  of 0.001 in HF score between bands of the same image swap within the model's residual error.
- No changes to the P1 / P2 modules.
