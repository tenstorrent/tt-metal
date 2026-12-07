# Qwen4-35B-A3B at the agentic-models pins (port-to-pins stream)

Goal: the model running at tenstorrent/agentic-models `pins.json` (tt-metal 37178622 + `patches.json` tt_metal, vllm-tt-plugin
f6fe76b + `patches.json` vllm_tt_plugin, vLLM 0.32.0), so the agentic-models PR can merge without moving the repo-wide pin.
Work host: qb2-120-p05t02, `~/bringup-qwen4-ab-pins/` (owner: the pins agent). Notes kept here, cherry-picked by the lead.

## Setup on p05t02 (reproducible)

| item | where | how |
|---|---|---|
| tt-metal 37178622 + the 18 agentic-models tt_metal patches | `~/bringup-qwen4-ab-pins/tt-metal` (local commits: patches, then the model folder, then the port) | `ci/dependencies.py patch-metal`; build as deploy/images/Dockerfile vllm-server: `uv venv --managed-python --python 3.12`, `build_metal.sh --disable-profiler`, `create_venv.sh --python-version 3.12 --force` (`build.sh`, 35 min on 16 CPUs) |
| model folder | `tt-metal/models/autoports/qwen_qwen4_35b_a3b` | `git archive qwen4-ab` from p06t04, committed with `--no-verify` (the pin's pre-commit hooks reformat 8 files otherwise) |
| vllm-tt-plugin f6fe76b + its 9 patches, vLLM 0.32.0 | `~/bringup-qwen4-ab-pins/vllm-tt-plugin`, env `tt-metal/python_env_vllm` (a copy of python_env) | `ci/dependencies.py patch-plugin`, `docs/install-vllm-tt.sh` |
| checkpoint, goldens | `~/bringup` -> `~/bringup-qwen4-ab-pins/root` (symlink, so the model folder's `/home/ubuntu/bringup/...` defaults resolve) | HF download at the checkpoint's revision; `ref/goldens/decode_P200_T8`, `decode_P3000_T8` rsynced from p06t04 |
| served caches | `QWEN4_CACHE_ROOT=~/bringup-qwen4-ab-pins/root/qcache` | built at the pin by `tt/ensure_caches.py` (the CI first-start path) |
| device jobs | `devjob.sh` (MF/tools/devjob.sh adapted: lock, refuse when another process holds the boards, timeout, hang watchdog, tt-smi -r only after an unclean exit; a JIT build failure is clean), `rj.sh` (run + summary) | tt-smi from its own venv `smi_env` (none installed on the host) |

## API gap (measured)

Base of qwen4-ab: cc489da40e5 (4 Dec), 1,027 commits after the pin; the model folder is the only change on top of it.

Static checks (no device):
- Python: `tools/ttnn_names.py` over every tt/, tt/mk/, tests/ module at the pin tree: 0 problems (all ttnn names the
  model uses exist at the pin). The model uses none of the generic-op additions after the pin (ProgramSpec,
  compile_generic_op, run_compiled_program, globally_allocated_bound_later). Difference to note: at the pin
  generic_op's program-cache key does not include the io tensors' layouts (base does, #59915); the model's
  descriptors differ per layout anyway (CB formats), so no collision expected.
- Kernel headers: every tt-metal header the kernels include exists at the pin at the same path. No identifier the
  kernels use is missing at the pin. Diffstat pin..base of the directly included API headers: 23 files, +781/-247.
- Changed declarations the kernels call: `add/sub/mul_binary_tile(.., VectorMode)` and
  `sfpu_{sub,mul}_bcast_col(.., VectorMode)` (the VectorMode argument came after the pin, tt-metal ab63d1c1325 / #63529
  and Quasar refactors). Everything else the kernels call has the same declaration.
- vLLM side: the pinned plugin f6fe76b has no MambaSpec support (it came in plugin 557c89f #346, 2026-11-27, after the
  vLLM 0.33 bump). The adapter (tt/generator_vllm.py) keeps GDN state in vLLM MambaSpec blocks and uses
  `mamba_cache_mode=align` prefix caching. At the pins the hybrid packages (qwen3_6_35b_a3b) keep the recurrent state
  in model-owned slots and use plain attention prefix caching with `prefix_cache_recurrent_state_in_model`
  (patch vllm-tt-plugin-prefix-cache-model-recurrent-state). This is the largest gap.

Device results at the pin (p05t02):

| check | result |
|---|---|
| tests/test_mk_matvec.py (57 cases) | first run: trisc compile error, `add_binary_tile` with 4 args; after the compat header: 57 passed, 3 failed = `relay_chain[4-*]` (rpb 4), the same 3 that fail at the base (p06t04 devlogs mv_default) |
| tests/test_mk_fabric_ar.py --bs 1,32 | ALL PASS (bitwise identical chips, persistent counters, trace replays); 4.16 us (B=1), 24.7 us (B=32) |
| served caches built at the pin (tt/ensure_caches.py, the CI first-start path) | 229 s: PLE table 23 s, prefill v0 58 s, decode weight cache 148 s |
| tests/test_gen_gold.py --gold decode_P200_T8 (generator decode on the golden prefilled state, modes A-E) | every step KL / top-1 identical to the base run (t0 0.0335 2/2, t1 0.0097, t2 0.0000, t3 0.0022); prefill logits at 199 KL 0.2994, top-1 198 vs 271 (base 05 Dec: 0.3912, same top-1) |
| tests/test_generator_e2e.py (B=8; recapture, solo, batched, reuse, seeds) | ALL PASS; 10.4 ms/step at B=8 (base 05 Dec: 10.4); B=1 6.1 ms/step |
| tests/test_prefill_layer.py, all 40 layers, S=4096 golden inputs | every stage pcc bit-identical to the base build on this host; layers 17 and 22 stream_out 0.999896 / 0.999825 (bar 0.9999) fail on BOTH trees (pre-existing, not a pin effect) |
| tests/test_qsa_prefill.py --golden --padded --rand 200 | PASS on both trees (attention pcc 0.999888 pin, 0.999902 base) |
| tests/test_state_in_model.py (new) | ALL PASS: solo tokens == MambaSpec mode, batched == solo, slot remap 2 -> 5 |

A/B on this host (same model folder, caches and goldens; base cc489da40e5 built in `~/bringup-qwen4-ab-pins/tt-metal-base`):

| check | base | pin |
|---|---|---|
| test_gen_gold decode modes A-E (P200, P3000) | identical | identical |
| prefill last-token logits P200 @199 | KL 0.0224, top-1 271/271 | KL 0.2994, top-1 198 vs 271 |
| prefill last-token logits P3000 @2999 | KL 0.6411, top-1 = golden | KL 0.8128, top-1 = golden |
| chained P200 prefill, stream_in rel to fp32 (golden prefill_S4096 rows 0..127), layers 4 / 20 / 39 | 0.024 / 0.087 / 0.182 | 0.024 / 0.080 / 0.174 |
| final stream rows 0..199 rel to fp32 (row 199 alone) | 0.253 (0.135) | 0.223 (0.432) |

The single-position prefill KL difference is not a pin regression: the chained prefill stream drifts from fp32 by the
same amount on both trees (the pin is marginally closer), the two trees decorrelate from layer 4 on (first difference:
the layer 3 QSA output, attention pcc differs in the 5th digit), and row 199 happens to land worse on the pin. The
~0.2 rel stream error after 40 layers and the P3000 KL 0.64 are a property of the model folder's prefill at base too
(a lead/accuracy item, not a pin item). Ruled out on the way: the head's row gather (QWEN4_PF_SLICE=1), the LM head
read from the decode copy (QWEN4_PREFILL_DENSE_SKIP=mv_in,lm_head) - both unchanged at 0.2994.

## Port (patch series against the model folder)

1. `kernels/compat/pin_compute.hpp`: the VectorMode overloads for the pin, built from the pin's own LLK primitives
   (rows 0..15 column broadcast = the upper half of the pin's full-tile driver). Detects the pin by the absence of
   `api/compute/sfpu_row_sum.h`; on the newer tt-metal it adds nothing. Included by tt/mk/builder.py's generated TRISC
   sources and by the 6 compute sources that call the VectorMode forms.

2. `tt/generator.py`, `tt/generator_vllm.py`: state-in-model serving mode for the pinned plugin
   (`QWEN4_STATE_IN_MODEL`, auto = on when `vllm_tt_plugin.mamba_state` is missing): KV spec with the 10 attention
   layers only (named by attention ordinal, `num_kv_heads` = all heads: the pinned plugin divides by the mesh), the GDN
   state stays in the DeviceState slot rows, a continuing chunk resumes from its own slot (plugin patch
   `prefill-state-slot-continuation`, capability `preserve_prefill_state_slots`), the PLE carry is kept per slot
   between chunks, the slot-remap cycle temporary uses vLLM's null block with a fixed GDN -> QSA tensor map. Prefix
   caching is off in this mode (vLLM would need model-side state snapshots: `prefix_cache_recurrent_state_in_model`).
   No change in MambaSpec mode (the base path).

3. `tt/generator.py`: in state-in-model mode accept the pinned plugin's 40 uniform attention specs (its single-group
   path makes one spec per layer `get_num_layers_by_block_type(.., "attention")` counts; vLLM 0.32 counts all 40) and
   keep the QSA layers' entries.

4. `tt/generator_vllm.py`: capability `supports_prefill_sampling_mask` in state-in-model mode; the plugin's
   `prefill_sampling_mask` (False = intermediate chunk) replaces `mamba_state.intermediate_prefill_mask` (absent without
   MambaSpec). Without it every chunk counted as final, the PLE carry was dropped, and the next chunk failed
   ("start_pos 2048 in slot 0 with no earlier chunk"). Intermediate rows sample nothing on device.

The series: `git format-patch` of the pin tree's commits after "MF from qwen4-ab a41b5fc3f7d" (p05t02
`~/bringup-qwen4-ab-pins/tt-metal`), the same commits as this worktree's `pins:` commits. No tt-metal change is needed.

## Served at the pins (p05t02, vLLM 0.32.0, plugin f6fe76b + its 9 patches, tt-metal 37178622 + 18 patches)

`~/bringup-qwen4-ab-pins/serve_pins.sh` = `tools/serve_run.sh --profile qwen4` with SERVED_CHECK=1 and:
- `--block-size 1024` (BLOCK=1024): the attention block must equal the generator's VB. The pinned plugin sizes the
  KV pool by `cache_config.block_size` (with 32 it asked for 32x the pool: 24 GB DRAM OOM at DeviceState).
- `--no-enable-prefix-caching`, QWEN4_PREFIX_CACHING=0.
- `additional_config.tt.prefill_chunk_alignment=1024` (the pinned plugin has no
  `supports_prefill_resume_inside_kv_block`).
- `--max-num-seqs 8`, `--max-model-len 65536`.
- QWEN4_STATE_IN_MODEL auto: on, because the plugin has no `vllm_tt_plugin.mamba_state`.

Results:

| run | result |
|---|---|
| smoke4 (12:56Z, commit 256024d32bc) | healthy after 107 s; serve_probe 10/10 PASS (completion, greedy repeat, chat, streaming, 4 concurrent streams, long prompt twice equal, sampled + large seed); served_check ALL PASS: batched == solo, solo repeat, session reuse == cold (2584-token prompt, chunked: 5 intermediate chunks), seeded deterministic, seed changes output, unseeded vary; B=1 84 tok/s (TTFT 0.42 s), B=8 78 tok/s/user, 330 tok/s total |

Earlier failures, now fixed: 40 attention specs (port item 3), KV pool sized with block 32 (BLOCK=1024), and a
continuing chunk without its PLE carry (port item 4).

## For the CI agent

- tt-metal: none. 37178622 + the existing ci/patches builds and runs the model; the compat lives in the model folder.
- vllm-tt-plugin: none beyond patches.json. The model needs `preserve_prefill_state_slots` (patch
  prefill-state-slot-continuation) and `prefill_sampling_mask`, both in f6fe76b + patches.
- Server flags: `--block-size 1024 --no-enable-prefix-caching --max-num-seqs 8 --max-model-len 65536`,
  `additional_config {"tt": {"prefill_chunk_alignment": 1024, "trace_mode": "decode_only", "sample_on_device_mode":
  "all", "trace_region_size": 268435456, "fabric_config": "FABRIC_2D_TORUS_X", "worker_l1_size": 1326176,
  "l1_small_size": 24576}}`; the qwen4_vllm_shim installed (it now skips the MambaModelConfig registration).
- Packaging: the package imports the model from the tt-metal tree's models/autoports. A mergeable agentic-models
  package needs the code inside the package, with kernel paths and includes resolved. Not done here.
- Prefix caching at the pins needs model-side state snapshots (`prefix_cache_recurrent_state_in_model`): +6-10 h,
  not done. Without it, agentic multi-turn evals re-prefill every turn.

## Estimates and log

- 10:50Z start. 11:20Z: pin build done (35 min), gap measured: Python 0, kernels 1 API family (VectorMode), serving
  1 design gap (MambaSpec). Recommendation: port (no tt-metal patch needed so far; the model folder carries the
  compat); estimate for the rest: kernels + decode/prefill validation 1-2 h, serving at the pinned plugin 4-8 h
  (state-in-model adapter, done in code, untested), prefix caching at the pins (model-side snapshots) +6-10 h if
  needed for eval speed.
- 11:30Z: decode at the pin matches the base on the goldens; generator e2e ALL PASS.
- 12:00Z: state-in-model generator test ALL PASS. 12:10-12:45Z: base build on this host; A/B shows no pin regression
  in prefill (the single-position KL difference is per-row noise; see the A/B table).
- 12:59Z: served at the pins, probe + served_check ALL PASS.
- Hours: estimate 1-2 h (kernels + validation) + 4-8 h (serving). Actual: ~2.2 h in total from 10:50Z, including a
  35 min build at the pin and a ~30 min build at the base for the A/B. Prefix caching (+6-10 h) and packaging are not
  started.

## Rebase onto b6e2aeb663c and served speed at 1 user (13:20Z)

Rebase: the series after the compat commits, rebased onto qwen4-ab b6e2aeb663c. The one conflict was in
tt/generator_vllm.py, where `_bucket_extra_bytes` (buckets) and `_plugin_has_mamba_state` / `_STATE_IN_MODEL` were added
at the same place; both are kept. The buckets code keeps the GDN state in the shared DeviceState and spills the PLE
ring through the host. State-in-model adds only the host-side `ple_slot` (prefill chunk carry) and a spec filter, so
the two are independent. Checks:
- tests/serving (host only): 14 passed, with QWEN4_STATE_IN_MODEL auto and with 1.
- test_prefill_warm_cpu: PASS.
- test_state_in_model on p05t02 (pins, rebased folder): ALL PASS.
- Served with buckets (below): probe 10/10.

Served B=1 speed: 84 tok/s at the pins, the same as base on a `--max-num-seqs 8` server (step logs):

| server | served step, 1 active user | tok/s |
|---|---|---|
| base, max-num-seqs 8 (final_b8_172032) | 11.78 ms, B=8 trace | 84.8 |
| pins, max-num-seqs 8 (smoke4) | 11.97 ms, B=8 trace | 84.2 |
| base, max-num-seqs 1 (20261204T231113) | 6.55 ms, B=1 trace | 152 |
| pins, max-num-seqs 8 + QWEN4_DECODE_BUCKETS=1 (bk1) | B=1 stack after the down switch | 159 |

Model call (async submit) is 0.15 ms per step in every run, and async decode overlap is on. Block size 1024,
state-in-model and the plugin version are not the cause. The 153 tok/s figure came from a B=1 server. A B=8 server
replays the B=8 trace for one user (10.4 ms on the device + ~1.5 ms host gap).
Fix: QWEN4_DECODE_BUCKETS=1 (in the rebased series; the pinned plugin honours `tt_supported_decode_batch_sizes`). It
gives 159 tok/s at 1 user and 322 total at B=8. Open, a buckets item and not a pin item: served_check batched_equals_solo
and solo_repeat_equal FAIL with buckets on. The B=8 -> B=1 down switch (after QWEN4_BUCKET_HYST=32 steps) moves a solo
request to the B=1 stack, which is not bit-identical to B=8, and the switch step varies between runs. bk_t2 (buckets
test at base) also fails ("43 device buffers alive before trace replay").
