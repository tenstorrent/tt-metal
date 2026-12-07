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
| tests/test_generator_e2e.py (B=8; recapture, solo, batched, reuse, seeds) | ALL PASS; 10.4 ms/step at B=8 (base 05 Dec: 10.4). Solo greedy tokens after the prompt differ from the 05 Dec base run (older code): A/B against a base build on this host pending |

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

## Estimates and log

- 10:50Z start. 11:20Z: pin build done (35 min), gap measured: Python 0, kernels 1 API family (VectorMode), serving
  1 design gap (MambaSpec). Recommendation: port (no tt-metal patch needed so far; the model folder carries the
  compat); estimate for the rest: kernels + decode/prefill validation 1-2 h, serving at the pinned plugin 4-8 h
  (state-in-model adapter, done in code, untested), prefix caching at the pins (model-side snapshots) +6-10 h if
  needed for eval speed.
- 11:30Z: decode at the pin matches the base on the goldens; generator e2e ALL PASS.
