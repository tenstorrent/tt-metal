# Serving stack as installed (python_env of this checkout)

Recorded 2026-12-18 by the serving setup (UTC 02:26-03:2x). Host: QB2, 4x Blackhole (2x p300c), firmware bundle 19.15.0.0 on all four chips.

| component | version / commit |
|---|---|
| tt-metal (this checkout) | branch `bringup`, HEAD at record time `fa09898e91` (base `46e245aa095` tag `bringup-base`) |
| vllm-tt-plugin | `/home/ttuser/bringup-nemochonk-claude/vllm-tt-plugin` @ `67e1fac9e105` ("stack base", on f6fe76b6), installed editable (`vllm-tt-plugin 0.1.0`) |
| vLLM | 0.32.0 (sdist built `VLLM_TARGET_DEVICE=empty --no-deps`, dist `0.32.0+empty`, server banner fingerprint `vllm-0.32.0-bde4b762`) |
| torch / torchvision | 2.11.0+cpu / 0.26.0+cpu (unchanged by the install) |
| ttnn | the in-tree build (unchanged; verified by pip-freeze diff: no ttnn/torch/numpy change) |
| mistral_common | 1.13.1 (pulled in by vLLM's `mistral_common[image]>=1.11.6`) -- see "mistral_common defect" |
| transformers / tokenizers | 5.16.1 / 0.23.3 (the install script moved them from 5.12.1 / 0.22.2; `docs/vllm-overrides.txt` pins the range `>=5.16.1,<5.17.0` on purpose) |
| huggingface-hub | 1.33.0 (was 1.16.1; vllm common.txt) |
| numba / opencv-python-headless | 0.61.2 / 4.11.0.86 (script pins; were 0.68.1 / 4.8.1.78) |
| llguidance / xgrammar | 1.7.6 / 0.2.8 |
| tt-transformers | 2.0.0.dev0 @ c95935d8 (`uv pip install --no-deps -r models/demos/k2_horizon_7b_qb2/requirements.txt`; used by the stand-in's LM head/sampler) |
| tt-inference-server (API tests) | `560d03fc50f80b6ddbe7870872edc37c89c18bbf`, cloned at `/home/ttuser/bringup-nemochonk-claude/ext2/tt-inference-server`, venv `ext2/apitest-venv` |
| Claude Code | 2.1.352 |

Install: `source docs/install-vllm-tt.sh` from the plugin checkout inside `python_env` (it must be sourced). The pip-freeze diff
before/after is: vllm, vllm-tt-plugin, mistral-common added; transformers, tokenizers, huggingface-hub, numba, opencv-python-headless
changed as listed; vLLM's other pure-python dependencies added; torch, ttnn, numpy unchanged.

## mistral_common defect (open, shared environment left unchanged)
vLLM 0.32.0 `vllm/parser/mistral.py:475` calls `GrammarFactory.get_lark_from_jinja(...)` without `force_tool_names`, which
mistral_common 1.13.x made a required argument. With 1.13.1 installed, EVERY chat request on the v15 tekken tokenizer fails with
HTTP 400 `get_lark_from_jinja() missing 1 required positional argument: 'force_tool_names'`. mistral_common 1.12.0 (inside vLLM's
declared range) has no such argument and supports `reasoning_effort` and tekken v15. Installing 1.12.0 into the shared
`python_env` was attempted and DENIED by the session's auto-mode classifier, so it was not done and not worked around by other means
on the shared environment. Instead `serving/compat/sitecustomize.py` (on PYTHONPATH from serve.sh, active with
`SERVING_COMPAT_MISTRAL=1`) defaults `force_tool_names=False` in-process; it is a no-op once a compatible mistral_common is installed.
Decision for the owner of the environment: `uv pip install --no-deps mistral_common==1.12.0` (then drop the shim) or keep the shim.

## Stand-in
Llama-3.1-8B-Instruct (ungated mirror `NousResearch/Meta-Llama-3.1-8B-Instruct`, snapshot `d10aef79...`) with the in-tree TP4 adapter
`models/demos/llama31_8b_qb2` (`LLAMA_MODEL_PATH`). IFM/K2-Horizon-7B was tried first and fails at startup: its adapter patches
SDPA kernel source that does not match this tt-metal base (`RuntimeError: SDPA source changed: expected 1 occurrences, found 0`).
