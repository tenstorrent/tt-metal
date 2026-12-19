# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Every switch of nemochonk_flash_422b_a24b_preview in one table. Environment variable = ``NEMOCHONK_FLASH_422B_A24B_PREVIEW_<NAME>``. Nothing else in tt/ or
bringup/hooks.py reads the environment (the framework's settings lint fails it).

Each precision switch (math fidelity, fp32 accumulation) also names its full-precision value in MAX_PRECISION:
component and swap tests run with it; the shipped defaults are judged end to end by the ladder. Weights and the KV
cache are bfloat8_b from the start (the prefill spec's dataformats), not switches lowered later.
"""

from ._settings_base import Setting, Settings  # noqa: F401  (Setting: the entries agents add to TABLE)

TABLE = {
    "NORM_FIDELITY": Setting(
        "HiFi4",
        ("HiFi4", "HiFi3", "HiFi2", "LoFi"),
        "ENGINEER rule 7: HiFi4 in the wide-residual read norms (tt/norm.py)",
    ),
    "NORM_FP32_ACC": Setting(True, (True, False), "ENGINEER rule 7: fp32 accumulation in the read norms' rms_norm"),
    "GDP_FIDELITY": Setting(
        "HiFi4",
        ("HiFi4", "HiFi3", "HiFi2", "LoFi"),
        "ENGINEER rule 7: the GDP attention's matmuls (projections, fold placement, U @ S_c, o-norm, wo; tt/gdp.py)",
    ),
    "GDP_FP32_ACC": Setting(True, (True, False), "ENGINEER rule 7: fp32 accumulation in the GDP attention's matmuls"),
    "GDP_WY_INVERSE": Setting(
        "AUTO",
        ("AUTO", "HORNER", "FORWARD_SUBSTITUTION"),
        "chunk_gated_delta_rule's WY inverse (AUTO: the SFPU forward substitution on Blackhole at chunk 32)",
    ),
    "GDP_SCAN": Setting(
        "exact",
        ("exact", "chunk", "row"),
        "exact: every 32-step chunk's transform composed from fp32 matmuls (bf16 hi + lo operands, no op) + the exact "
        "matmul scan (S.linear_moe.03: the op's TF32 prep left the layer-4 attention at rel 0.0285, over the swap "
        "cap 0.02); chunk: per-chunk chunk_gated_delta_rule + the same scan (the op's own chunk-to-chunk carry "
        "shrinks a non-decaying state ~2^-11 per chunk); row: one op call per SP row (faster, loses that state)",
    ),
    "MLP_FIDELITY": Setting(
        "HiFi4",
        ("HiFi4", "HiFi3", "HiFi2", "LoFi"),
        "ENGINEER rule 7: the dense clamped-ReLU^2 MLP's matmuls (tt/mlp.py)",
    ),
    "MLP_FP32_ACC": Setting(True, (True, False), "ENGINEER rule 7: fp32 accumulation in the dense MLP's matmuls"),
    "INDEXER_FIDELITY": Setting(
        "HiFi4",
        ("HiFi4", "HiFi3", "HiFi2", "LoFi"),
        "ENGINEER rule 7: the DSA indexer's projections, norms and per-head score matmuls (tt/indexer.py)",
    ),
    "INDEXER_FP32_ACC": Setting(
        True, (True, False), "ENGINEER rule 7: fp32 accumulation in the DSA indexer (scores summed over heads in fp32)"
    ),
    "INDEXER_WEIGHT_DTYPE": Setting(
        "bfloat16",
        ("bfloat16", "bfloat8_b"),
        "C.dsa_moe.indexer 2026-12-18: the indexer's wq_b / wk / weights_proj (13 MB per DSA layer in bf16). Top-2048 "
        "selection is precision-bound: with bfp8 weights the layer-0-input probe's worst row overlap is 0.913 on device "
        "(CPU model 0.921, limit 0.925); bf16 weights 0.958 in the CPU model",
    ),
    "DSA_FIDELITY": Setting(
        "HiFi4",
        ("HiFi4", "HiFi3", "HiFi2", "LoFi"),
        "ENGINEER rule 7: the DSA sparse MQA's projections, q k^T, softmax and p v (tt/dsa_attention.py)",
    ),
    "DSA_FP32_ACC": Setting(
        True, (True, False), "ENGINEER rule 7: fp32 accumulation in the DSA sparse MQA (scores and softmax in fp32)"
    ),
    "DSA_ROW_BLOCK": Setting(
        32,
        (32, 160),
        "query rows per gather + attention block in the DSA sparse MQA (32: [32 x 2048, 512] bf16 gathered K / V, "
        "64 MB per block; 160: one block per chip)",
    ),
    "ROUTER_FIDELITY": Setting(
        "HiFi4",
        ("HiFi4", "HiFi3", "HiFi2", "LoFi"),
        "ENGINEER rule 7: the MoE router's gate matmul and weight row sum (tt/router.py)",
    ),
    "ROUTER_FP32_ACC": Setting(True, (True, False), "ENGINEER rule 7: fp32 accumulation in the router's logits"),
    "ROUTER_WEIGHT_DTYPE": Setting(
        "bfloat16",
        ("bfloat16", "bfloat8_b"),
        "C.dsa_moe.router 2026-12-18: the router gate [512, 5632] (5.8 MB per MoE layer in bf16). Top-10 selection is "
        "precision-bound: a bfp8 gate gives mean selection overlap 0.9949 on the layer-3 golden in the CPU model "
        "(fp32 gate 0.9992, gate 0.995)",
    ),
    "LATENT_FIDELITY": Setting(
        "HiFi4",
        ("HiFi4", "HiFi3", "HiFi2", "LoFi"),
        "ENGINEER rule 7: the latent MoE projections' matmuls (tt/latent.py)",
    ),
    "LATENT_FP32_ACC": Setting(True, (True, False), "ENGINEER rule 7: fp32 accumulation in the latent projections"),
    "LATENT_WEIGHT_DTYPE": Setting(
        "bfloat8_b",
        ("bfloat8_b", "bfloat16"),
        "C.dsa_moe.latent_down 2026-12-18: the latent down_proj [1536, 5632] (9 MB per MoE layer in bfp8, 17 MB in "
        "bf16). bfp8 gives rel 0.0052 vs the fp32 step on the layer-3 golden (worst column 0.024); bf16 is the "
        "precision the component gate models for an op step",
    ),
    "EXPERTS_FIDELITY": Setting(
        "HiFi4",
        ("HiFi4", "HiFi3", "HiFi2", "LoFi"),
        "ENGINEER rule 7: the routed experts' w1 / w2 matmuls (tt/experts.py)",
    ),
    "EXPERTS_FP32_ACC": Setting(True, (True, False), "ENGINEER rule 7: fp32 accumulation in the routed experts"),
    "EXPERTS_MAX_TOKENS": Setting(
        0,
        None,
        "rows each local expert's extract / FFN runs over (a multiple of 32); 0: the worst case SP x the SP row's "
        "tokens (5120 at chunk 5120), never drops a token. Smaller is faster and drops an expert's rows past it",
    ),
    "KV_EXTENT": Setting(
        1048576,
        None,
        "K.1 2026-12-19, the kv_extent answer (decode's P/D table, agentic-models #514): the max_sequence_length of the "
        "served table's K / V / index configs (the KV Manager migrates only between equal extents); the prefill "
        "adapter's cache holds KV_EXTENT / SP rows per chip per slot and DSA layer, of which max_seq / SP are written",
    ),
}

MAX_PRECISION = {
    "NORM_FIDELITY": "HiFi4",
    "NORM_FP32_ACC": True,
    "GDP_FIDELITY": "HiFi4",
    "GDP_FP32_ACC": True,
    "MLP_FIDELITY": "HiFi4",
    "MLP_FP32_ACC": True,
    "INDEXER_FIDELITY": "HiFi4",
    "INDEXER_FP32_ACC": True,
    "INDEXER_WEIGHT_DTYPE": "bfloat16",
    "DSA_FIDELITY": "HiFi4",
    "DSA_FP32_ACC": True,
    "ROUTER_FIDELITY": "HiFi4",
    "ROUTER_FP32_ACC": True,
    "ROUTER_WEIGHT_DTYPE": "bfloat16",
    "LATENT_FIDELITY": "HiFi4",
    "LATENT_FP32_ACC": True,
    "LATENT_WEIGHT_DTYPE": "bfloat16",
    "EXPERTS_FIDELITY": "HiFi4",
    "EXPERTS_FP32_ACC": True,
}

settings = Settings("NEMOCHONK_FLASH_422B_A24B_PREVIEW_", TABLE, max_precision=MAX_PRECISION)
