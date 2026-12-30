# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the GLM-5.4 tier-1 test weights (tests/glm54_weights.py) and the synthetic damp gates.

``test_released_gates_match_glm54_trace`` reads the GLM-5.4 golden trace and the released gates on Weka (read only). It
skips where they are absent off CI (a skip is not evidence for it) and fails where they are absent in CI, so its leg
cannot pass green without running it.
"""

import math
import os
from pathlib import Path

import pytest
import torch

from models.demos.deepseek_v3_d_p.reference.glm_5_4 import damp_gate_reference, glm54_stack_reference
from models.demos.deepseek_v3_d_p.reference.glm_5_4.synthetic_gates import (
    GATE_BETA_CENTER,
    GATE_LOGIT_STD,
    GLM54_SYNTHETIC_SEED,
    synthetic_gate_weights,
)
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config, glm_5_4_hf_config
from models.demos.deepseek_v3_d_p.tests.glm54_weights import (
    GLM54ReducedConfig,
    glm54_reduced_config,
    glm54_tier1_weights,
)
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter
from models.demos.deepseek_v3_d_p.utils.test_utils import read_sharded_rows

HIDDEN = GLM54Config.EMB_SIZE
RELEASED_BETA_MAX_ABS_ERR = 0.01  # as test_glm54_damp_gate
RELEASED_GATE_OUTPUT_MAX_ROW_ERR = 0.02
ON_CI = os.environ.get("CI") == "true" or "TT_GH_CI_INFRA" in os.environ


# --- synthetic gates ------------------------------------------------------------------------------------------


def test_gate_weights_shape_dtype_and_seed(expect_error):
    g1 = synthetic_gate_weights(HIDDEN, 1, seed=3)
    assert {k: (tuple(v.shape), v.dtype) for k, v in g1.items()} == {
        "norm_weight": ((HIDDEN,), torch.bfloat16),
        "proj_weight": ((1, HIDDEN), torch.bfloat16),
        "proj_bias": ((1,), torch.bfloat16),
    }
    again = synthetic_gate_weights(HIDDEN, 1, seed=3)
    assert all(torch.equal(g1[k], again[k]) for k in g1)
    other_seed = synthetic_gate_weights(HIDDEN, 1, seed=4)
    assert not torch.equal(g1["proj_weight"], other_seed["proj_weight"])
    pass2 = synthetic_gate_weights(HIDDEN, 2, seed=3)
    assert not torch.equal(g1["proj_weight"], pass2["proj_weight"])  # A1b: own weights per pass
    with expect_error(ValueError, "loop pass must be one of"):
        synthetic_gate_weights(HIDDEN, 3, seed=3)


def test_gate_bias_is_the_logit_of_the_centre():
    # logit(0.2) = ln(1/4) = -1.3863, logit(0.9) = ln(9) = 2.1972; bf16 keeps 8 significant bits.
    b1 = synthetic_gate_weights(HIDDEN, 1, seed=0)["proj_bias"].float()
    b2 = synthetic_gate_weights(HIDDEN, 2, seed=0)["proj_bias"].float()
    assert abs(float(b1) - (-1.3863)) < 0.01 and abs(float(b2) - 2.1972) < 0.01
    assert GATE_BETA_CENTER == {1: 0.2, 2: 0.9}


def test_gate_spread_on_independent_unit_rms_inputs():
    """Inputs with no shared direction: the logit is N(bias, GATE_LOGIT_STD^2) per token, so the median beta is
    the centre and +-2 sigma of pass 1 spans about 0.11..0.33."""
    x = torch.randn(4096, HIDDEN, generator=torch.Generator().manual_seed(9))
    for k, center in GATE_BETA_CENTER.items():
        g = synthetic_gate_weights(HIDDEN, k, seed=GLM54_SYNTHETIC_SEED)
        _, beta = damp_gate_reference(x, x, eps=1e-5, **g)
        logit = torch.logit(beta.double()).flatten()
        assert abs(float(logit.std()) - GATE_LOGIT_STD) < 0.03
        assert abs(float(beta.median()) - center) < 0.02
    lo, hi = 1 / (1 + math.exp(1.3863 + 2 * GATE_LOGIT_STD)), 1 / (1 + math.exp(1.3863 - 2 * GATE_LOGIT_STD))
    assert 0.11 < lo < 0.12 and 0.32 < hi < 0.34  # 0.112, 0.330


# --- released gates -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gate, pass_input, pass_output, gate_output",
    # The trace numbers its streams by position in the execution order: loop pass 1 ends at 53, pass 2 at 81.
    [
        (1, "decoder_output_layer_25", "decoder_output_layer_53", "decoder_input_layer_54"),
        (2, "decoder_input_layer_54", "decoder_output_layer_81", "decoder_input_layer_82"),
    ],
    ids=["gate1", "gate2"],
)
def test_released_gates_match_glm54_trace(gate, pass_input, pass_output, gate_output):
    """The released damp gates on GLM-5.4's own activations reproduce vLLM's beta and gate output, on the first and
    the last 2048 rows of the 56320-token golden prompt."""
    adapter = GLM54Adapter()
    trace = Path(adapter.test_prefill_trace_default or "")
    present = adapter.test_prefill_trace_default and trace.is_dir() and Path(adapter.hf_model_path).is_dir()
    if not present and not ON_CI:
        pytest.skip("GLM-5.4 golden trace or checkpoint absent")
    assert present, f"GLM-5.4 golden trace {trace} or checkpoint absent: in CI this test must run, not skip"

    def rows(group, key):
        return torch.cat([read_sharded_rows(trace / group / key, key, s, s + 2048) for s in (0, 56320 - 2048)])

    config = adapter.load_hf_config()
    weights = adapter.loop_gate_weights(config)[gate - 1]
    x, h, want = (rows("decoder_io", key) for key in (pass_input, pass_output, gate_output))
    want_beta = rows("loop", f"loop_gate_beta_pass_{gate}").reshape(-1, 1)
    out, beta = damp_gate_reference(x, h, eps=config.loop_gate_eps, **weights)
    beta_err = float((beta - want_beta).abs().max())
    row_err = (out - want).norm(dim=-1) / want.norm(dim=-1)
    print(
        f"gate {gate}: beta {float(want_beta.min()):.3f}..{float(want_beta.max()):.3f}, max |beta error| "
        f"{beta_err:.2e}, gate output row error median {float(row_err.median()):.2e} max {float(row_err.max()):.2e}"
    )
    assert beta_err <= RELEASED_BETA_MAX_ABS_ERR
    assert float(row_err.max()) <= RELEASED_GATE_OUTPUT_MAX_ROW_ERR


# --- tier 1 ---------------------------------------------------------------------------------------------------


def test_reduced_config_roles():
    c = glm54_reduced_config(1024)
    assert (c.num_hidden_layers, c.first_k_dense_replace, c.loop_first_layer, c.loop_last_layer) == (4, 1, 1, 2)
    assert c.indexer_types == ["full", "full", "shared", "full"]
    assert c.loop_count == 2 and c.loop_window_size == 128 and c.hidden_size == HIDDEN
    assert GLM54ReducedConfig.indexer_types() == c.indexer_types
    # Everything except the layer count and roles is GLM-5.4's own (production widths for the device).
    full = vars(glm_5_4_hf_config(1024))
    roles = {"num_hidden_layers", "first_k_dense_replace", "indexer_types", "loop_first_layer", "loop_last_layer"}
    assert {k: v for k, v in vars(c).items() if k not in roles} == {k: v for k, v in full.items() if k not in roles}


def test_tier1_weights_run_the_reference_stack():
    """Tier 1 loads into the GLM-5.4 reference stack (2 chunks, window 128 crossing the chunk boundary) in the
    TtPrefillTransformer state-dict form, deterministically, and the gates damp as configured."""
    seq, chunk = 256, 128
    c = glm54_reduced_config(seq)
    w = glm54_tier1_weights(c)
    layers = w.state_dict["layers"]
    assert set(w.state_dict) == {"embed_weight", "layers"} and len(layers) == 4
    assert "ffn_weights" in layers[0] and all("routed_expert_weights" in layers[i] for i in (1, 2, 3))
    assert len(layers[1]["routed_expert_weights"]) == GLM54Config.NUM_ROUTED_EXPERTS
    assert not any(k.startswith("indexer.") for k in layers[2]["mla_weights"])  # shared layer owns no indexer
    assert any(k.startswith("indexer.") for k in layers[1]["mla_weights"])
    assert not torch.equal(layers[1]["gate_weights"]["weight"], layers[2]["gate_weights"]["weight"])
    assert w.provenance["seed"] == GLM54_SYNTHETIC_SEED and w.provenance["gates"]["gate_seeds"] == [100002, 100003]

    # Input: rows of the synthetic embedding, as a device run feeds the stack.
    tokens = torch.randint(0, c.vocab_size, (seq,), generator=torch.Generator().manual_seed(5))
    x = w.state_dict["embed_weight"][tokens].unsqueeze(0)
    r1 = glm54_stack_reference(c, list(layers), w.gates, x, chunk_size=chunk)
    r2 = glm54_stack_reference(c, list(layers), w.gates, x, chunk_size=chunk)
    assert torch.equal(r1.output, r2.output)
    assert r1.output.shape == (1, seq, HIDDEN) and torch.isfinite(r1.output).all()
    cp = r1.checkpoints
    assert cp["L1.pass2.kvpe"].shape == (seq, c.kv_lora_rank + c.qk_rope_head_dim)
    for k, center in GATE_BETA_CENTER.items():
        beta = cp[f"gate{k}.beta"]
        print(f"tier 1 gate {k}: beta min/median/max {beta.min():.3f}/{beta.median():.3f}/{beta.max():.3f}")
        assert abs(float(beta.median()) - center) < 0.15 and float(beta.std()) > 0.005
    # The gate moves x by beta toward the pass output: neither input nor output is passed through unchanged.
    assert not torch.equal(cp["gate1.out"], cp["pass1.out"]) and not torch.equal(cp["gate1.out"], cp["pass1.in"])
