# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Router-bias routing control for GLM-5.3 and Kimi K3.1: the routing math, the expert -> chip map and the seeded
weights, CPU torch only (no ttnn).

Every piece copied from the repo cites its origin/main file:line (main at 82007d7cce7). `crosscheck_*` import the
repo's own code (with a stub ttnn where a module imports it only at module level) and compare.

Selection modes (how the top-k picks are made from the scores):
  ref    - the torch references: fp32 logits, sigmoid, + bias (fp32), [grouped mask], torch.topk.
           models/demos/deepseek_v3/reference/modeling_deepseek.py:451-491 (MoEGate.forward, GLM-5.3's reference
           gate, reference/glm_5_3/moe.py:39-69) and reference/kimi_k3/modeling_kimi_moe.py:191-254 (KimiMoEGate).
  device - the MoE block head (GLM-5.3's and K3.1's production MoE): fp32 sigmoid + fp32 bias in DEST, then the top-K
           on keys = the biased fp32 score with its low id bits replaced by the block-order expert id
           (ttnn/.../moe_block/moe_head/device/kernels/compute/router_compute.cpp:248-292, router_topk_key :68-84;
           id mask router_common.hpp:99-101: 0xFF for E <= 256, 0x1FF <= 512, else 0x3FF). No grouped top-k exists in
           the block (RouterSpec, common/moe_block_config.hpp:44-51, has no group fields).
  bf16   - a bf16 path (the older TtMoEGatePrefill keeps the bias in bf16; load_gate_weights_from_hf downcasts it,
           tt/moe/init_helpers.py:1235-1239): scores and bias rounded to bf16, added in bf16, torch.topk.
Weights (all modes): the UNBIASED fp32 scores of the picks, / their sum, * routed_scaling_factor
(modeling_deepseek.py:481-489; modeling_kimi_moe.py:245-252; router_compute.cpp:250-252 "the score is kept ... the
joint rows read the picks' weights exactly").
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

# ----------------------------------------------------------------------------------------------------------------------
# Model router facts
# ----------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RouterModel:
    name: str
    layer: int  # 0-based model layer
    hidden: int
    experts: int
    top_k: int
    n_group: int
    topk_group: int
    route_scale: float
    score_func: str
    source: str


GLM53_L6 = RouterModel(
    name="glm_5_3",
    layer=6,
    hidden=6144,  # reference/glm_5_3_config.py:23 EMB_SIZE
    experts=256,  # :53 NUM_ROUTED_EXPERTS
    top_k=8,  # :54 NUM_EXPERTS_PER_TOKEN
    n_group=1,  # :61 NUM_EXPERT_GROUPS
    topk_group=1,  # :62 NUM_LIMITED_GROUPS
    route_scale=2.5,  # :102 ROUTE_SCALE
    score_func="sigmoid",  # reference/glm_5_3/moe.py:44 scoring_func="sigmoid", topk_method="noaux_tc"
    source="reference/glm_5_3_config.py:23,53-54,61-62,102; reference/glm_5_3/moe.py:39-69",
)


def _k31(layer: int) -> RouterModel:
    return RouterModel(
        name="kimi_k3_1",
        layer=layer,
        hidden=7168,  # reference/kimi_k3_config.py:42 EMB_SIZE (K3.1 inherits: kimi_k3_1_config.py:16)
        experts=896,  # :65 NUM_ROUTED_EXPERTS
        top_k=16,  # :66 NUM_EXPERTS_PER_TOKEN
        n_group=1,  # :68 NUM_EXPERT_GROUPS (config.json num_expert_group 1)
        topk_group=1,  # :69 NUM_LIMITED_GROUPS (config.json topk_group 1)
        route_scale=1.0,  # :70 ROUTE_SCALE
        score_func="sigmoid",  # :230 moe_router_activation_func / config.json
        source="reference/kimi_k3_config.py:42,65-70,229-238; reference/kimi_k3/modeling_kimi_moe.py:191-254",
    )


K31_L1 = _k31(1)  # KDA + MoE (layer 0 is dense: first_k_dense_replace = 1, kimi_k3_config.py:101)
K31_L3 = _k31(3)  # DSA (MLA) + MoE: FULL_ATTN_LAYERS_1BASED[0] = 4 -> 0-based 3 (kimi_k3_config.py:125)

MODELS = {"glm53_l6": GLM53_L6, "k31_l1": K31_L1, "k31_l3": K31_L3}


# ----------------------------------------------------------------------------------------------------------------------
# Seeded weights, exactly as the repo draws them
# ----------------------------------------------------------------------------------------------------------------------


def create_gate_weights(num_routed_experts, emb_dim, dtype=torch.bfloat16, seed=None):
    """Copy of tt/moe/init_helpers.py:1178-1207 (create_gate_weights). init_helpers imports ttnn at module level
    (:21); crosscheck_init_helpers() compares this copy to the real function under a stub ttnn."""
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    weight = torch.randn(num_routed_experts, emb_dim, dtype=dtype, generator=gen)
    scale = 1.0 / (emb_dim**0.5)
    weight = weight * scale
    return {
        "weight": weight,
        "e_score_correction_bias": torch.randn(num_routed_experts, dtype=dtype, generator=gen) * 0.01,
    }


def glm_shared_expert_gate(hidden, n_routed, layer_idx, seed=42):
    """Copy of tests/glm_synthetic_weights.py:84-92 (the gate glm_random_layer_state_dict draws for a layer whose
    experts are shared, base = seed + 10 * layer_idx, :68; seed 42 default of glm_random_transformer_state_dict :97).
    The unshared path (:35-50) draws the same distribution after 257 experts from one generator (~10 G randoms)."""
    base = seed + 10 * layer_idx
    g = torch.Generator().manual_seed(base + 3)
    return {
        "weight": (torch.randn(n_routed, hidden, generator=g) * hidden**-0.5).to(torch.bfloat16),
        "e_score_correction_bias": (torch.randn(n_routed, generator=g) * 0.01).to(torch.float32),
    }


def repo_gate_weights(model: RouterModel, seed_index: int = 0) -> tuple[dict, str]:
    """The repo's synthetic router for this model/layer (seed_index 0), or the same generator at another seed."""
    if model.name == "glm_5_3":
        if seed_index == 0:
            return glm_shared_expert_gate(model.hidden, model.experts, model.layer), (
                "tests/glm_synthetic_weights.py:84-92 seed 42+10*6+3=105"
            )
        s = 9012 + seed_index  # tests/moe_block/block_cases.py:158 create_gate_weights(E, H, seed=9012) family
        return create_gate_weights(model.experts, model.hidden, seed=s), f"init_helpers.create_gate_weights seed={s}"
    s = 6078 + model.layer + 1000 * seed_index  # tests/kimi_k3/synthetic.py:138 seed=6078 + layer_idx
    return create_gate_weights(model.experts, model.hidden, seed=s), f"init_helpers.create_gate_weights seed={s}"


def hidden_states(kind: str, tokens: int, hidden: int, seed: int) -> torch.Tensor:
    """Router input (the ffn_norm output), bf16 [tokens, hidden].
    normal:  standard normal.
    rmsnorm: a residual with uneven channel scales (lognormal, sigma 0.5) and 8 massive outlier channels (x20),
             RMSNorm'd (eps 1e-5, the models' RMS_NORM_EPS) and scaled by a norm weight drawn like
             tests/glm_synthetic_weights.py:22-23 (randn * 0.1 + 1)."""
    g = torch.Generator().manual_seed(seed)
    if kind == "normal":
        return torch.randn(tokens, hidden, generator=g).to(torch.bfloat16)
    assert kind == "rmsnorm", kind
    scale = torch.exp(0.5 * torch.randn(hidden, generator=g))
    outliers = torch.randperm(hidden, generator=g)[:8]
    scale[outliers] *= 20.0
    raw = torch.randn(tokens, hidden, generator=g) * scale
    norm_w = torch.randn(hidden, generator=g) * 0.1 + 1.0
    y = raw * torch.rsqrt(raw.pow(2).mean(-1, keepdim=True) + 1e-5) * norm_w
    return y.to(torch.bfloat16)


# ----------------------------------------------------------------------------------------------------------------------
# Expert -> chip map
# ----------------------------------------------------------------------------------------------------------------------


def get_global_expert_idx(
    group, chip, local_expert, experts_per_chip, dispatch_group_size, num_dispatch_groups, is_col_major=True
):
    """Copy of tt/moe/init_helpers.py:283-312 (ExpertMapping.get_global_expert_idx)."""
    if is_col_major:
        device_idx = group * dispatch_group_size + chip
    else:
        device_idx = chip * num_dispatch_groups + group
    return device_idx * experts_per_chip + local_expert


def create_global_expert_idx_table(experts_per_chip, dispatch_group_size, num_dispatch_groups, is_col_major=True):
    """Copy of tt/moe/init_helpers.py:478-517; table[group, chip, le] -> checkpoint expert id."""
    t = torch.zeros((num_dispatch_groups, dispatch_group_size, experts_per_chip), dtype=torch.int32)
    for g in range(num_dispatch_groups):
        for c in range(dispatch_group_size):
            for le in range(experts_per_chip):
                t[g, c, le] = get_global_expert_idx(
                    g, c, le, experts_per_chip, dispatch_group_size, num_dispatch_groups, is_col_major
                )
    return t


def block_order_perm(mesh_shape, epc, sp_axis=0):
    """Copy of tt/moe_block/moe_block_ffn.py:140-163 (_gtab + block_order_perm): perm[b] = the checkpoint expert the MoE
    block holds as its expert b = n * epc + le, n the block's chip. sp_tp (moe_block.py) = (shape[sp], shape[1-sp])."""
    R, C = mesh_shape
    gtab = create_global_expert_idx_table(epc, mesh_shape[sp_axis], mesh_shape[1 - sp_axis])
    SP, TP = mesh_shape[sp_axis], mesh_shape[1 - sp_axis]
    perm = []
    for n in range(SP * TP):
        sr, tc = divmod(n, TP)
        mr, mc = (sr, tc) if sp_axis == 0 else (tc, sr)
        group, chip = (mc, mr) if sp_axis == 0 else (mr, mc)
        perm.extend(int(gtab[group, chip, le]) for le in range(epc))
    return torch.tensor(perm, dtype=torch.long)


@dataclass
class Placement:
    """Where each checkpoint expert lives on a stage mesh (SP on axis 0, runner_utils.py:149-152 SP_AXIS = 0).
    chip ids are row-major mesh indices d = row * C + col (= the MoE block's chip n for sp_axis 0)."""

    mesh: tuple
    chunk: int
    # "tray" (measured, the default): a UBB tray is a 4-row x 2-column block of the mesh; 8x4 has 4 of them,
    # u = (row // 4) + 2 * (col // 2), and a 4x4 tray half has 2, u = col // 2. See README.md, UBB map.
    # "col" (old assumption): one mesh column. "rowpair" (old assumption): mesh rows 2u, 2u+1.
    ubb_layout: str

    def __post_init__(self):
        R, C = self.mesh
        self.chips = R * C
        self.perm = None

    def bind(self, experts: int):
        R, C = self.mesh
        self.epc = experts // self.chips
        assert self.epc * self.chips == experts
        self.perm = block_order_perm(self.mesh, self.epc, 0)  # block expert b -> checkpoint expert
        self.block_id = torch.empty_like(self.perm)
        self.block_id[self.perm] = torch.arange(experts)  # checkpoint expert -> block expert id
        self.chip_of = self.block_id // self.epc  # checkpoint expert -> row-major chip id
        # cross-check against the TtMoe placement: expert e on device_idx = e // epc (col-major: group*R + chip)
        dev = torch.arange(experts) // self.epc
        row, col = dev % R, dev // R
        assert torch.equal(self.chip_of, row * C + col)
        if self.ubb_layout == "tray":
            assert R % 4 == 0 and C % 2 == 0, self.mesh
            d = torch.arange(self.chips)
            self.ubb_of_chip = (d // C) // 4 + (R // 4) * ((d % C) // 2)
        elif self.ubb_layout == "col":
            self.ubb_of_chip = torch.arange(self.chips) % C  # mesh column
        elif self.ubb_layout == "rowpair":
            self.ubb_of_chip = (torch.arange(self.chips) // C) // 2
        else:
            raise ValueError(self.ubb_layout)
        self.ubb_of = self.ubb_of_chip[self.chip_of]
        self.ubbs = int(self.ubb_of_chip.max()) + 1
        return self

    def chip_experts(self, d):
        return torch.nonzero(self.chip_of == d).flatten()

    def ubb_experts(self, u):
        return torch.nonzero(self.ubb_of == u).flatten()

    @property
    def capacity(self):
        return max(self.chunk, 256)  # moe_block_ffn.py:282 max_tokens_per_expert=max(chunk, 256)


# ----------------------------------------------------------------------------------------------------------------------
# Routing
# ----------------------------------------------------------------------------------------------------------------------


def scores_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """sigmoid(x W^T) in fp32 (modeling_deepseek.py:455-457; modeling_kimi_moe.py:195-201)."""
    return torch.nn.functional.linear(x.float(), weight.float()).sigmoid()


def _grouped_mask(biased, n_group, topk_group):
    """modeling_deepseek.py:464-479 / modeling_kimi_moe.py:213-238 (a no-op at n_group = 1)."""
    if n_group <= 1 or n_group <= topk_group:
        return biased
    T, E = biased.shape
    gs = biased.view(T, n_group, -1).topk(2, dim=-1)[0].sum(-1)
    gi = gs.topk(topk_group, dim=-1)[1]
    gm = torch.zeros_like(gs).scatter_(1, gi, 1)
    sm = gm.unsqueeze(-1).expand(T, n_group, E // n_group).reshape(T, -1)
    return biased.masked_fill(~sm.bool(), float("-inf"))


def id_mask_of(experts: int) -> int:
    """router_common.hpp:99-101 id_bits_mask_of(candidate_tiles), candidate_tiles = ceil(E / 32)."""
    n = math.ceil(experts / 32) * 32
    return 0xFF if n <= 256 else 0x1FF if n <= 512 else 0x3FF


def select(
    scores: torch.Tensor,
    bias: torch.Tensor,
    k: int,
    mode: str,
    *,
    n_group=1,
    topk_group=1,
    block_id: torch.Tensor | None = None,
) -> torch.Tensor:
    """top-k expert ids [T, k] (checkpoint ids) from fp32 scores [T, E] and a bias [E]."""
    if mode == "ref":
        biased = scores + bias.float().unsqueeze(0)
        return torch.topk(_grouped_mask(biased, n_group, topk_group), k, dim=-1, sorted=True)[1]
    if mode == "bf16":
        biased = scores.to(torch.bfloat16) + bias.to(torch.bfloat16).unsqueeze(0)  # bf16 add
        return torch.topk(_grouped_mask(biased.float(), n_group, topk_group), k, dim=-1, sorted=True)[1]
    if mode == "device":
        assert n_group == 1, "the MoE block has no grouped top-k"
        E = scores.shape[1]
        mask = id_mask_of(E)
        biased = (scores + bias.float().unsqueeze(0)).contiguous()
        bits = biased.view(torch.int32)
        bid = block_id.to(torch.int32).unsqueeze(0)  # the key carries the block-order id
        keys = (((bits | mask) ^ mask) | bid).view(torch.float32)  # compared as fp32 values by the SFPU top-k
        return torch.topk(keys, k, dim=-1, sorted=True)[1]
    raise ValueError(mode)


def combine_weights(scores: torch.Tensor, idx: torch.Tensor, route_scale: float) -> torch.Tensor:
    w = scores.gather(1, idx)
    return w / (w.sum(-1, keepdim=True) + 1e-20) * route_scale


# ----------------------------------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------------------------------


def load_stats(idx: torch.Tensor, pl: Placement, experts: int) -> dict:
    flat = idx.flatten()
    per_expert = torch.bincount(flat, minlength=experts)
    per_chip = torch.bincount(pl.chip_of[flat], minlength=pl.chips).double()
    per_ubb = torch.bincount(pl.ubb_of[flat], minlength=pl.ubbs).double()

    def s(v):
        mean = float(v.mean())
        d = {"min": int(v.min()), "mean": mean, "max": int(v.max()), "max_over_mean": float(v.max()) / mean}
        try:
            from scipy.stats import chisquare

            r = chisquare(v.numpy())
            d.update(chi2=float(r.statistic), chi2_dof=len(v) - 1, chi2_p=float(r.pvalue))
        except Exception:  # (scipy absent)
            d.update(chi2=float(((v - mean) ** 2 / mean).sum()), chi2_dof=len(v) - 1)
        return d

    tokens_per_chip = torch.zeros(pl.chips)  # distinct tokens a chip receives (>= 1 of its experts picked)
    chips_of_tok = pl.chip_of[idx]
    for d in range(pl.chips):
        tokens_per_chip[d] = float((chips_of_tok == d).any(-1).sum())
    return {
        "per_chip": s(per_chip),
        "per_ubb": s(per_ubb),
        "per_expert_max": int(per_expert.max()),
        "per_expert_mean": float(per_expert.float().mean()),
        "capacity": pl.capacity,
        "per_expert_max_le_capacity": bool(int(per_expert.max()) <= pl.capacity),
        "max_rows_on_a_chip": int(per_chip.max()),  # token x expert pairs landing on the busiest chip
        "max_tokens_on_a_chip": int(tokens_per_chip.max()),
    }


def containment(idx: torch.Tensor, hot: torch.Tensor, experts: int) -> dict:
    is_hot = torch.zeros(experts, dtype=torch.bool)
    is_hot[hot] = True
    h = is_hot[idx]
    return {
        "selections_in_hot_pct": 100.0 * float(h.float().mean()),
        "tokens_all_hot_pct": 100.0 * float(h.all(-1).float().mean()),
        "leaked_tokens": int((~h.all(-1)).sum()),
    }


def min_bias_for_containment(scores: torch.Tensor, hot: torch.Tensor, k: int) -> float:
    """Exact (fp32, ref semantics) smallest uniform +B on `hot` that makes every token's top-k all hot: the k-th best
    hot score + B must beat the best non-hot score, for every token. B* = max_t(best_nonhot_t - kth_hot_t) (needs
    |hot| >= k). sigmoid scores lie in (0, 1), so B* < 1 always: any B >= 1 is sufficient by construction."""
    E = scores.shape[1]
    is_hot = torch.zeros(E, dtype=torch.bool)
    is_hot[hot] = True
    assert int(is_hot.sum()) >= k
    kth_hot = scores[:, is_hot].topk(k, dim=-1)[0][:, -1]
    best_cold = scores[:, ~is_hot].max(-1)[0]
    return float((best_cold - kth_hot).max())


def in_hot_spread(idx: torch.Tensor, scores: torch.Tensor, hot: torch.Tensor, k: int) -> dict:
    """Inside the hot set: per-expert load spread, and agreement with the ideal pick (the token's top-k among the hot
    experts by raw score), i.e. whether the bias kept the router's own ordering inside the hot set."""
    hot_sorted = hot.sort()[0]
    ideal_local = scores[:, hot_sorted].topk(k, dim=-1)[1]
    ideal = hot_sorted[ideal_local].sort(-1)[0]
    got = idx.sort(-1)[0]
    loads = torch.bincount(idx.flatten(), minlength=scores.shape[1])[hot_sorted].double()
    return {
        "hot_experts": int(hot.numel()),
        "token_pick_matches_ideal_pct": 100.0 * float((ideal == got).all(-1).float().mean()),
        "hot_expert_load_min": int(loads.min()),
        "hot_expert_load_max": int(loads.max()),
        "hot_expert_load_mean": float(loads.mean()),
        "hot_expert_load_max_over_mean": float(loads.max() / loads.mean()),
        "hot_experts_unused": int((loads == 0).sum()),
    }


# ----------------------------------------------------------------------------------------------------------------------
# Cross-checks against the repo's own code
# ----------------------------------------------------------------------------------------------------------------------


def _stub_ttnn():
    """A stand-in `ttnn` for modules that only touch it at import / in functions we do not call."""
    import importlib.abc
    import importlib.machinery
    import sys
    from unittest import mock

    prefixes = ("ttnn", "tracy", "tt_lib", "ttexalens", "tt_umd")
    if any(isinstance(f, importlib.abc.MetaPathFinder) and getattr(f, "_rbe_stub", False) for f in sys.meta_path):
        return

    class _StubLoader(importlib.abc.Loader):
        def create_module(self, spec):
            m = mock.MagicMock(name=spec.name)
            m.__path__ = []
            m.__spec__ = spec
            return m

        def exec_module(self, module):
            pass

    class _StubFinder(importlib.abc.MetaPathFinder):
        _rbe_stub = True

        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in prefixes:
                return importlib.machinery.ModuleSpec(name, _StubLoader(), is_package=True)
            return None

    sys.meta_path.insert(0, _StubFinder())


def crosscheck_init_helpers() -> dict:
    """Real init_helpers.create_gate_weights / ExpertMapping under a stub ttnn vs the copies here."""
    out = {}
    try:
        _stub_ttnn()
        from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import ExpertMapping
        from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import create_gate_weights as real_cgw

        for E, H, s in ((256, 6144, 9012), (896, 7168, 6079), (896, 7168, 6081)):
            a, b = real_cgw(E, H, seed=s), create_gate_weights(E, H, seed=s)
            out[f"create_gate_weights_{E}_{s}"] = bool(
                torch.equal(a["weight"], b["weight"])
                and torch.equal(a["e_score_correction_bias"], b["e_score_correction_bias"])
            )
        for (R, C), E in (((8, 4), 256), ((8, 4), 896), ((4, 4), 896)):
            epc = E // (R * C)
            real = ExpertMapping.create_global_expert_idx_table(epc, R, C)
            out[f"global_expert_idx_table_{R}x{C}_{E}"] = bool(
                torch.equal(real, create_global_expert_idx_table(epc, R, C))
            )
        out["imported"] = True
    except Exception as e:  # noqa: BLE001
        out["imported"] = False
        out["error"] = f"{type(e).__name__}: {e}"
    try:
        _stub_ttnn()
        from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import block_order_perm as real_bop

        class _M:
            def __init__(self, shape):
                self.shape = shape

        for (R, C), E in (((8, 4), 256), ((8, 4), 896), ((4, 4), 896)):
            epc = E // (R * C)
            out[f"block_order_perm_{R}x{C}_{E}"] = bool(
                torch.equal(real_bop(_M((R, C)), epc, 0), block_order_perm((R, C), epc, 0))
            )
    except Exception as e:  # noqa: BLE001
        out["block_order_perm_error"] = f"{type(e).__name__}: {e}"
    return out


def reference_gate_select(model: RouterModel, x: torch.Tensor, gate: dict, bias: torch.Tensor):
    """The repo's own gate on (x, gate weight, bias): GLM-5.3 -> deepseek_v3 MoEGate configured as
    reference/glm_5_3/moe.py:39-52; K3.1 -> KimiMoEGate (reference/kimi_k3/modeling_kimi_moe.py:154-254) with
    kimi_k3_hf_config's fields. Returns (topk_idx, topk_weight)."""
    from types import SimpleNamespace

    if model.name == "glm_5_3":
        from models.demos.deepseek_v3.reference.modeling_deepseek import MoEGate

        g = MoEGate(
            SimpleNamespace(
                num_experts_per_tok=model.top_k,
                n_routed_experts=model.experts,
                routed_scaling_factor=model.route_scale,
                scoring_func="sigmoid",
                topk_method="noaux_tc",
                n_group=model.n_group,
                topk_group=model.topk_group,
                norm_topk_prob=True,
                hidden_size=model.hidden,
            ),
            use_bitonic_sort=False,
        )
    else:
        from models.demos.deepseek_v3_d_p.reference.kimi_k3.modeling_kimi_moe import KimiMoEGate
        from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import kimi_k3_hf_config

        g = KimiMoEGate(kimi_k3_hf_config())
    g.eval()
    with torch.no_grad():
        g.weight.data = gate["weight"]
        g.e_score_correction_bias.data = bias.float()
        idx, w = g(x.float().unsqueeze(0))
    return idx, w
