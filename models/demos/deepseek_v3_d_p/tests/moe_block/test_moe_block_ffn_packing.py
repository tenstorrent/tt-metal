# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The model adapter (TtMoEBlockFfn) keeps a layer's prepared weights by their packing - host only, no device.

The chunk picks the block's plans, and the head's weights are packed for its plan's layout (GX x GY matmul cores, MT,
the K step KB): a layer whose calls change chunk must get weights packed for each block's plan, not the first block's.
The ops are replaced by fakes that record the layout each bundle was packed for, so one adapter run on two blocks is
compared with a fresh adapter for each. test_moe_block_models.test_moe_block_chunk_switch is the same check on a Galaxy,
on the block's outputs."""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.tt.moe_block import moe_block_ffn as mbf

H, IS, E, LAT = 64, 32, 32, 48  # (small dims: the fakes only read them)


def _lay(GY=10, MT=2, KB=8, NCH=1, NIT=1, GX=11):
    return SimpleNamespace(
        engine_columns=GX,
        engine_rows=GY,
        row_tiles_per_core=MT,
        k_step_tiles=KB,
        row_chunks=NCH,
        router_iterations=NIT,
        compact_reduce_scatter_zones=False,
    )


FLAT = dict(
    dram_banks=8,
    gate_up_weight_slots=8,
    column_groups_per_weight_slot=2,
    gate_up_pairs_per_core=1,
    units_per_core=0,
    gate_up_k_blocks=4,
    down_core_count=10,
    down_columns_per_core=[2] * 10,
    down_first_columns=list(range(0, 20, 2)),
    down_weight_region_tiles=96,
    row_tiles_per_sub_block=4,
    # (each core's 8 positions in one bank, cores 8 and 9 stacked after cores 0 and 1)
    down_bank_patterns=[[d % 8] * 8 for d in range(10)],
    down_weight_region_bases=[d // 8 * 8 for d in range(10)],
    down_weight_regions_per_bank=16,
)


class _FakeOps:
    """The adapter's moe_block calls: the head's plan is the block's (resources.head_lay); each prepared part records
    the layout it was packed for."""

    RouterScoreFunc = SimpleNamespace(Sigmoid="Sigmoid", Softmax="Softmax")

    def __init__(self):
        self.heads, self.tails, self.routed, self.plans = [], 0, [], 0
        self.router_biases = []  # (the router bias each prepared head was given)

    def plan_moe_head(self, resources, dtypes, accumulators, l1_free=None):
        self.plans += 1
        return SimpleNamespace(
            ok=True, planned=[SimpleNamespace(layout=resources.head_lay, predicted_us=1.0)], reason="", note=""
        )

    def prepare_moe_head_weights(self, gate, up, down, latent_down, rw, rb, *, resources, dtypes, accumulators):
        lay = resources.head_lay
        packed = (
            "head",
            lay.engine_columns,
            lay.engine_rows,
            lay.row_tiles_per_core,
            lay.k_step_tiles,
            round(float(gate.sum()), 3),
        )
        self.heads.append(packed)
        self.router_biases.append(rb)
        return packed

    def prepare_moe_tail_weights(self, latent_up, latent_norm, *, resources, row_blocks=1):
        self.tails += 1
        return ("w_up", round(float(latent_up.sum()), 3))


@pytest.fixture
def ops(monkeypatch):
    fake = _FakeOps()
    monkeypatch.setattr(mbf.ttnn.experimental, "moe_block", fake, raising=False)  # (the ops)
    monkeypatch.setattr(mbf, "moe_block_utils", fake)  # (the plans)
    monkeypatch.setattr(mbf.ttnn, "from_torch", lambda t, dtype=None: t)

    def routed(self, block, sources=None):  # (the flat_gather layout: the plan's packing fields)
        lay = self._routed_layout(block)
        packed = ("routed",) + tuple(str(lay[k]) for k in self._ROUTED_PACKING)
        fake.routed.append(packed)
        return packed, packed, packed

    monkeypatch.setattr(mbf.TtMoEBlockFfn, "_routed", routed)
    return fake


def _cfg(latent: bool, score: str = "Sigmoid"):
    dims = SimpleNamespace(
        num_experts=E,
        emb_dim=H,
        latent_dim=LAT if latent else None,
        routed_width=LAT if latent else H,
        routed_expert_hidden_dim=IS,
        router=SimpleNamespace(score_func=score),
    )
    return SimpleNamespace(__name__="fake", dims=dims)  # (no adapter: its dims are the fake's, _fake_dims)


@pytest.fixture(autouse=True)
def _fake_dims(monkeypatch):
    """The fake config's dims as the block's (moe_impl.moe_block_dims reads a real config's fields)."""
    monkeypatch.setattr(mbf, "moe_block_dims", lambda cfg: (cfg.dims, "silu"))


def _sd(latent: bool):
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    sd = {
        "gate_weights": {"weight": r(E, H), "e_score_correction_bias": r(E)},
        "shared_expert_weights": {"gate_proj": r(IS, H), "up_proj": r(IS, H), "down_proj": r(H, IS)},
        "routed_expert_weights": [None] * E,  # (not read: _routed is the fake's)
    }
    if latent:
        sd["latent_weights"] = {"down_proj": r(LAT, H), "up_proj": r(H, LAT), "norm": r(LAT)}
    return sd


def _block(head_lay, flat=None, accumulators=16, chunk_aligned=False):
    return SimpleNamespace(
        resources=SimpleNamespace(head_lay=head_lay),
        dtypes=SimpleNamespace(shared_weights="WeightDtype.Bf8"),
        accumulators=accumulators,
        row_blocks=1,
        plan=SimpleNamespace(flat_plan=SimpleNamespace(as_dict=lambda: dict(flat or FLAT))),
        chunk_aligned=chunk_aligned,
    )


def _ffn(latent: bool):
    mesh = SimpleNamespace(shape=(8, 4))
    return mbf.TtMoEBlockFfn(mesh, _cfg(latent), layer_idx=1, state_dict=_sd(latent))


def _ffn_scored(score: str, bias: bool):
    """An adapter of a model whose router scores with `score`, its state dict with or without a correction bias."""
    sd = _sd(False)
    if not bias:
        del sd["gate_weights"]["e_score_correction_bias"]
    return mbf.TtMoEBlockFfn(SimpleNamespace(shape=(8, 4)), _cfg(False, score), layer_idx=1, state_dict=sd), sd


def _same(a, b):
    return (a.head, a.gate_up, a.down, a.w_up) == (b.head, b.gate_up, b.down, b.w_up)


@pytest.mark.parametrize("latent", [False, True], ids=["glm", "k3-latent"])
def test_two_head_plans_one_adapter_vs_fresh(ops, latent):
    """Two blocks whose head plans pack differently (GY 10 MT 2 KB 8 / GY 5 MT 4 KB 12): one adapter called on A, B,
    A again gives each block the weights a fresh adapter makes for it."""
    a, b = _block(_lay(GY=10, MT=2, KB=8)), _block(_lay(GY=5, MT=4, KB=12))
    ffn = _ffn(latent)
    wa, wb, wa2 = ffn._weights(a), ffn._weights(b), ffn._weights(a)
    fa, fb = _ffn(latent)._weights(a), _ffn(latent)._weights(b)
    assert wb.head[2:5] == (5, 4, 12), f"block B got head weights packed for {wb.head[1:5]}"
    assert _same(wa, fa) and _same(wb, fb), "the shared adapter's weights differ from fresh adapters'"
    assert wa2 is wa, "block A's weights were not reused"
    assert ops.plans == 4, f"{ops.plans} head plans looked up: a block's later calls re-planned"  # (A, B; fa, fb)
    assert wb.gate_up is wa.gate_up, "the routed experts (same flat plan) were laid out again"
    if latent:
        assert wb.w_up is wa.w_up, "the tail's W' (chunk-independent) was prepared again"


@pytest.mark.parametrize("latent", [False, True], ids=["glm", "k3-latent"])
def test_same_packing_reused(ops, latent):
    """Full, prefix and single-chunk schedules with the same weight layout share one pack."""
    ffn = _ffn(latent)
    full = ffn._weights(_block(_lay(NCH=2, NIT=2), accumulators=16))
    prefix = ffn._weights(_block(_lay(NCH=1, NIT=1), chunk_aligned=True))
    single = ffn._weights(_block(_lay(NCH=1, NIT=1), accumulators=12))
    assert prefix.head is single.head is full.head
    assert prefix.gate_up is single.gate_up is full.gate_up
    assert len(ops.heads) == 1 and len(ops.routed) == 1


def test_routed_layout_change(ops):
    """A block whose flat plan lays the experts out differently (gate/up slots, or only the down cores' DRAM banks) gets
    its own routed weights; the head (same plan) is kept."""
    ffn = _ffn(True)
    w1 = ffn._weights(_block(_lay()))
    w2 = ffn._weights(_block(_lay(), flat={**FLAT, "column_groups_per_weight_slot": 4, "gate_up_weight_slots": 4}))
    w3 = ffn._weights(_block(_lay(), flat={**FLAT, "row_tiles_per_sub_block": 2}))  # (not a packing field)
    # (only the down cores' banks differ - another chip's harvesting: core 9 split over banks 1 and 2)
    split = FLAT["down_bank_patterns"][:9] + [[1] * 4 + [2] * 4]
    w4 = ffn._weights(_block(_lay(), flat={**FLAT, "down_bank_patterns": split}))
    assert w2.gate_up is not w1.gate_up and w2.head is w1.head and w2.w_up is w1.w_up
    assert w3 is w1
    assert w4.gate_up is not w1.gate_up and w4.head is w1.head, "a new down bank layout reused the old routed weights"
    assert len(ops.routed) == 3 and len(ops.heads) == 1 and ops.tails == 1


def test_router_bias_given_is_passed_on(ops):
    """A model with a score correction bias: the head gets it as it is."""
    ffn, sd = _ffn_scored("Sigmoid", bias=True)
    ffn._weights(_block(_lay()))
    assert torch.equal(ops.router_biases[0], sd["gate_weights"]["e_score_correction_bias"])


@pytest.mark.parametrize("score", ["Sigmoid", "Softmax"])
def test_router_without_bias_gets_zeros(ops, score):
    """A router without a correction bias (Mistral Large 4's softmax router): the head gets a zero bias an expert."""
    ffn, _ = _ffn_scored(score, bias=False)
    ffn._weights(_block(_lay()))
    (bias,) = ops.router_biases
    assert bias.shape == (E,) and bias.dtype == torch.float32 and not bias.any()


def test_softmax_router_refuses_a_bias(ops, expect_error):
    """A softmax router's scores take no bias (it would move the selection but not the weights): refused, not applied."""
    ffn, _ = _ffn_scored("Softmax", bias=True)
    with expect_error(AssertionError, "softmax router takes no score correction bias"):
        ffn._weights(_block(_lay()))
    assert not ops.heads


def test_cold_cache_writes_routed_tensorbins_and_drops_host_sd(ops, monkeypatch, tmp_path):
    """When cache_path and routed_expert_weights are both given, __init__ writes missing tensorbins and drops host_sd
    so _LazyLayers frees this layer's host tensors before loading the next layer (#70244)."""
    written = []
    routed_sources = []

    def fake_cache_routed(mesh, layer_idx, rw, cache, *, sp_axis=0, dtype=None):
        written.append((layer_idx, len(rw), cache, sp_axis))
        return len(rw)

    orig_routed = mbf.TtMoEBlockFfn._routed

    def spy_routed(self, block, sources=None):
        routed_sources.append(sources)
        return orig_routed(self, block, sources=sources)

    monkeypatch.setattr(mbf, "_cache_routed_experts", fake_cache_routed)
    monkeypatch.setattr(mbf.TtMoEBlockFfn, "_routed", spy_routed)
    monkeypatch.setattr(mbf, "_load_cached_head", lambda *a, **kw: None)
    monkeypatch.setattr(mbf, "_dump_cached_head", lambda *a, **kw: None)

    sd = _sd(False)
    partial_sd = {"routed_expert_weights": sd["routed_expert_weights"]}
    adapter = SimpleNamespace(
        moe_block_nonrouted_weights=lambda layer_idx, hf_config=None: {
            "router_weight": sd["gate_weights"]["weight"].float(),
            "router_bias": sd["gate_weights"]["e_score_correction_bias"].float(),
            "gate": sd["shared_expert_weights"]["gate_proj"].float(),
            "up": sd["shared_expert_weights"]["up_proj"].float(),
            "down": sd["shared_expert_weights"]["down_proj"].float(),
        }
    )
    monkeypatch.setattr(mbf, "model_adapter", lambda cfg: adapter)
    monkeypatch.setattr(mbf, "block_order_perm", lambda mesh, epc, sp_axis=0: torch.arange(E, dtype=torch.long))

    ffn = mbf.TtMoEBlockFfn(
        SimpleNamespace(shape=(8, 4)), _cfg(False), layer_idx=3, cache_path=tmp_path, state_dict=partial_sd
    )
    assert ffn.host_sd is None, "host_sd must be dropped immediately after persisting routed tensorbins"
    assert written == [(3, E, tmp_path, 0)]
    w = ffn._weights(_block(_lay()))
    assert w.head is not None and routed_sources == [None]


def test_partial_host_sd_falls_back_to_adapter_without_keyerror(ops, monkeypatch):
    """Without a cache_path, a partial host_sd missing gate_weights/shared_expert_weights falls back to the adapter."""
    sd = _sd(False)
    partial_sd = {"routed_expert_weights": sd["routed_expert_weights"]}
    adapter = SimpleNamespace(
        moe_block_nonrouted_weights=lambda layer_idx, hf_config=None: {
            "router_weight": sd["gate_weights"]["weight"].float(),
            "router_bias": sd["gate_weights"]["e_score_correction_bias"].float(),
            "gate": sd["shared_expert_weights"]["gate_proj"].float(),
            "up": sd["shared_expert_weights"]["up_proj"].float(),
            "down": sd["shared_expert_weights"]["down_proj"].float(),
        }
    )
    monkeypatch.setattr(mbf, "model_adapter", lambda cfg: adapter)
    ffn = mbf.TtMoEBlockFfn(SimpleNamespace(shape=(8, 4)), _cfg(False), layer_idx=1, state_dict=partial_sd)
    w = ffn._weights(_block(_lay()))
    assert w.head is not None and len(ops.heads) == 1


def test_head_cache_hit_skips_checkpoint_and_prepare(ops, monkeypatch, tmp_path):
    """A warm MoEHeadWeights cache hit skips host_weights() and prepare_moe_head_weights()."""
    store = {}

    def fake_load_head(mesh, cache, layer_idx, head_key, sp_axis):
        return store.get((cache, layer_idx, head_key, sp_axis))

    def fake_dump_head(cache, layer_idx, head_key, sp_axis, head):
        store[(cache, layer_idx, head_key, sp_axis)] = head

    host_calls = []
    sd = _sd(False)
    adapter = SimpleNamespace(
        moe_block_nonrouted_weights=lambda layer_idx, hf_config=None: (
            host_calls.append(layer_idx)
            or {
                "router_weight": sd["gate_weights"]["weight"].float(),
                "router_bias": sd["gate_weights"]["e_score_correction_bias"].float(),
                "gate": sd["shared_expert_weights"]["gate_proj"].float(),
                "up": sd["shared_expert_weights"]["up_proj"].float(),
                "down": sd["shared_expert_weights"]["down_proj"].float(),
            }
        )
    )
    monkeypatch.setattr(mbf, "model_adapter", lambda cfg: adapter)
    monkeypatch.setattr(mbf, "block_order_perm", lambda mesh, epc, sp_axis=0: torch.arange(E, dtype=torch.long))
    monkeypatch.setattr(mbf, "device_sources", lambda *a, **kw: ["dev_src"])
    monkeypatch.setattr(mbf, "_load_cached_head", fake_load_head)
    monkeypatch.setattr(mbf, "_dump_cached_head", fake_dump_head)

    blk = _block(_lay())
    ffn1 = mbf.TtMoEBlockFfn(SimpleNamespace(shape=(8, 4)), _cfg(False), layer_idx=2, cache_path=tmp_path)
    w1 = ffn1._weights(blk)
    assert len(host_calls) == 1 and len(ops.heads) == 1

    ffn2 = mbf.TtMoEBlockFfn(SimpleNamespace(shape=(8, 4)), _cfg(False), layer_idx=2, cache_path=tmp_path)
    w2 = ffn2._weights(blk)
    assert w2.head == w1.head
    assert len(host_calls) == 1, "warm head cache hit must not re-read checkpoint"
    assert len(ops.heads) == 1, "warm head cache hit must not re-run prepare_moe_head_weights"
