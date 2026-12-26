# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSA (sparse MLA) cache/loading tests — the contract added by the sparse_mla_cache_loading plan.

Dense MLA cache coverage lives in cache/test_mla_cache.py. This suite verifies the sparse-specific
behavior: sparse capability is resolved explicitly (config / host weights / cache), the offline
cache build emits the indexer tensorbins, cache-only construction stays sparse (binds TtIndexer,
never dense), completeness covers the indexer files.

The `matches_config` test is host-only (no device); the build→cache-only→PCC test runs on a TP>=2
mesh so the dense 128-head epilogue fits (TP=1 overflows L1).
"""

import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from loguru import logger
from ttnn.device import is_blackhole

import ttnn
from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import (
    IndexerCacheDtype,
    IndexerPrecision,
    SparseMLAReference,
    random_mla_weights,
)
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config, glm_5_3_hf_config
from models.demos.deepseek_v3_d_p.reference.kimi_k3_1_config import kimi_k3_1_hf_config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.sparse_mla.sparse_mla_reference import run_cpu_reference_chunked
from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
from models.demos.deepseek_v3_d_p.tt.mla.indexer import (
    IndexerSelectionState,
    ReuseIndexer,
    TtIndexer,
    index_keys_hadamard_rotated,
    indexer_layer_is_reused,
    normalized_hadamard_matrix,
    resolve_has_indexer,
    rotate_index_keys,
)
from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import create_fabric_router_config, get_max_payload_size
from models.demos.deepseek_v3_d_p.tt.tt_ccl import _SPARSE_MLA_OVERLAP_GATHER_ROWS, TT_CCL
from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker, report_and_clear
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import (
    MlaKvCache,
    MlaKvCacheFormat,
    MlaKvCacheGeometry,
    init_kvpe_cache,
    init_mla_kv_cache,
)
from models.demos.deepseek_v3_d_p.utils.test_utils import WH_WORKER_L1_SIZE
from tt_py_test_utils_common.utils_for_testing import comp_pcc

CACHE_DIR = Path("/tmp/DS_PREFILL_sparse_mla")
SEQ_LEN = 256
SP_AXIS, TP_AXIS = 0, 1


def test_indexer_precision_rejects_bf16_compute_with_bfp_keys(expect_error):
    with expect_error(ValueError, "Unsupported indexer precision"):
        IndexerPrecision(compute_dtype=torch.bfloat16, cache_dtype=IndexerCacheDtype.BFP4)


def test_chunked_reference_cache(tmp_path):
    """A warm oracle must match the input, key precision and requested selections."""
    config = glm_5_3_hf_config(max_seq=5)
    config.hidden_size = config.q_lora_rank = config.kv_lora_rank = 32
    config.num_attention_heads = config.index_n_heads = 2
    config.index_topk = 3
    weights = random_mla_weights(config)
    hidden = torch.randn(1, 5, 32, generator=torch.Generator().manual_seed(42), dtype=torch.bfloat16)

    def run(precision, collect_topk):
        return run_cpu_reference_chunked(
            config,
            weights,
            hidden,
            5,
            2,
            tmp_path,
            "same_source",
            indexer_precision=precision,
            collect_topk=collect_topk,
        )

    bfp4 = IndexerPrecision(compute_dtype=torch.float32, cache_dtype=IndexerCacheDtype.BFP4)
    bfp8 = IndexerPrecision(compute_dtype=torch.float32, cache_dtype=IndexerCacheDtype.BFP8)
    assert run(bfp4, False).topk is None
    selected = run(bfp4, True)
    # First chunk has fewer than k keys. Later chunks must use absolute query positions.
    assert selected.topk.shape == (5, 3)
    assert selected.topk[:3].sort().values.tolist() == [[-1, -1, 0], [-1, 0, 1], [0, 1, 2]]
    with patch.object(SparseMLAReference, "forward", side_effect=AssertionError("Expected a cache hit")):
        assert torch.equal(run(bfp4, True).topk, selected.topk)
    assert not torch.equal(run(bfp8, True).index, selected.index)
    high = run(IndexerPrecision(compute_dtype=torch.float32, cache_dtype=IndexerCacheDtype.BF16), True)
    assert high.index.dtype == torch.bfloat16
    assert high.topk.shape == selected.topk.shape
    assert not torch.equal(high.index, run(IndexerPrecision(), True).index)
    hidden.zero_()
    assert torch.count_nonzero(run(bfp4, True).index) == 0


# --------------------------------------------------------------------------------------------------
# Host-only: the decode-compatible Hadamard is orthonormal, so applying it to both indexer operands
# preserves their score while spreading values before cache quantization.
# --------------------------------------------------------------------------------------------------
def test_normalized_hadamard_preserves_indexer_scores():
    h = normalized_hadamard_matrix(128).float()
    identity = torch.eye(128)
    torch.testing.assert_close(h.T @ h, identity, rtol=2e-3, atol=2e-3)

    torch.manual_seed(0)
    q = torch.randn(3, 128)
    k = torch.randn(5, 128)
    torch.testing.assert_close((q @ h) @ (k @ h).T, q @ k.T, rtol=2e-3, atol=2e-3)


def test_normalized_hadamard_rejects_non_power_of_two(expect_error):
    with expect_error(AssertionError, "power of two"):
        normalized_hadamard_matrix(96)


# The index cache's key basis is a model fact: GLM / DS-V3.2 decode store keys
# Hadamard-rotated (absent field -> rotated), Kimi-K3.1's reference and decode do not.
def test_index_key_basis_follows_the_model_config():
    assert index_keys_hadamard_rotated(glm_5_3_hf_config())
    assert index_keys_hadamard_rotated(SimpleNamespace())  # a DS-V3.2 HF config carries no index_hadamard
    k31 = kimi_k3_1_hf_config()
    assert not index_keys_hadamard_rotated(k31)

    # H4 = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]] / 2.
    keys = torch.tensor([[1.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0]])
    torch.testing.assert_close(rotate_index_keys(k31, keys), keys)
    rotated = rotate_index_keys(glm_5_3_hf_config(), keys)
    torch.testing.assert_close(rotated, torch.tensor([[0.5, 0.5, 0.5, 0.5], [4.0, 0.0, 0.0, 0.0]]))
    torch.testing.assert_close(rotate_index_keys(glm_5_3_hf_config(), rotated), keys)  # its own inverse


# NOTE: test_sp1_kvpe_slice_materializes_only_multi_slot_cache used to live here. It asserted that
# _gather_kvpe_prefix's sp==1 branch kept a single-slot slice as an alias and only materialised DRAM
# for a real slot selection. That branch is gone: the sparse path now has one gather (the full-mesh
# snake), so there is no host ttnn.slice to characterise.


# --------------------------------------------------------------------------------------------------
# Host-only: the config-detection path, isolated from the host/cache fallbacks. A regression where a
# variant's runtime config stops carrying the DSA fields would be masked by the PCC test below (it can
# resolve sparse via the cache), so assert matches_config / resolve_has_indexer directly.
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("variant", ["glm_5_3"], indirect=True, ids=["glm_5_3"])
def test_matches_config_detects_dsa(variant, config_only):
    assert TtIndexer.matches_config(config_only), f"{variant.name}: runtime config should carry DSA index_* fields"
    # No host weights, no cache, no explicit override -> still resolves sparse purely from the config.
    assert resolve_has_indexer(config_only) is True


# --------------------------------------------------------------------------------------------------
# Host-only: completeness is dtype-aware. as_tensor stamps the requested dtype into the tensorbin
# filename, so a cache holding only the OLD bf16 wq_b/wk (before those two projections went bf8) must
# read as INCOMPLETE — else cache-only construction finds no bf8 file and loads the empty placeholder
# as garbage weights. No device: this is pure filename logic on check_cache_complete.
# --------------------------------------------------------------------------------------------------
def _touch_indexer_bin(cache_dir, prefix, short, dtype, layout=ttnn.TILE_LAYOUT):
    # Reproduce the exact name as_tensor writes: core.py appends `_dtype_{dtype.name}_layout_{layout.name}`.
    (cache_dir / f"{prefix}.indexer_{short}_dtype_{dtype.name}_layout_{layout.name}.tensorbin").touch()


def test_check_cache_complete_is_dtype_aware(tmp_path):
    prefix = "layer_0.mla"
    expected = TtIndexer.WEIGHT_DTYPES

    def write(dtypes):
        for f in tmp_path.glob("*.tensorbin"):
            f.unlink()
        for name in TtIndexer.WEIGHT_NAMES:
            _touch_indexer_bin(tmp_path, prefix, TtIndexer._cache_short_name(name), dtypes[name])

    # Stale pre-bf8 cache: wq_b/wk on disk but at bf16 -> incomplete (their bf8 tensorbins are absent).
    write({**expected, "indexer.wq_b": ttnn.bfloat16, "indexer.wk": ttnn.bfloat16})
    assert not TtIndexer.check_cache_complete(
        tmp_path, prefix
    ), "bf16-only wq_b/wk must fail the bf8 completeness check"

    # Each weight at its expected dtype -> complete.
    write(expected)
    assert TtIndexer.check_cache_complete(tmp_path, prefix), "expected-dtype cache must be complete"

    # Superset cache (bf16 kept alongside bf8, as regenerated caches carry) -> still complete.
    _touch_indexer_bin(tmp_path, prefix, TtIndexer._cache_short_name("indexer.wq_b"), ttnn.bfloat16)
    _touch_indexer_bin(tmp_path, prefix, TtIndexer._cache_short_name("indexer.wk"), ttnn.bfloat16)
    assert TtIndexer.check_cache_complete(tmp_path, prefix), "bf8 present alongside bf16 must stay complete"


# --------------------------------------------------------------------------------------------------
# Host-only: GLM-5.3 indexer-reuse map + gating. Lock the full/shared generator and the ReuseIndexer
# contract without a device — the device tests exercise reuse but never assert the map that drives it.
# --------------------------------------------------------------------------------------------------
def test_glm53_indexer_types_generator():
    """full/shared map derives from freq=4/offset=3: full at {0,1,2,6,10,...,74}, length NUM_LAYERS, and
    the hf_config namespace exposes the same list the device + cache build read."""
    types = GLM53Config.indexer_types()
    assert len(types) == GLM53Config.NUM_LAYERS
    assert set(types) == {"full", "shared"}
    full = [i for i, t in enumerate(types) if t == "full"]
    expected_full = [0, 1, 2] + list(range(6, GLM53Config.NUM_LAYERS, 4))
    assert full == expected_full, f"full layers {full} != expected {expected_full}"
    assert glm_5_3_hf_config().indexer_types == types


def test_indexer_layer_is_reused_gating():
    """indexer_layer_is_reused is True only on shared layers. A config WITHOUT indexer_types is all-full
    -> always False."""
    cfg = glm_5_3_hf_config()
    for i in (0, 1, 2, 6, 10, 74):
        assert indexer_layer_is_reused(cfg, i) is False, f"L{i} is a full layer"
    for i in (3, 4, 5, 7, 8, 9, 77):
        assert indexer_layer_is_reused(cfg, i) is True, f"L{i} is a shared layer"
    no_map = SimpleNamespace(index_topk=2048, index_n_heads=32, index_head_dim=128)
    assert all(indexer_layer_is_reused(no_map, i) is False for i in range(GLM53Config.NUM_LAYERS))


def test_reuse_indexer_forward_raises(expect_error):
    """A shared layer must be handed a prior full layer's top-k; ReuseIndexer.forward must fail loud
    rather than silently return None (which would drop the layer to a dense path)."""
    with expect_error(RuntimeError, "reused top-k"):
        ReuseIndexer().forward()


def test_glm53_persistent_indexer_indices_are_replaced_without_deallocation(monkeypatch):
    """A new full layer overwrites persistent scratch before the previous wrapper is replaced.

    Explicitly deallocating that wrapper would invalidate the new result backed by the same buffer;
    ordinary reference replacement must carry layer 6's indices safely into shared layer 7.
    """
    import models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer as transformer_module

    modes = GLM53Config.indexer_types()[:8]
    full_outputs = {layer_idx: object() for layer_idx, mode in enumerate(modes) if mode == "full"}
    latest_full = None

    class FakeLayer:
        def __init__(self, layer_idx, mode):
            self.layer_idx = layer_idx
            self.mode = mode
            self.mla = SimpleNamespace(is_kv_source=False)

        def __call__(self, hidden, *args, indexer_indices, **kwargs):
            nonlocal latest_full
            assert kwargs["kv_record"] is None
            if self.mode == "full":
                assert indexer_indices is None
                latest_full = full_outputs[self.layer_idx]
                result = latest_full
            else:
                assert indexer_indices is latest_full
                result = indexer_indices
            return hidden, None, result

    transformer = object.__new__(TtPrefillTransformer)
    transformer.is_chunked = True
    transformer.indexed_rope = object()
    transformer._has_indexer = True
    transformer.is_first_rank = False
    transformer.indexer_types = modes
    # GLM-5.3 shares the top-k indices. Each layer owns its KV.
    transformer.num_layers = len(modes)
    transformer._kv_consumer = [False] * transformer.num_layers
    transformer.first_layer_idx = 0
    transformer.layers = [FakeLayer(layer_idx, mode) for layer_idx, mode in enumerate(modes)]
    transformer.padding_side = "right"
    transformer.kv_only_last_layer = False
    transformer.is_last_rank = False

    monkeypatch.setattr(transformer_module, "signpost", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        ttnn,
        "deallocate",
        lambda tensor: pytest.fail("persistent indexer indices must not be explicitly deallocated"),
    )

    hidden = object()
    assert transformer.forward(hidden, kvpe_cache=object(), actual_isl=0, actual_start=0) is hidden
    assert latest_full is full_outputs[6]


def test_indexer_gate_reduce_scatter_uses_fp32_accumulation(monkeypatch):
    """The sequence reduce-scatter must preserve the previous gate reduction's FP32 accumulation."""
    compute_config = object()
    reduced = object()
    call = {}

    def fake_reduce_scatter(tensor, **kwargs):
        call.update(kwargs)
        return reduced

    tt_ccl = SimpleNamespace(
        get_and_cycle_rs_semaphore_handles=lambda **kwargs: "rs_semaphores",
        get_and_cycle_barrier_semaphore_handle=lambda **kwargs: "barrier_semaphore",
    )
    indexer = SimpleNamespace(
        tp_factor=4,
        tp_axis=1,
        tt_ccl=tt_ccl,
        ccl_num_links=2,
        tp_ccl_topology="topology",
        hifi4_fp32_compute_kernel_config=compute_config,
    )
    monkeypatch.setattr(ttnn.experimental, "reduce_scatter_minimal_async", fake_reduce_scatter)

    assert TtIndexer._tp_reduce_scatter_sequence(indexer, object()) is reduced
    assert call["compute_kernel_config"] is compute_config


@pytest.mark.parametrize("use_metadata", [False, True])
def test_indexer_selection_stages_thread_runtime_metadata(monkeypatch, use_metadata):
    """Host-only contract test for the overlap seam: local selection forwards the score state's
    runtime bound and core selection, while TP=1 finalization is an identity."""
    indexer = object.__new__(TtIndexer)
    indexer.index_topk_capacity = 512
    logits = object()
    local_indices = object()
    core_grid = object()
    subdevice_id = object()
    captured = {}

    def fake_topk(input_tensor, **kwargs):
        captured["input"] = input_tensor
        captured.update(kwargs)
        return local_indices

    monkeypatch.setattr(ttnn.experimental, "topk_large_indices", fake_topk)
    metadata = object() if use_metadata else None
    state = IndexerSelectionState(
        logits,
        topk_valid_length=None if use_metadata else 768,
        requires_tp_redistribution=False,
        valid_length_tensor=metadata,
        valid_length_offset=128 if use_metadata else 0,
    )

    selected = indexer.select_local(state, subdevice_id=subdevice_id, sub_core_grids=core_grid)
    assert selected is local_indices
    assert captured == {
        "input": logits,
        "k": 512,
        "valid_length": None if use_metadata else 768,
        **(
            {"valid_length_tensor": metadata, "valid_length_offset": 128, "valid_end_tensor": None}
            if use_metadata
            else {}
        ),
        "subdevice_id": subdevice_id,
        "sub_core_grids": core_grid,
        # Unset here; the overlap region is what passes NOC_0.
        "dram_read_noc": None,
    }
    assert indexer.finalize_distribution(selected, state) is local_indices


def test_indexer_forward_is_sequential_stage_wrapper(monkeypatch):
    """The compatibility API remains score -> local select -> TP distribution in that order."""
    indexer = object.__new__(TtIndexer)
    state = object()
    local_indices = object()
    final_indices = object()
    calls = []

    metadata = (object(), object(), object())

    def score(*args, **kwargs):
        assert kwargs["metadata"] is metadata
        calls.append("score")
        return state

    monkeypatch.setattr(indexer, "score", score)
    monkeypatch.setattr(
        indexer,
        "select_local",
        lambda actual_state: calls.append(("select_local", actual_state)) or local_indices,
    )
    monkeypatch.setattr(
        indexer,
        "finalize_distribution",
        lambda actual_indices, actual_state: calls.append(("finalize", actual_indices, actual_state)) or final_indices,
    )

    assert indexer.forward(object(), object(), 32, metadata=metadata) is final_indices
    assert calls == ["score", ("select_local", state), ("finalize", local_indices, state)]


class _FakeOverlapMesh:
    def __init__(self, x, y):
        self.grid = ttnn.CoreCoord(x, y)
        self.calls = []

    def compute_with_storage_grid_size(self):
        return self.grid

    def create_sub_device_manager(self, subdevices, local_l1_size):
        self.calls.append(("create", subdevices, local_l1_size))
        return "manager"

    def clear_loaded_sub_device_manager(self):
        self.calls.append("clear")

    def remove_sub_device_manager(self, manager):
        self.calls.append(("remove", manager))


def _bare_tt_ccl(mesh):
    ccl = object.__new__(TT_CCL)
    ccl.mesh_device = mesh
    ccl.sparse_mla_overlap_resources = None
    ccl.sparse_mla_overlap_semaphores = {}
    return ccl


def test_sparse_mla_overlap_qb2_profile_resources_and_teardown(monkeypatch):
    """The local proxy splits its 11x10 grid by worker row (top-k / KV gather), a mesh-initialized pair, and idempotent
    teardown."""
    mesh = _FakeOverlapMesh(11, 10)
    gather_cores = 11 * _SPARSE_MLA_OVERLAP_GATHER_ROWS
    ccl = _bare_tt_ccl(mesh)
    events = []
    semaphores = iter(("ready", "valid"))
    monkeypatch.setattr(
        ttnn,
        "get_memory_view",
        lambda *_: SimpleNamespace(total_bytes_per_bank=2048),
    )
    monkeypatch.setattr(
        ttnn,
        "create_global_semaphore",
        lambda _mesh, cores, initial, buffer_type: events.append(
            ("create_sem", cores.num_cores(), initial, buffer_type)
        )
        or next(semaphores),
    )
    monkeypatch.setattr(ttnn, "synchronize_device", lambda actual_mesh: events.append(("sync", actual_mesh)))
    monkeypatch.setattr(
        ttnn,
        "reset_global_semaphore_value",
        lambda semaphore, value: events.append(("reset", semaphore, value)),
    )

    resources = ccl.get_sparse_mla_overlap_resources("qb2_rows1")
    assert resources.topk_core_grid.num_cores() == 11 * 10 - gather_cores
    assert resources.gather_core_grid.num_cores() == gather_cores
    assert resources.ready_semaphore == "ready"
    assert resources.data_valid_semaphore == "valid"
    assert ccl.get_sparse_mla_overlap_resources("qb2_rows1") is resources
    assert mesh.calls[0][0] == "create" and mesh.calls[0][2] == 0
    assert events[:3] == [
        ("create_sem", gather_cores, 0, ttnn.BufferType.L1_SMALL),
        ("create_sem", gather_cores, 0, ttnn.BufferType.L1_SMALL),
        ("sync", mesh),
    ]

    ccl.release_sparse_mla_overlap_manager()
    ccl.release_sparse_mla_overlap_manager()
    assert mesh.calls[-2:] == ["clear", ("remove", "manager")]
    assert events[-4:] == [
        ("sync", mesh),
        ("reset", "ready", 0),
        ("reset", "valid", 0),
        ("sync", mesh),
    ]

    # The next model on the mesh registers a new manager over the same, reset pair: cached gather programs still hold
    # the pair, so a new one would pin a second pair in L1_SMALL.
    created = sum(event[0] == "create_sem" for event in events)
    again = ccl.get_sparse_mla_overlap_resources("qb2_rows1")
    assert again is not resources
    assert (again.ready_semaphore, again.data_valid_semaphore) == ("ready", "valid")
    assert sum(event[0] == "create_sem" for event in events) == created
    assert sum(call[0] == "create" for call in mesh.calls if isinstance(call, tuple)) == 2


@pytest.mark.parametrize(
    "profile,grid",
    [("galaxy_rows1", (11, 10)), ("loudbox_rows1", (12, 9)), ("qb2_rows1", (12, 10))],
)
def test_sparse_mla_overlap_profiles_fail_closed(profile, grid, expect_error):
    ccl = _bare_tt_ccl(_FakeOverlapMesh(*grid))
    with expect_error(ValueError, "requires a"):
        ccl.get_sparse_mla_overlap_resources(profile)


@pytest.mark.parametrize("profile,width", [("qb2_rows2", 11), ("loudbox_rows2", 12)])
def test_sparse_mla_overlap_rejects_unknown_two_row_profiles(profile, width, expect_error):
    ccl = _bare_tt_ccl(_FakeOverlapMesh(width, 10))
    with expect_error(ValueError, "unknown sparse MLA overlap profile"):
        ccl.get_sparse_mla_overlap_resources(profile)


@pytest.mark.parametrize(
    "profile,grid,gather_rows",
    [
        ("auto", (12, 10), 1),
        ("auto", (11, 10), 1),
        ("loudbox_rows1", (12, 10), 1),
        ("galaxy_rows1", (12, 10), 1),
        ("qb2_rows1", (11, 10), 1),
    ],
)
def test_sparse_mla_overlap_profile_row_split(monkeypatch, profile, grid, gather_rows):
    """The gather takes the top gather_rows worker rows at full width and top-k takes the rest.

    auto is what GLM 5.3 selects and must resolve to the one-row split. Full width matters on row 0: it is what
    keeps a core under every Ethernet core, so the fabric CCL senders stay one NoC hop from their links.
    """
    width, height = grid
    ccl = _bare_tt_ccl(_FakeOverlapMesh(width, height))
    monkeypatch.setattr(ttnn, "get_memory_view", lambda *_: SimpleNamespace(total_bytes_per_bank=2048))
    monkeypatch.setattr(ttnn, "create_global_semaphore", lambda *_: object())
    monkeypatch.setattr(ttnn, "synchronize_device", lambda *_: None)

    resources = ccl.get_sparse_mla_overlap_resources(profile)

    def cells(core_range_set):
        return {
            (x, y)
            for cr in core_range_set.ranges()
            for y in range(cr.start.y, cr.end.y + 1)
            for x in range(cr.start.x, cr.end.x + 1)
        }

    gather, topk = cells(resources.gather_core_grid), cells(resources.topk_core_grid)
    assert gather == {(x, y) for x in range(width) for y in range(gather_rows)}
    assert topk == {(x, y) for x in range(width) for y in range(gather_rows, height)}
    assert gather | topk == {(x, y) for x in range(width) for y in range(height)}


def test_sparse_mla_overlap_region_orders_join_before_distribution(monkeypatch):
    """Only local top-k and KV gather run while the manager is loaded; TP finalization follows clear."""
    mla = object.__new__(ttMLA)
    events = []
    state = object()
    local_indices = object()
    final_indices = object()
    gathered = object()
    resources = SimpleNamespace(
        manager_id="manager",
        topk_subdevice_id="topk_sd",
        topk_core_grid="topk_grid",
        gather_subdevice_id="gather_sd",
        gather_core_grid="gather_grid",
        ready_semaphore="ready",
        data_valid_semaphore="valid",
    )

    class FakeMesh:
        loaded = False

        def load_sub_device_manager(self, manager):
            assert manager == "manager"
            self.loaded = True
            events.append("load")

        def clear_loaded_sub_device_manager(self):
            self.loaded = False
            events.append("clear")

    class FakeIndexer:
        def select_local(self, actual_state, **kwargs):
            assert mla.mesh_device.loaded
            assert actual_state is state
            assert kwargs == {"subdevice_id": "topk_sd", "sub_core_grids": "topk_grid", "dram_read_noc": ttnn.NOC.NOC_0}
            events.append("topk")
            return local_indices

        def finalize_distribution(self, actual_indices, actual_state):
            assert not mla.mesh_device.loaded
            assert actual_indices is local_indices and actual_state is state
            events.append("finalize")
            return final_indices

    mla.mesh_device = FakeMesh()
    mla._indexer = FakeIndexer()
    mla._sparse_mla_overlap = resources
    mla.tt_ccl = SimpleNamespace(reset_sparse_mla_overlap_semaphores=lambda: events.append("reset"))

    def fake_gather(*args, **kwargs):
        assert mla.mesh_device.loaded
        assert kwargs["overlap_resources"] is resources
        events.append("gather")
        return gathered

    mla._gather_kvpe_prefix = fake_gather
    markers = []
    monkeypatch.setattr(ttnn, "tracy_message", markers.append)

    actual_indices, actual_gathered = mla._select_and_gather_overlapped(
        selection_state=state,
        kvpe_cache=object(),
        cache_batch_idx=3,
        populated_global=4096,
        seq_len_local=640,
    )
    assert actual_indices is final_indices and actual_gathered is gathered
    assert events == ["load", "topk", "gather", "clear", "finalize"]
    assert markers == [
        "`TT_SIGNPOST: SPARSE_MLA_OVERLAP_START`",
        "`TT_SIGNPOST: SPARSE_MLA_LOCAL_TOPK`",
        "`TT_SIGNPOST: SPARSE_MLA_KV_GATHER`",
        "`TT_SIGNPOST: SPARSE_MLA_OVERLAP_END`",
        "`TT_SIGNPOST: SPARSE_MLA_INDEX_REDISTRIBUTION`",
    ]


@pytest.mark.parametrize("failure_stage", ["topk", "gather"])
def test_sparse_mla_overlap_region_recovers_after_exception(monkeypatch, expect_error, failure_stage):
    """An enqueue failure cannot leave the manager loaded or caller-owned semaphore state reusable."""
    mla = object.__new__(ttMLA)
    events = []
    mla._sparse_mla_overlap = SimpleNamespace(manager_id="manager", topk_subdevice_id=0, topk_core_grid="grid")
    mla.mesh_device = SimpleNamespace(
        load_sub_device_manager=lambda manager: events.append(("load", manager)),
        clear_loaded_sub_device_manager=lambda: events.append("clear"),
    )

    def select_local(*args, **kwargs):
        events.append("topk")
        if failure_stage == "topk":
            raise ValueError("boom")
        return object()

    def gather(*args, **kwargs):
        events.append("gather")
        raise ValueError("boom")

    mla._indexer = SimpleNamespace(select_local=select_local)
    mla._gather_kvpe_prefix = gather
    mla.tt_ccl = SimpleNamespace(reset_sparse_mla_overlap_semaphores=lambda: events.append("reset"))
    monkeypatch.setattr(ttnn, "tracy_message", lambda _: None)

    with expect_error(ValueError, "boom"):
        mla._select_and_gather_overlapped(
            selection_state=object(),
            kvpe_cache=object(),
            cache_batch_idx=0,
            populated_global=32,
            seq_len_local=32,
        )
    expected_branch_events = ["topk"] if failure_stage == "topk" else ["topk", "gather"]
    assert events == [("load", "manager"), *expected_branch_events, "clear", "reset"]


@pytest.mark.parametrize("fabric", [ttnn.FabricConfig.FABRIC_2D, ttnn.FabricConfig.FABRIC_2D_TORUS_XY])
def test_sparse_mla_overlap_full_mesh_tp_gather_threads_external_resources(monkeypatch, fabric):
    """The overlapped prefix gather passes the selected strip and both persistent semaphore handles.

    The sparse path has exactly one gather shape -- a single full-mesh (cluster_axis=None) snake over the
    SPxTP-deduped cache -- so this is the only external-resource threading case there is.
    """
    mla = object.__new__(ttMLA)
    mla.sp_axis = 0
    mla.tp_axis = 1
    monkeypatch.setattr(mla, "_declared_seq_shard_factor", lambda _: 4)
    mla.mesh_device = object()
    monkeypatch.setattr(
        ttnn, "get_fabric_config", lambda mesh_device: fabric if mesh_device is mla.mesh_device else None
    )
    mla.sp_factor = 2
    mla.tp_factor = 2
    mla.ccl_num_links = 2
    monkeypatch.setattr(ttMLA, "_sparse_kv_gather_buffer", "persistent_output")
    geometry = MlaKvCacheGeometry(latent_dim=512, rope_dim=64)
    storage = SimpleNamespace(shape=(1, 1, 64, 576), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    gathered_storage = SimpleNamespace(shape=(1, 1, 256, 576), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    cache = MlaKvCache(MlaKvCacheFormat.BF16_RM, storage, geometry)
    resources = SimpleNamespace(
        gather_subdevice_id="gather_sd",
        gather_core_grid="gather_grid",
        ready_semaphore="ready",
        data_valid_semaphore="valid",
    )
    captured = {}

    def fake_gather(input_tensor, **kwargs):
        captured["input"] = input_tensor
        captured.update(kwargs)
        return gathered_storage

    monkeypatch.setattr(ttnn.experimental, "high_bw_all_gather", fake_gather)
    result = mla._gather_kvpe_prefix(
        cache,
        cache_batch_idx=0,
        populated_global=128,
        block_cyclic_chunk_local=64,
        overlap_resources=resources,
    )

    assert result.storage is gathered_storage
    assert captured == {
        "input": storage,
        "dim": 2,
        "output_tensor": "persistent_output",
        "num_links": 2,
        "cluster_axis": None,
        "full_mesh_outer_axis": 0,
        "input_batch_index": 0,
        "gathered_dim_size": 128,
        "subdevice_id": "gather_sd",
        "sub_core_grids": "gather_grid",
        "ready_semaphore": "ready",
        "data_valid_semaphore": "valid",
    }


def test_matches_config_rejects_dense():
    """A dense DeepSeek-V3 / R1-style config (no index_* fields) must not look sparse."""
    dense = SimpleNamespace(q_lora_rank=1536, hidden_size=7168)
    assert TtIndexer.matches_config(dense) is False
    assert resolve_has_indexer(dense) is False
    # ...unless a caller explicitly forces it (escape hatch).
    assert resolve_has_indexer(dense, explicit=True) is True


# --------------------------------------------------------------------------------------------------
# Device: build -> cache-only load stays sparse and reproduces the from-weights output.
# --------------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def cleanup_cache():
    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    yield
    report_and_clear()


def _forward(mla, mesh_device, rope_tensors, kvpe_cache, index_kv_cache, hidden):
    """One full-sequence chunk at offset 0, mirroring run_mla_inference's SP×TP input sharding."""
    shard_dims = [None, None]
    shard_dims[TP_AXIS], shard_dims[SP_AXIS] = -1, -2
    tt_hidden = ttnn.from_torch(
        hidden.unsqueeze(0),  # [1, batch, seq, hidden]
        device=mesh_device,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
    )
    out = mla.forward(
        hidden_states=tt_hidden,
        rope_tensors=rope_tensors,
        kvpe_cache=kvpe_cache,
        actual_start=0,  # the modules here are built chunked; one chunk spans the whole sequence
        index_kv_cache=index_kv_cache,
    )
    return ttnn.to_torch(
        out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=shard_dims, mesh_shape=mesh_device.shape)
    ).to(torch.bfloat16)


def _new_kvpe(
    config,
    mesh_device,
    mesh_shape,
    seq_len=SEQ_LEN,
    cache_format=MlaKvCacheFormat.BF16_RM,
):
    # Sparse attention reads both supported ROW_MAJOR cache formats natively. Keep BF16 as the default
    # for the broad cache-loading suite, while overlap qualification explicitly covers scaled FP8 too.
    return init_mla_kv_cache(
        cache_format=cache_format,
        hf_config=config,
        mesh_device=mesh_device,
        seq_len=seq_len,
        mesh_shape=mesh_shape,
        sp_axis=SP_AXIS,
        num_kvpe_cache_layers=1,
        tp_axis=TP_AXIS,  # KV dedup: the sparse path stripes the cache over SP*TP, its only layout
    )


def _new_index_kv(config, mesh_device, mesh_shape, seq_len=SEQ_LEN):
    # Caller-owned indexer key cache for the folded single-shot (block-cyclic) path. V3.2 uses
    # one test layer; GLM-5.3 compacts this cache to its full-indexer layers, so its batch must contain
    # every compact slot expected by update_padded_kv_cache.
    index_cache_layers = sum(kind == "full" for kind in getattr(config, "indexer_types", ())) or 1
    return init_kvpe_cache(
        kvpe_cache_head_dim=config.index_head_dim,
        mesh_device=mesh_device,
        seq_len=seq_len,
        mesh_shape=mesh_shape,
        sp_axis=SP_AXIS,
        num_kvpe_cache_layers=index_cache_layers,
        num_users=1,
        dtype=ttnn.bfloat8_b,
        tp_axis=TP_AXIS,  # KV dedup: matches the KVPE cache and what the write op will write
    )


def _build_mla(
    config,
    state_dict,
    mesh_device,
    weight_cache_path,
    *,
    seq_len=SEQ_LEN,
    is_chunked=True,
    active_seq_len=None,
    sparse_mla_overlap_profile=None,
    sparse_kv_cache_format=MlaKvCacheFormat.BF16_RM,
):
    return ttMLA(
        config,
        state_dict,
        mesh_device,
        layer_idx=0,
        seq_len=seq_len,
        sp_axis=SP_AXIS,
        tp_axis=TP_AXIS,
        weight_cache_path=weight_cache_path,
        sparse_mla_overlap_profile=sparse_mla_overlap_profile,
        sparse_kv_cache_format=sparse_kv_cache_format,
        is_chunked=is_chunked,
        active_seq_len=seq_len if active_seq_len is None else active_seq_len,
        # Single-shot folds onto block-cyclic: the sparse indexer/KVPE write goes through
        # update_padded_kv_cache (num_slots = cache_batch / layer_num). The test caches are 1 layer / 1 user,
        # so layer_num must be 1 (matches test_mla.py) or num_slots collapses to 0 and the write asserts.
        layer_num=1,
    )


def _overlap_integration_cases():
    worker_l1_size = ttnn._ttnn.device.DEFAULT_WORKER_L1_SIZE if is_blackhole() else WH_WORKER_L1_SIZE

    def fabric2d():
        return {
            "fabric_config": ttnn.FabricConfig.FABRIC_2D,
            "fabric_router_config": create_fabric_router_config(max_payload_size=get_max_payload_size()),
            "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
            "worker_l1_size": worker_l1_size,
        }

    return [
        pytest.param(
            (2, 2),
            fabric2d(),
            "qb2_rows1",
            11 * _SPARSE_MLA_OVERLAP_GATHER_ROWS,
            256,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 2), topology="mesh-2x2"),
            id="qb2_rows1-full-mesh-tp-sharded-2x2",
        ),
        pytest.param(
            (2, 4),
            fabric2d(),
            "loudbox_rows1",
            12 * _SPARSE_MLA_OVERLAP_GATHER_ROWS,
            512,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 4), topology="mesh-2x4"),
            id="loudbox_rows1-fabric2d-2x4",
        ),
        pytest.param(
            (8, 4),
            fabric2d(),
            "galaxy_rows1",
            12 * _SPARSE_MLA_OVERLAP_GATHER_ROWS,
            # 8*4*TILE_SIZE: the smallest seq_len whose per-chip SPxTP cache stripe holds whole tiles.
            1024,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="galaxy_rows1-fabric2d-8x4",
        ),
    ]


@pytest.mark.parametrize(
    "mesh_device,device_params,overlap_profile,expected_gather_cores,seq_len",
    _overlap_integration_cases(),
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("variant", ["glm_5_3"], indirect=True, ids=["glm_5_3"])
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (indexer / sparse SDPA) are Blackhole-only")
@pytest.mark.timeout(0)
def test_glm53_sparse_mla_overlap_matches_serial(
    mesh_device,
    device_params,
    overlap_profile,
    expected_gather_cores,
    seq_len,
    variant,
    config_only,
):
    """Each production/local manager runs the integrated GLM-5.3 path and preserves serial results.

    The same layer instance is used for both runs so this comparison isolates scheduling from weights.
    Fresh caller-owned KVPE/index caches keep the two forwards logically independent. The serial run
    also warms the shared full-grid stages; the overlap run must compile and execute the exact split-grid
    top-k and externally synchronized gather programs.
    """
    config = config_only
    config.max_seq_len = seq_len
    mesh_shape = list(mesh_device.shape)
    weights = random_mla_weights(config)
    rope_tensors = RotarySetup(config, mesh_device, sp_axis=SP_AXIS, is_balanced=False).get_rope_tensors_indexed(
        cache_seq_len_global=seq_len, chunk_size_global=seq_len
    )
    torch.manual_seed(42)
    hidden = torch.randn(1, seq_len, config.hidden_size, dtype=torch.bfloat16)

    mla = _build_mla(
        config,
        weights,
        mesh_device,
        weight_cache_path=None,
        seq_len=seq_len,
        sparse_mla_overlap_profile=overlap_profile,
    )
    resources = mla._sparse_mla_overlap
    assert resources is not None
    worker_grid = mesh_device.compute_with_storage_grid_size()
    assert resources.topk_core_grid.num_cores() == worker_grid.x * worker_grid.y - expected_gather_cores
    assert resources.gather_core_grid.num_cores() == expected_gather_cores

    try:
        # Temporarily select the compatibility schedule for the numerical reference; restoring the
        # resources exercises the production forward routing without constructing a second weight set.
        mla._sparse_mla_overlap = None
        serial = _forward(
            mla,
            mesh_device,
            rope_tensors,
            _new_kvpe(config, mesh_device, mesh_shape, seq_len),
            _new_index_kv(config, mesh_device, mesh_shape, seq_len),
            hidden,
        )
        mla._sparse_mla_overlap = resources
        overlapped_cold = _forward(
            mla,
            mesh_device,
            rope_tensors,
            _new_kvpe(config, mesh_device, mesh_shape, seq_len),
            _new_index_kv(config, mesh_device, mesh_shape, seq_len),
            hidden,
        )
        # Repeat with the exact split-grid hashes cached. This also proves that the caller-owned
        # semaphores return to a reusable state after the first collective completes.
        overlapped_warm = _forward(
            mla,
            mesh_device,
            rope_tensors,
            _new_kvpe(config, mesh_device, mesh_shape, seq_len),
            _new_index_kv(config, mesh_device, mesh_shape, seq_len),
            hidden,
        )
        ttnn.synchronize_device(mesh_device)
    finally:
        mla.release_sparse_mla_overlap_manager()

    for run, overlapped in (("cold", overlapped_cold), ("warm", overlapped_warm)):
        passed, pcc = comp_pcc(serial, overlapped, 0.999)
        logger.info(f"[glm_5_3/{overlap_profile}] sparse MLA serial vs {run} overlap PCC: {pcc}")
        assert passed, f"GLM-5.3 {run} overlapped sparse MLA diverged from serial scheduling: PCC={pcc}"


@pytest.mark.parametrize(
    "mesh_device,device_params,overlap_profile,expected_gather_cores,unused_single_seq_len",
    _overlap_integration_cases(),
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("variant", ["glm_5_3"], indirect=True, ids=["glm_5_3"])
@pytest.mark.parametrize(
    "cache_format",
    [MlaKvCacheFormat.BF16_RM, MlaKvCacheFormat.SCALED_FP8],
    ids=["kv_bf16", "kv_scaled_fp8"],
)
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (indexer / sparse SDPA) are Blackhole-only")
@pytest.mark.timeout(0)
def test_glm53_sparse_mla_overlap_growing_prefix_cache_and_lifetime(
    mesh_device,
    device_params,
    overlap_profile,
    expected_gather_cores,
    unused_single_seq_len,
    variant,
    cache_format,
    config_only,
):
    """Two growing chunks retain both outputs and reuse every split-grid/format program hash."""
    # KV dedup stripes both caches over SPxTP, so the per-chip chunk stripe must hold whole tiles:
    # chunk % (sp * tp * TILE_SIZE) == 0. That floor is 1024 on the 8x4 galaxy and 128/256 on the
    # smaller meshes, so derive it instead of hardcoding one mesh's number.
    sp, tp = int(mesh_device.shape[SP_AXIS]), int(mesh_device.shape[TP_AXIS])
    chunk = max(256, sp * tp * ttnn.TILE_SIZE)

    # We want 2 chunks as we are looping through sequence
    seq_len = 2 * chunk
    config = config_only
    config.max_seq_len = seq_len
    mesh_shape = list(mesh_device.shape)
    weights = random_mla_weights(config)
    rope_tensors = RotarySetup(config, mesh_device, sp_axis=SP_AXIS, is_balanced=False).get_rope_tensors_indexed(
        cache_seq_len_global=seq_len, chunk_size_global=chunk
    )
    torch.manual_seed(43)
    hidden = torch.randn(1, seq_len, config.hidden_size, dtype=torch.bfloat16)
    shard_dims = [None, None]
    shard_dims[TP_AXIS], shard_dims[SP_AXIS] = -1, -2
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=shard_dims, mesh_shape=mesh_device.shape)

    mla = _build_mla(
        config,
        weights,
        mesh_device,
        weight_cache_path=None,
        seq_len=seq_len,
        is_chunked=True,
        active_seq_len=chunk,
        sparse_mla_overlap_profile=overlap_profile,
        sparse_kv_cache_format=cache_format,
    )
    resources = mla._sparse_mla_overlap
    assert resources is not None
    worker_grid = mesh_device.compute_with_storage_grid_size()
    assert resources.topk_core_grid.num_cores() == worker_grid.x * worker_grid.y - expected_gather_cores
    assert resources.gather_core_grid.num_cores() == expected_gather_cores

    def run_chunks(overlap):
        mla._sparse_mla_overlap = resources if overlap else None
        kvpe_cache = _new_kvpe(config, mesh_device, mesh_shape, seq_len, cache_format)
        index_kv_cache = _new_index_kv(config, mesh_device, mesh_shape, seq_len)
        device_outputs = []
        for start in range(0, seq_len, chunk):
            tt_hidden = ttnn.from_torch(
                hidden[:, start : start + chunk].unsqueeze(0),
                device=mesh_device,
                dtype=ttnn.bfloat16,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
            )
            device_outputs.append(
                mla.forward(
                    tt_hidden,
                    rope_tensors,
                    kvpe_cache,
                    actual_start=start,
                    index_kv_cache=index_kv_cache,
                )
            )

        # Keep both results live until both overlap regions and their full-grid consumers finish.
        # Distinct buffers plus delayed readback catch accidental reuse of a prior chunk's output.
        ttnn.synchronize_device(mesh_device)
        per_chunk_addresses = [
            {tensor.buffer_address() for tensor in ttnn.get_device_tensors(output)} for output in device_outputs
        ]
        assert per_chunk_addresses[0].isdisjoint(per_chunk_addresses[1])
        return [ttnn.to_torch(output, mesh_composer=composer).to(torch.bfloat16) for output in device_outputs]

    try:
        serial = run_chunks(False)
        overlapped_cold = run_chunks(True)
        cached_entries = mesh_device.num_program_cache_entries()
        overlapped_warm = run_chunks(True)
        assert mesh_device.num_program_cache_entries() == cached_entries
    finally:
        mla._sparse_mla_overlap = resources
        mla.release_sparse_mla_overlap_manager()

    for run_name, actual_chunks in (("cold", overlapped_cold), ("warm", overlapped_warm)):
        for chunk_idx, (expected, actual) in enumerate(zip(serial, actual_chunks)):
            passed, pcc = comp_pcc(expected, actual, 0.999)
            logger.info(
                f"[glm_5_3/{cache_format.name}/{overlap_profile}] sparse MLA growing-prefix serial vs {run_name} "
                f"chunk {chunk_idx} PCC: {pcc}"
            )
            assert passed, f"GLM-5.3/{cache_format.name} {run_name} overlap chunk {chunk_idx} diverged: PCC={pcc}"


@pytest.mark.parametrize(
    "mesh_device, device_params, seq_len",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(
                worker_l1_size=ttnn._ttnn.device.DEFAULT_WORKER_L1_SIZE if is_blackhole() else WH_WORKER_L1_SIZE
            ),
            # 8*4*TILE_SIZE: the smallest seq_len whose per-chip SPxTP cache stripe holds whole tiles.
            1024,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("variant", ["glm_5_3"], indirect=True, ids=["glm_5_3"])
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (indexer / sparse SDPA) are Blackhole-only")
@pytest.mark.timeout(0)
def test_sparse_mla_cache_only_stays_sparse(mesh_device, device_params, seq_len, variant, config_only):
    """from-weights -> offline cache build -> cache-only construct: stays sparse, reproduces output,
    and the indexer cache is part of completeness. Also covers the completeness + failure-mode cases."""
    config = config_only
    config.max_seq_len = seq_len
    weights = random_mla_weights(config)  # device-vs-device round-trip: config-shaped weights suffice
    mesh_shape = list(mesh_device.shape)

    # Sparse always runs block-cyclic; these modules are built chunked with one full-seq chunk at offset 0,
    # so the rope tables are the indexed ones and the indexer key cache is caller-owned.
    rope_tensors = RotarySetup(config, mesh_device, sp_axis=SP_AXIS, is_balanced=False).get_rope_tensors_indexed(
        cache_seq_len_global=seq_len, chunk_size_global=seq_len
    )
    torch.manual_seed(42)
    hidden = torch.randn(1, seq_len, config.hidden_size, dtype=torch.bfloat16)

    # === from weights (no cache) ===
    mla_w = _build_mla(config, weights, mesh_device, weight_cache_path=None, seq_len=seq_len)
    assert mla_w._has_indexer, f"{variant.name}: from-weights construction must be sparse"
    out_weights = _forward(
        mla_w,
        mesh_device,
        rope_tensors,
        _new_kvpe(config, mesh_device, mesh_shape, seq_len),
        _new_index_kv(config, mesh_device, mesh_shape, seq_len),
        hidden,
    )

    # === offline cache build: dense + indexer tensorbins ===
    init_checker(CACHE_DIR)
    assert not ttMLA.check_cache_complete(CACHE_DIR, "layer_0.mla", has_indexer=True), "cache empty before build"
    ttMLA.build_ttnn_cache(weights, CACHE_DIR, mesh_device, config, 0, seq_len, SP_AXIS, TP_AXIS)
    init_checker(CACHE_DIR)
    assert ttMLA.check_cache_complete(CACHE_DIR, "layer_0.mla", has_indexer=True), "dense+indexer cache complete"

    # === cache-only construct: empty state dict, must stay sparse and bind TtIndexer ===
    mla_c = _build_mla(config, {}, mesh_device, weight_cache_path=CACHE_DIR, seq_len=seq_len)
    assert mla_c._has_indexer, f"{variant.name}: cache-only construction must stay sparse, not fall back to dense"
    assert type(mla_c._indexer).__name__ == "TtIndexer", "cache-only must bind TtIndexer, not NullIndexer"
    out_cache = _forward(
        mla_c,
        mesh_device,
        rope_tensors,
        _new_kvpe(config, mesh_device, mesh_shape, seq_len),
        _new_index_kv(config, mesh_device, mesh_shape, seq_len),
        hidden,
    )

    passed, pcc = comp_pcc(out_weights, out_cache, 0.999)
    logger.info(f"[{variant.name}] sparse cache-only vs from-weights PCC: {pcc}")
    assert passed, f"{variant.name}: cache-only output diverged from from-weights: PCC={pcc}"

    # === completeness: a missing indexer tensorbin fails the sparse check (but not the dense check) ===
    one = next(CACHE_DIR.glob("layer_0.mla.indexer_*.tensorbin"))
    one.unlink()
    init_checker(CACHE_DIR)
    assert ttMLA.check_cache_complete(CACHE_DIR, "layer_0.mla", has_indexer=False), "dense-only check still complete"
    assert not ttMLA.check_cache_complete(
        CACHE_DIR, "layer_0.mla", has_indexer=True
    ), "missing indexer tensorbin must fail the sparse completeness check"
    ttnn.synchronize_device(mesh_device)


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(
                worker_l1_size=ttnn._ttnn.device.DEFAULT_WORKER_L1_SIZE if is_blackhole() else WH_WORKER_L1_SIZE
            ),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("variant", ["glm_5_3"], indirect=True, ids=["glm_5_3"])
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (indexer / sparse SDPA) are Blackhole-only")
@pytest.mark.timeout(0)
def test_glm53_shared_layer_cache_skips_indexer(mesh_device, device_params, variant, config_only):
    """GLM-5.3 shared layer owns no indexer weights: the cache build skips the indexer tensorbins (no
    raise), completeness holds without them, and cache-only construction binds ReuseIndexer (sparse
    attention with reused top-k) — not TtIndexer, not NullIndexer."""
    config = config_only
    config.max_seq_len = SEQ_LEN
    shared_idx = next(i for i, t in enumerate(config.indexer_types) if t == "shared")
    prefix = f"layer_{shared_idx}.mla"

    # Shared-layer host weights: MLA present, indexer absent (as in the real checkpoint).
    shared_weights = {k: v for k, v in random_mla_weights(config).items() if not k.startswith("indexer")}

    # Build the cache: must NOT raise on the missing indexer, and must write the MLA tensorbins only.
    init_checker(CACHE_DIR)
    ttMLA.build_ttnn_cache(shared_weights, CACHE_DIR, mesh_device, config, shared_idx, SEQ_LEN, SP_AXIS, TP_AXIS)
    init_checker(CACHE_DIR)
    assert ttMLA.check_cache_complete(CACHE_DIR, prefix, has_indexer=False), "shared MLA cache should be complete"
    assert not list(CACHE_DIR.glob(f"{prefix}.indexer_*.tensorbin")), "shared layer must not write indexer tensorbins"

    # Cache-only construct at the shared layer: sparse attention, but a weight-less ReuseIndexer.
    mla_c = ttMLA(
        config,
        {},
        mesh_device,
        layer_idx=shared_idx,
        seq_len=SEQ_LEN,
        sp_axis=SP_AXIS,
        tp_axis=TP_AXIS,
        weight_cache_path=CACHE_DIR,
        is_chunked=True,  # sparse is always block-cyclic; construction must say so
        active_seq_len=SEQ_LEN,
    )
    assert mla_c._has_indexer and mla_c._indexer_reuse, f"{variant.name}: shared layer must be sparse + reuse"
    assert type(mla_c._indexer).__name__ == "ReuseIndexer", "shared layer must bind ReuseIndexer"
    logger.info(f"[{variant.name}] shared layer {shared_idx}: cache built without indexer, ReuseIndexer bound")
    ttnn.synchronize_device(mesh_device)


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (4, 2),
            {
                "fabric_config": ttnn.FabricConfig.FABRIC_2D,
                "worker_l1_size": ttnn._ttnn.device.DEFAULT_WORKER_L1_SIZE if is_blackhole() else WH_WORKER_L1_SIZE,
            },
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 2), topology="linear"),
            id="fabric2d-4x2",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("variant", ["glm_5_3"], indirect=True, ids=["glm_5_3"])
@pytest.mark.skipif(not is_blackhole(), reason="DSA ops (indexer / sparse SDPA) are Blackhole-only")
@pytest.mark.timeout(0)
def test_sparse_cache_only_without_cache_warns_stays_sparse(mesh_device, device_params, variant, config_only):
    """Sparse cache-only construction with no indexer cache must WARN (not raise — mirrors dense's
    lenient placeholder load) and stay sparse, never silently fall back to dense."""
    config = config_only
    config.max_seq_len = SEQ_LEN
    warnings = []
    sink = logger.add(lambda m: warnings.append(str(m)), level="WARNING")
    try:
        mla = _build_mla(config, {}, mesh_device, weight_cache_path=CACHE_DIR)  # empty (cleaned) dir
    finally:
        logger.remove(sink)
    assert mla._has_indexer, "must stay sparse (resolved from config), not fall back to dense"
    assert type(mla._indexer).__name__ == "TtIndexer", "must bind TtIndexer, never NullIndexer"
    assert any(
        "indexer has neither host weights nor a complete cache" in m for m in warnings
    ), f"expected a loud warning about the missing indexer weights/cache; got: {warnings}"


def test_sparse_kv_gather_rows_bound_the_buffer():
    """The gather buffer rows a layer reserves, in whole one-chunk slabs: the whole cache when it gathers whole
    prefixes, else its compact buffer, and for a full layer with the cutoff the prefixes below it too."""
    mla = object.__new__(ttMLA)
    mla.max_seq_len, mla.active_seq_len = 1064960, 5120
    mla._dispatch = None
    assert mla._sparse_kv_gather_rows() == 1064960
    mla._dispatch, mla._dispatch_geometry = object(), {"distinct_rows": 160 * 2048}
    mla._dispatch_own_layer = True  # a shared layer
    assert mla._sparse_kv_gather_rows() == 327680
    mla._dispatch_own_layer, mla._full_layers_from = False, None  # a full layer before a shared one, no cutoff
    assert mla._sparse_kv_gather_rows() == 1064960
    mla._full_layers_from = 168960  # GLM-5.3: the compact buffer bounds it
    assert mla._sparse_kv_gather_rows() == 327680
    mla._full_layers_from = 512000  # a chunk starting below the cutoff gathers up to its end
    assert mla._sparse_kv_gather_rows() == 517120
    mla._full_layers_from = 1062400  # past the last whole chunk: every row
    assert mla._sparse_kv_gather_rows() == 1064960


def test_sparse_kv_gather_reservations_take_the_most_rows(monkeypatch):
    """TT_CCL allocates the gather buffer at the most rows any layer reserved; a larger reservation after the allocation
    makes the next get allocate a larger buffer and keeps the outgrown one allocated (a trace may hold its address)."""
    ccl = object.__new__(TT_CCL)
    ccl.mesh_device = "mesh"
    ccl.mla_sparse_kv_gather_buffers, ccl.mla_sparse_kv_gather_rows = {}, {}
    ccl.mla_sparse_kv_gather_outgrown = []
    allocated = []

    def empty(shape, **_):
        allocated.append(shape[2])
        return f"rows {shape[2]}"

    monkeypatch.setattr(ttnn, "empty", empty)
    spec = dict(seq_len=1024, row_width=8, dtype="dtype", layout="layout")
    ccl.reserve_mla_sparse_kv_gather_rows(**spec, rows=256)
    ccl.reserve_mla_sparse_kv_gather_rows(**spec, rows=128)
    assert ccl.get_mla_sparse_kv_gather_buffer(**spec) == "rows 256"
    assert ccl.get_mla_sparse_kv_gather_buffer(**spec) == "rows 256" and allocated == [256]
    ccl.reserve_mla_sparse_kv_gather_rows(**spec, rows=1024)
    assert ccl.mla_sparse_kv_gather_outgrown == ["rows 256"]
    assert ccl.get_mla_sparse_kv_gather_buffer(**spec) == "rows 1024"
