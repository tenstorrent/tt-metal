# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device-free checks of the resident AdaLN schedule tables (`MINIMAX_H3_ADALN_PRECOMPUTE`).

The device ops are replaced by torch stand-ins, so these check the row layout and bookkeeping: the rows a
forward selects from the resident tables are exactly the rows the block's own `_modulation_tables` returns
for that step, on #58676's layout (`slot * MODALITY_NUM + modality` rows, the norm weight folded into the
`1 + scale` rows), a new schedule's write leaves the other resident rows as they are, and the tables are
allocated only while no trace is live and never reallocated.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

import ttnn
from models.tt_dit.models.transformers.minimax_h3 import adaln_schedule_minimax_h3 as schedule_module
from models.tt_dit.models.transformers.minimax_h3 import transformer_minimax_h3 as tm
from models.tt_dit.models.transformers.minimax_h3.adaln_schedule_minimax_h3 import AdalnRowPlan, AdalnSchedule
from models.tt_dit.models.transformers.minimax_h3.transformer_block_minimax_h3 import (
    _SCALE_MLP,
    _SCALE_MSA,
    MODALITY_NUM,
    NUM_MODULATION_PARAMS,
)
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.pdd_minimax_h3 import PDD_HEADS
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_pdd import MiniMaxH3PDDPipeline
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.utils.tracing import Tracer

ROLES = ("video", "audio", "condition_video")
HIDDEN = 8
TEMB_DIM = 5


def _schedule(levels, endpoints=None, roles=ROLES):
    return AdalnSchedule(
        roles=roles,
        levels=tuple(torch.tensor(step, dtype=torch.float32) for step in levels),
        endpoints=None if endpoints is None else tuple(torch.tensor(e, dtype=torch.float32) for e in endpoints),
    )


class _FakeBlock:
    """A block whose `_modulation_tables` follows #58676's layout in torch: project `silu(temb)`, fold the
    modality axis into rows (`slot * MODALITY_NUM + modality`), split the six parameters, add 1 to the scale
    rows and fold the norm weight into them, round to bf16."""

    def __init__(self, generator):
        self.hidden_local = HIDDEN
        self.weight = torch.randn(MODALITY_NUM * NUM_MODULATION_PARAMS * HIDDEN, TEMB_DIM, generator=generator)
        self.norm_weight = {p: torch.rand(HIDDEN, generator=generator) + 0.5 for p in (_SCALE_MSA, _SCALE_MLP)}
        self.calls = 0

    def _compute_adaln_projection(self, temb):
        return temb  # `_modulation_tables` projects here

    def _modulation_tables(self, temb):
        self.calls += 1
        slots = temb.shape[2]
        # Row by row, so a slot's rows cannot depend on how many slots share the call (CPU GEMMs pick kernels by M).
        projected = torch.stack(
            [torch.nn.functional.silu(row) @ self.weight.T for row in temb.reshape(slots, TEMB_DIM)]
        )
        projected = projected.reshape(slots * MODALITY_NUM, NUM_MODULATION_PARAMS * HIDDEN)
        tables = []
        for p in range(NUM_MODULATION_PARAMS):
            table = projected[:, p * HIDDEN : (p + 1) * HIDDEN]
            if p in (_SCALE_MSA, _SCALE_MLP):
                table = (table + 1.0) * self.norm_weight[p]
            tables.append(table.to(torch.bfloat16).float())
        return tables

    def _gather_rows(self, table, selector):
        return selector @ table

    select_modulation_tables = tm.MiniMaxH3TransformerBlock.select_modulation_tables


def _torch_ttnn(monkeypatch):
    """Torch stand-ins for the ttnn calls the resident-table code makes."""
    copies = []

    def copy(src, dst):
        assert src.shape == dst.shape, (src.shape, dst.shape)
        dst.copy_(src)
        copies.append(dst.data_ptr())

    monkeypatch.setattr(ttnn, "zeros", lambda shape, **kwargs: torch.zeros(shape))
    monkeypatch.setattr(ttnn, "add", torch.add)
    monkeypatch.setattr(ttnn, "copy", copy)
    monkeypatch.setattr(ttnn, "deallocate", lambda t: None)
    return copies


def _fake_transformer(num_blocks=3, seed=0):
    generator = torch.Generator().manual_seed(seed)
    fake = SimpleNamespace(
        transformer_blocks=[_FakeBlock(generator) for _ in range(num_blocks)],
        mesh_device=None,
        _adaln_tables=None,
        embed=torch.randn(TEMB_DIM, generator=generator),
    )
    # temb per slot from its level (and endpoint): any deterministic per-row function stands in for the embedder.
    fake.time_embedding = lambda timestep, endpoint=None: (
        timestep.reshape(1, 1, -1, 1) * fake.embed + (0 if endpoint is None else 0.5 * endpoint.reshape(1, 1, -1, 1))
    )
    for name in ("allocate_adaln_tables", "write_adaln_tables"):
        method = getattr(tm.MiniMaxH3Transformer3DModel, name)
        setattr(fake, name, lambda *args, _m=method, **kwargs: _m(fake, *args, **kwargs))
    return fake


def _on_device_tables(transformer, block_index, levels, endpoints=None):
    """What the on-device path computes for one forward: the block projects that step's `temb`."""
    temb = transformer.time_embedding(levels, endpoints)
    return transformer.transformer_blocks[block_index]._modulation_tables(temb)


def _step_by_step_tables(transformer, block_index, plan):
    """The resident tables of `plan.segments` built a step at a time: every step's on-device rows at its place,
    zeros elsewhere."""
    tables = [torch.zeros(plan.capacity, HIDDEN) for _ in range(NUM_MODULATION_PARAMS)]
    for seg in plan.segments:
        for step in range(seg.schedule.num_steps):
            endpoints = None if seg.schedule.endpoints is None else seg.schedule.endpoints[step]
            row = seg.offset + step * seg.rows_per_step
            step_tables = _on_device_tables(transformer, block_index, seg.schedule.levels[step], endpoints)
            for p in range(NUM_MODULATION_PARAMS):
                tables[p][row : row + seg.rows_per_step] = step_tables[p]
    return tables


# ---------------------------------------------------------------------------- row plan


def test_schedule_equality_is_bitwise(expect_error):
    a = _schedule([[1.0, 0.5, 0.25], [0.5, 0.25, 0.25]])
    assert a.same_as(_schedule([[1.0, 0.5, 0.25], [0.5, 0.25, 0.25]]))
    nudged = torch.nextafter(torch.tensor(0.5), torch.tensor(1.0)).item()
    assert not a.same_as(_schedule([[1.0, 0.5, 0.25], [nudged, 0.25, 0.25]]))
    assert not a.same_as(_schedule([[1.0, 0.5, 0.25]]))
    assert not a.same_as(_schedule([[1.0, 0.5, 0.25], [0.5, 0.25, 0.25]], endpoints=[[0.5] * 3, [0.0] * 3]))
    with expect_error(ValueError, "expected"):
        _schedule([[1.0, 0.5]])
    with expect_error(ValueError, "endpoints"):
        _schedule([[1.0, 0.5, 0.25]], endpoints=[[0.5] * 3, [0.0] * 3])


def test_row_plan_takes_free_rows_then_evicts_the_least_recently_used(expect_error):
    plan = AdalnRowPlan(64, ROLES)
    warm = _schedule([[1.0, 1.0, 1.0], [0.5, 0.5, 0.5]])  # 18 rows
    serve = _schedule([[0.9, 0.8, 0.9]] * 4)  # 36 rows
    plan.segments = plan.placed(warm)
    plan.segments = plan.placed(serve)
    assert [(s.offset, s.rows) for s in plan.segments] == [(0, 18), (18, 36)]
    assert plan.find(serve).offset == 18 and plan.find(warm).offset == 0
    # 54 rows used, warm used last: a 3-step schedule (27) does not fit behind them and takes serve's rows.
    plan.segments = plan.placed(_schedule([[0.7, 0.7, 0.7]] * 3))
    assert [(s.offset, s.rows) for s in plan.segments] == [(0, 18), (18, 27)]
    # Free rows behind the resident schedules are taken without an eviction.
    plan.segments = plan.placed(_schedule([[0.6, 0.6, 0.6]]))
    assert [(s.offset, s.rows) for s in plan.segments] == [(0, 18), (18, 27), (45, 9)]
    # 5 steps (45 rows): evicting warm frees 18 rows, not enough; the 3-step one goes too and the gap in front fits.
    assert [(s.offset, s.rows) for s in plan.placed(_schedule([[0.3, 0.3, 0.3]] * 5))] == [(45, 9), (0, 45)]
    assert plan.placed(_schedule([[0.1, 0.1, 0.1]] * 8)) is None  # 72 rows > 64
    with expect_error(ValueError, "roles"):
        plan.placed(_schedule([[1.0, 1.0]], roles=("video", "audio")))


def test_selector_routes_each_slot_to_its_role_row(expect_error):
    plan = AdalnRowPlan(64, ROLES)
    plan.segments = plan.placed(_schedule([[1.0, 1.0, 1.0]]))
    plan.segments = plan.placed(_schedule([[0.9, 0.8, 0.9]] * 3))
    segment = plan.segments[1]
    selector = plan.selector(segment, 2, ("audio", "video"))
    assert selector.shape == (2 * MODALITY_NUM, 64)
    assert torch.equal(selector.sum(dim=1), torch.ones(2 * MODALITY_NUM))
    base = 9 + 2 * 9
    for modality in range(MODALITY_NUM):
        assert selector[0 * MODALITY_NUM + modality, base + 1 * MODALITY_NUM + modality] == 1  # audio
        assert selector[1 * MODALITY_NUM + modality, base + 0 * MODALITY_NUM + modality] == 1  # video
    with expect_error(ValueError, "outside"):
        plan.selector(segment, 3, ROLES)
    with expect_error(ValueError, "not in"):
        plan.selector(segment, 0, ("condition_audio",))


def test_capacity_env(monkeypatch, expect_error):
    monkeypatch.delenv(schedule_module.ADALN_PRECOMPUTE_ROWS_ENV, raising=False)
    assert schedule_module.adaln_capacity_rows() == schedule_module.DEFAULT_CAPACITY_ROWS
    for bad in ("0", "48", "-32"):
        monkeypatch.setenv(schedule_module.ADALN_PRECOMPUTE_ROWS_ENV, bad)
        with expect_error(ValueError, "multiple of 32"):
            schedule_module.adaln_capacity_rows()
    monkeypatch.setenv(schedule_module.ADALN_PRECOMPUTE_ENV, "0")
    assert not schedule_module.adaln_precompute_enabled()
    monkeypatch.delenv(schedule_module.ADALN_PRECOMPUTE_ENV)
    assert schedule_module.adaln_precompute_enabled()


# ---------------------------------------------------------------------------- resident tables


@pytest.mark.parametrize("two_time", [False, True], ids=["one_time", "two_time"])
def test_resident_tables_equal_the_on_device_tables(monkeypatch, two_time):
    """After every write the tables are bit-identical to the on-device rows of every resident step, zero elsewhere."""
    copies = _torch_ttnn(monkeypatch)
    transformer = _fake_transformer()
    plan = AdalnRowPlan(128, ROLES)
    transformer.allocate_adaln_tables(plan.capacity)
    allocated = [t.data_ptr() for tables in transformer._adaln_tables for t in tables]

    def schedule(num_steps, seed):
        levels = torch.rand(num_steps, len(ROLES), generator=torch.Generator().manual_seed(seed))
        return _schedule(levels.tolist(), (levels * 0.5).tolist() if two_time else None)

    warm, serve, eight, long, three, five = (schedule(n, seed) for seed, n in enumerate((2, 4, 8, 11, 3, 5)))
    writes = 0
    # warm, serve and eight fill 126 rows; long (99 rows, two writes) evicts all three; three fits behind long;
    # five evicts long and takes the gap in front. Rows of evicted schedules that are not written again become zero.
    for new, used, offsets in (
        (warm, (), [0]),
        (serve, (), [0, 18]),
        (eight, (warm,), [18, 0, 54]),
        (long, (), [0]),
        (three, (), [0, 99]),
        (five, (three,), [99, 0]),
    ):
        for seen in used:
            plan.find(seen)
        segments = plan.placed(new)
        assert [seg.offset for seg in segments] == offsets
        write_inputs = plan.write_inputs(segments)
        assert all(levels.shape == (schedule_module.WRITE_SLOTS,) for levels, _, _, _ in write_inputs)
        transformer.write_adaln_tables(write_inputs)
        plan.segments = segments
        writes += len(write_inputs)
        for b in range(len(transformer.transformer_blocks)):
            for p, expected in enumerate(_step_by_step_tables(transformer, b, plan)):
                assert torch.equal(transformer._adaln_tables[b][p], expected), (len(segments), b, p)
    # Written in place: the same buffers, every table copied into once per write.
    assert [t.data_ptr() for tables in transformer._adaln_tables for t in tables] == allocated
    assert writes == 7 and len(copies) == writes * len(allocated)

    # A request with fewer slots selects its own roles' rows.
    slot_roles = ("audio", "video")
    index = [ROLES.index(role) for role in slot_roles]
    selector = plan.selector(plan.find(five), 4, slot_roles)
    for b, block in enumerate(transformer.transformer_blocks):
        selected = block.select_modulation_tables(selector, transformer._adaln_tables[b])
        endpoints = None if five.endpoints is None else five.endpoints[4][index]
        expected = _on_device_tables(transformer, b, five.levels[4][index], endpoints)
        for p in range(NUM_MODULATION_PARAMS):
            assert torch.equal(selected[p], expected[p]), (b, p)


def test_tables_refuse_misuse(monkeypatch, expect_error):
    _torch_ttnn(monkeypatch)
    transformer = _fake_transformer()
    with expect_error(RuntimeError, "allocate_adaln_tables"):
        transformer.write_adaln_tables([(torch.ones(3), None, torch.zeros(32, 96), torch.zeros(32, 32))])
    transformer.allocate_adaln_tables(32)
    with expect_error(RuntimeError, "already allocated"):
        transformer.allocate_adaln_tables(32)
    with expect_error(ValueError, "at least one write"):
        transformer.write_adaln_tables([])


# ---------------------------------------------------------------------------- pipeline


def _fake_pipeline(monkeypatch, *, coresident=True, enabled=True):
    monkeypatch.setattr(pm, "from_torch", lambda x, **kwargs: x)
    mesh = SimpleNamespace(id=lambda: 7)
    logs = []
    fake = SimpleNamespace(
        coresident=coresident,
        mesh_device=mesh,
        adaln_slot_roles=ROLES,
        _adaln_precompute=enabled,
        _adaln_plan=None,
        _adaln_plan_owner=None,
        _adaln_t_table=None,
        _host_time_states=None,
        _log=logs.append,
        _host_log=logs.append,
    )
    fake._timestep_inputs = lambda levels: pm.MiniMaxH3Pipeline._timestep_inputs(fake, levels)
    return fake, logs


class _CountingTransformer:
    def __init__(self):
        self.allocated = []
        self.writes = []
        self._allocated = False

    @property
    def adaln_tables_allocated(self):
        return self._allocated

    def allocate_adaln_tables(self, capacity):
        self.allocated.append(capacity)
        self._allocated = True

    def write_adaln_tables(self, writes):
        self.writes.append(len(writes))
        self.slots = [timestep.shape[2] for timestep, _, _, _ in writes]
        self.placed = [
            row for _, _, placement, _ in writes for row in placement.any(dim=1).nonzero().flatten().tolist()
        ]
        self.kept = writes[0][3].diagonal().nonzero().flatten().tolist()


def _levels(rows, endpoints=False):
    return [
        (torch.tensor(r, dtype=torch.float32), torch.tensor(r, dtype=torch.float32) * 0.5 if endpoints else None)
        for r in rows
    ]


def test_pipeline_allocates_once_and_writes_only_a_new_schedule(monkeypatch):
    monkeypatch.setattr(Tracer, "_traces_live", {})
    fake, _ = _fake_pipeline(monkeypatch)
    transformer = _CountingTransformer()
    warm, serve = _levels([[1.0] * 3, [0.5] * 3]), _levels([[0.9] * 3] * 4)

    first = pm.MiniMaxH3Pipeline._adaln_segment(fake, transformer, ROLES, warm)
    assert transformer.allocated == [schedule_module.DEFAULT_CAPACITY_ROWS] and transformer.writes == [1]
    # Warmup's captures are live from here on: a new schedule is written in place, never reallocated.
    monkeypatch.setattr(Tracer, "_traces_live", {7: 2})
    second = pm.MiniMaxH3Pipeline._adaln_segment(fake, transformer, ROLES, serve)
    assert transformer.allocated == [schedule_module.DEFAULT_CAPACITY_ROWS] and transformer.writes == [1, 1]
    assert (first.offset, second.offset) == (0, 18)
    # The write keeps the warm schedule's rows and places only the new steps, behind them, in one tile row of slots.
    assert transformer.kept == list(range(18)) and transformer.placed == list(range(18, 54))
    assert transformer.slots == [schedule_module.WRITE_SLOTS]
    # A repeated schedule reuses its rows without a write.
    assert pm.MiniMaxH3Pipeline._adaln_segment(fake, transformer, ROLES, serve) == second
    assert pm.MiniMaxH3Pipeline._adaln_segment(fake, transformer, ROLES, warm) == first
    assert transformer.writes == [1, 1]


def test_pipeline_stays_on_device_when_tables_cannot_be_used(monkeypatch):
    serve = _levels([[0.9] * 3] * 4)
    for kwargs in ({"enabled": False}, {"coresident": False}):
        monkeypatch.setattr(Tracer, "_traces_live", {})
        fake, _ = _fake_pipeline(monkeypatch, **kwargs)
        transformer = _CountingTransformer()
        assert pm.MiniMaxH3Pipeline._adaln_segment(fake, transformer, ROLES, serve) is None
        assert transformer.allocated == []

    # A trace already live before the first allocation: never allocate, and stop trying.
    monkeypatch.setattr(Tracer, "_traces_live", {7: 1})
    fake, logs = _fake_pipeline(monkeypatch)
    transformer = _CountingTransformer()
    assert pm.MiniMaxH3Pipeline._adaln_segment(fake, transformer, ROLES, serve) is None
    assert transformer.allocated == [] and fake._adaln_precompute is False and "trace is already live" in logs[0]

    # A schedule larger than the tables.
    monkeypatch.setattr(Tracer, "_traces_live", {})
    monkeypatch.setenv(schedule_module.ADALN_PRECOMPUTE_ROWS_ENV, "32")
    fake, logs = _fake_pipeline(monkeypatch)
    transformer = _CountingTransformer()
    assert pm.MiniMaxH3Pipeline._adaln_segment(fake, transformer, ROLES, _levels([[0.9] * 3] * 4)) is None
    assert transformer.writes == [] and "more rows" in logs[-1]


def test_pipeline_routes_a_slot_subset_onto_the_full_roles(monkeypatch):
    monkeypatch.setattr(Tracer, "_traces_live", {})
    fake, _ = _fake_pipeline(monkeypatch)
    transformer = _CountingTransformer()
    full = pm.MiniMaxH3Pipeline._adaln_segment(fake, transformer, ROLES, _levels([[0.9, 0.8, 0.7]], endpoints=True))
    subset = pm.MiniMaxH3Pipeline._adaln_segment(
        fake, transformer, ("audio", "condition_video", "video"), _levels([[0.8, 0.7, 0.9]], endpoints=True)
    )
    assert subset == full and transformer.writes == [1]
    # A request without levels for every pinned role stays on device.
    assert pm.MiniMaxH3Pipeline._adaln_segment(fake, transformer, ("video", "audio"), _levels([[0.9, 0.8]])) is None


def _time_embedder_state(generator):
    shapes = {
        "linear_1.weight": (48, 16),
        "linear_1.bias": (48,),
        "linear_2.weight": (24, 48),
        "linear_2.bias": (24,),
    }
    return {key: torch.randn(shape, generator=generator) for key, shape in shapes.items()}


def test_host_time_embedding_is_the_references():
    """diffusers' sinusoidal projection (cos first, no frequency shift), then the two linears around a silu."""
    from diffusers.models.embeddings import get_timestep_embedding

    state = _time_embedder_state(torch.Generator().manual_seed(0))
    timestep = torch.tensor([0.0, 0.3, 1.0])
    proj = get_timestep_embedding(timestep, 16, flip_sin_to_cos=True, downscale_freq_shift=0)
    hidden = torch.nn.functional.silu(
        torch.nn.functional.linear(proj, state["linear_1.weight"], state["linear_1.bias"])
    )
    expected = torch.nn.functional.linear(hidden, state["linear_2.weight"], state["linear_2.bias"])
    torch.testing.assert_close(tm.host_time_embedding(state, timestep), expected, rtol=1e-5, atol=1e-5)


def test_timestep_inputs_fold_the_endpoint_embedding_in_at_the_gate(monkeypatch):
    generator = torch.Generator().manual_seed(0)
    fake, _ = _fake_pipeline(monkeypatch)
    states = fake._host_time_states = {
        name: _time_embedder_state(generator) for name in ("time_embedder", "endpoint_time_embedder")
    }
    fake._transformer = SimpleNamespace(two_time=SimpleNamespace(gate=0.25))
    t, r = torch.tensor([[0.0, 0.3, 1.0]]), torch.tensor([[0.2, 0.5, 1.0]])
    emb_t = tm.host_time_embedding(states["time_embedder"], t)
    emb_r = tm.host_time_embedding(states["endpoint_time_embedder"], r)

    value, endpoint = fake._timestep_inputs((t, r))
    assert endpoint is None and value.shape == (1, 1, 3, 24)
    torch.testing.assert_close(value[0, 0], emb_t + 0.25 * (emb_r - emb_t))


def test_a_turbo_adapters_time_embedder_edits_reach_the_host_state(tmp_path):
    """The host state is the device's merged `time_embedder`: the checkpoint plus the adapter's edits to it."""
    generator = torch.Generator().manual_seed(0)
    base = _time_embedder_state(generator)
    (tmp_path / "transformer").mkdir()
    save_file(
        {f"time_embedder.{key}": value for key, value in base.items()},
        str(tmp_path / "transformer" / "diffusion_pytorch_model.safetensors"),
    )
    diff, diff_b = torch.randn(48, 16, generator=generator), torch.randn(48, generator=generator)
    lora_a, lora_b = torch.randn(4, 48, generator=generator), torch.randn(24, 4, generator=generator)
    adapter = {
        "time_embedder.linear_1.diff": diff,
        "time_embedder.linear_1.diff_b": diff_b,
        "time_embedder.linear_2.lora_A.weight": lora_a,
        "time_embedder.linear_2.lora_B.weight": lora_b,
    }
    save_file(adapter, str(tmp_path / "adapter.safetensors"))
    pipeline = object.__new__(MiniMaxH3TurboPipeline)
    pipeline.lora_path, pipeline.lora_strength = tmp_path / "adapter.safetensors", 0.5
    pipeline.hyperflow = pipeline.vsa_config = pipeline.transformer_file = None
    pipeline.weights_dir, pipeline.transformer_subfolder, pipeline.dit_fsdp = tmp_path, "transformer", False

    host = pipeline._time_embedder_state()
    torch.testing.assert_close(host["linear_1.weight"], base["linear_1.weight"] + diff)
    torch.testing.assert_close(host["linear_1.bias"], base["linear_1.bias"] + diff_b)
    torch.testing.assert_close(host["linear_2.weight"], base["linear_2.weight"] + 0.5 * lora_b @ lora_a)
    device = pipeline._read_transformer_state()
    assert {f"time_embedder.{key}" for key in host} == set(device)
    for key, value in host.items():
        assert torch.equal(value, device[f"time_embedder.{key}"]), key


def test_a_pdd_students_small_reads_come_from_its_export(tmp_path):
    """A PDD student's transformer lives in its export, and `weights_dir` may hold no transformer at all."""
    generator = torch.Generator().manual_seed(0)
    tensors = {f"time_embedder.{key}": value for key, value in _time_embedder_state(generator).items()}
    for head in PDD_HEADS.values():
        tensors |= {f"{head}.weight": torch.randn(6, 8, generator=generator), f"{head}.bias": torch.randn(6)}
    shard = "diffusion_pytorch_model-00001-of-00001.safetensors"
    (tmp_path / "export").mkdir()
    save_file(tensors, str(tmp_path / "export" / shard))
    index = tmp_path / "export" / "diffusion_pytorch_model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": dict.fromkeys(tensors, shard)}))
    pipeline = object.__new__(MiniMaxH3PDDPipeline)
    pipeline.weights_dir, pipeline.transformer_subfolder = tmp_path / "base", "transformer_ref"
    pipeline._pdd_transformer_dir = tmp_path / "export"

    read = {f"time_embedder.{key}": value for key, value in pipeline._time_embedder_state().items()}
    read |= pipeline._read_widened_heads()
    assert set(read) == set(tensors)
    for key, value in tensors.items():
        assert torch.equal(read[key], value), key


def test_a_live_swap_keeps_the_host_time_state_in_step_with_the_device(tmp_path, monkeypatch):
    """Serving rewrites the adapter fields, the class and the transformer file of a live pipeline, with no `__init__`."""
    monkeypatch.delenv(pm.HOST_TEMB_ENV, raising=False)
    generator = torch.Generator().manual_seed(0)
    base = _time_embedder_state(generator)
    (tmp_path / "transformer").mkdir()
    save_file(
        {f"time_embedder.{key}": value for key, value in base.items()},
        str(tmp_path / "transformer" / "diffusion_pytorch_model.safetensors"),
    )
    edits = {
        "linear_1.diff": torch.randn(48, 16, generator=generator),
        "linear_2.lora_A.weight": torch.randn(4, 48, generator=generator),
        "linear_2.lora_B.weight": torch.randn(24, 4, generator=generator),
    }
    save_file({f"time_embedder.{key}": value for key, value in edits.items()}, str(tmp_path / "bundle.safetensors"))
    pipeline = object.__new__(pm.MiniMaxH3Pipeline)
    pipeline.weights_dir, pipeline.transformer_subfolder, pipeline.dit_fsdp = tmp_path, "transformer", False
    pipeline._buckets, pipeline._request_state, pipeline.coresident = {}, SimpleNamespace(shape_key=None), True
    pipeline._adaln_plan = SimpleNamespace(segments=["rows from the base time embedder"])
    pipeline._transformer = SimpleNamespace(host_temb=False, two_time=None, is_loaded=lambda: True)
    pipeline.residency = SimpleNamespace(load=lambda model: None)
    assert pipeline._prepare_transformer().host_temb
    assert pipeline._adaln_plan.segments == [], "the first rows were written before the host path came on"

    # -> HyperFlow, as `h3_swap` leaves it: the class, the adapter fields, the fused states and the gate.
    pipeline.__class__ = MiniMaxH3TurboPipeline
    fused = {"time_embedder": base, "endpoint_time_embedder": _time_embedder_state(generator)}
    pipeline.lora_path, pipeline.lora_strength, pipeline._lora_digest = (
        tmp_path / "hyperflow.safetensors",
        1.0,
        "e" * 64,
    )
    pipeline.hyperflow, pipeline.vsa_config = SimpleNamespace(gate=0.5), None
    pipeline._time_embedder_states = fused
    pipeline._transformer.two_time = SimpleNamespace(gate=0.5, embedder=object())
    pipeline._adaln_plan.segments = ["rows from the base time embedder"]
    assert pipeline._prepare_transformer().host_temb
    timestep, endpoint = torch.tensor([[500.0], [250.0]]), torch.tensor([[250.0], [0.0]])
    temb, _ = pipeline._timestep_inputs((timestep, endpoint))
    near = tm.host_time_embedding(fused["time_embedder"], timestep)
    far = tm.host_time_embedding(fused["endpoint_time_embedder"], endpoint)
    assert torch.equal(temb[0, 0], near + 0.5 * (far - near))
    assert pipeline._adaln_plan.segments == []

    # -> an adapter that edits the time embedder (the FastH3 bundle does).
    pipeline.lora_path, pipeline._lora_digest = tmp_path / "bundle.safetensors", "d" * 64
    pipeline.hyperflow = pipeline._time_embedder_states = pipeline._transformer.two_time = None
    pipeline._prepare_transformer()
    device = pipeline._read_transformer_state()
    for key, value in pipeline._host_time_states["time_embedder"].items():
        assert torch.equal(value, device[f"time_embedder.{key}"]), key
    assert not torch.equal(device["time_embedder.linear_1.weight"], base["linear_1.weight"])

    # -> a single transformer file: its AdaLN curve stands in for the time embedder.
    pipeline.transformer_file = tmp_path / "pruned.safetensors"
    assert not pipeline._prepare_transformer().host_temb and pipeline._host_time_states is None
