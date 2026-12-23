# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Host-only check that Flux3KleinAttention.forward hands the ring SDPA its heads-in-row switches. No device: every ttnn
call of the forward is recorded instead of run.

On SP8 x TP4, SP4 x TP2 and SP2 x TP2 the ring SDPA must get output_concat_heads / v_heads_in_row = True with V in the
QKV layout, and the output takes a reshape instead of concatenate_heads. Any other split, and the run-time-length SDPA
on a heads-in-row split, keep both off, the V head split and concatenate_heads. The switches change only layouts (the
images are identical), so a merge that drops them shows up nowhere else.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ....blocks import attention_opt
from ....models.transformers.flux3_klein.transformer_block_flux3_klein import HEADS_IN_ROW_SPLITS, Flux3KleinAttention

HEADS, HEAD_DIM, ROWS = 6, 128, 256


class _Tensor:
    def __init__(self, *shape: int) -> None:
        self.shape = self.padded_shape = shape


@pytest.fixture
def calls(monkeypatch):
    calls = {}

    def record(name, result):
        def op(*args, **kwargs):
            calls[name] = (args, kwargs)
            return result(*args, **kwargs)

        return op

    ttnn = attention_opt.ttnn
    for owner, name, result in (
        (ttnn, "unsqueeze", lambda x, dim: _Tensor(1, *x.shape)),
        (ttnn, "reshape", lambda x, shape: _Tensor(*shape)),
        (
            ttnn.experimental,
            "nlp_create_qkv_heads",
            lambda x, **kw: (_Tensor(1, HEADS, x.shape[2], HEAD_DIM), None, None),
        ),
        (
            ttnn.transformer,
            "ring_joint_scaled_dot_product_attention",
            lambda *a, **kw: (
                _Tensor(1, 1, ROWS, HEADS * HEAD_DIM)
                if kw["output_concat_heads"]
                else _Tensor(1, HEADS, ROWS, HEAD_DIM),
                None,
                None,
            ),
        ),
        (ttnn.transformer, "concatenate_heads", lambda x, **kw: _Tensor(1, x.shape[2], HEADS * HEAD_DIM)),
    ):
        monkeypatch.setattr(owner, name, record(name, result))
    return calls


def _forward(sp: int, tp: int, *, row_capacity: int | None = None):
    attention = Flux3KleinAttention.__new__(Flux3KleinAttention)
    for name, value in {
        "parallel_config": SimpleNamespace(
            sequence_parallel=SimpleNamespace(factor=sp, mesh_axis=1),
            tensor_parallel=SimpleNamespace(factor=tp, mesh_axis=0),
        ),
        "shard_prompt": True,
        "row_capacity": row_capacity,
        "n_local_heads": HEADS,
        "trans_mat": None,
        "per_head_norm": False,
        "norm_q": lambda x, **kw: _Tensor(1, HEADS, x.shape[2], HEAD_DIM),
        "norm_k": lambda x, **kw: _Tensor(1, HEADS, x.shape[2], HEAD_DIM),
        "dummy_joint_input": _Tensor(1, HEADS, 0, HEAD_DIM),
        "add_qkv_proj": None,
        "ccl_manager": SimpleNamespace(
            get_ag_ping_pong_buffer=lambda *a: None,
            get_ag_ping_pong_semaphore=lambda axis: None,
            num_links=2,
            get_topology=lambda axis: None,
            ccl_sub_device_id=None,
        ),
        "get_ring_sdpa_program_config": lambda length: None,
        "get_ring_sdpa_core_grid": lambda length: (12, 9),
        "sdpa_compute_kernel_config": None,
        "mesh_device": None,
        "to_out": None,
        "_ring_sdpa_dynamic": lambda q, k, v, **kw: (dynamic_v.append(v), _Tensor(1, HEADS, ROWS, HEAD_DIM))[1],
    }.items():
        object.__setattr__(attention, name, value)
    dynamic_v = []
    rope = (_Tensor(1, 1, ROWS, HEAD_DIM), _Tensor(1, 1, ROWS, HEAD_DIM))
    attention.forward(
        sequence_1=_Tensor(1, ROWS, HEADS * HEAD_DIM),
        sequence_1_length=ROWS * sp,
        sequence_1_rope=rope,
        total_sequence_length=object(),
        precomputed_qkv_flat=(_Tensor(1, ROWS, HEADS * HEAD_DIM),) * 3,
    )
    return dynamic_v


def test_heads_in_row_splits_are_the_served_ones():
    assert HEADS_IN_ROW_SPLITS == {(8, 4), (4, 2), (2, 2)}


@pytest.mark.parametrize("sp, tp", [(8, 4), (4, 2), (2, 2), (2, 4)])
def test_ring_sdpa_gets_the_switches(calls, sp, tp):
    in_row = (sp, tp) in HEADS_IN_ROW_SPLITS
    _forward(sp, tp)
    (_, _, v, *_), kwargs = calls["ring_joint_scaled_dot_product_attention"]
    assert kwargs["output_concat_heads"] is in_row
    assert kwargs["v_heads_in_row"] is in_row
    assert v.shape == ((1, 1, ROWS, HEADS * HEAD_DIM) if in_row else (1, HEADS, ROWS, HEAD_DIM))
    assert ("nlp_create_qkv_heads" in calls) is not in_row
    assert ("reshape" in calls) is in_row
    assert ("concatenate_heads" in calls) is not in_row


def test_runtime_length_sdpa_keeps_the_head_split(calls):
    (v,) = _forward(8, 4, row_capacity=ROWS)
    assert "ring_joint_scaled_dot_product_attention" not in calls
    assert v.shape == (1, HEADS, ROWS, HEAD_DIM)
    assert "concatenate_heads" in calls
