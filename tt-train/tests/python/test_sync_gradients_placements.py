# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""What ``is_sharded_on_axis`` and ``synchronize_gradients`` read from TP, DDP and FSDP labels on ``[1, 2]`` meshes.

After one backward of a tiny model: every label has one placement per mesh axis, ``is_sharded_on_axis`` reports the
axes the module structure implies, and after ``synchronize_gradients`` each gradient reads Replicate on the reduced
axis, keeps its Shard elsewhere and holds the mean of the per-device gradients. The tests call the explicit-axes
overload, which runs the same loop as the ParallelismContext one without a context to set up per mesh.

The Llama tests check which gradients ``ttml.sync_gradients`` reduces, and over which axes, under TP, SP (each with
and without LoRA) and FSDP, and, with LoRA under TP and SP, that ``SFTTrainer`` clips them after the sync, by the norm
of the whole model.

Each mesh fixture is module-scoped and reopens the device, so each mesh has its own class, in fixture order. DP x TP
and HSDP on a ``[2, 2]`` are in test_sync_gradients_placements_2x2.py.
"""

from __future__ import annotations

import numpy as np
import pytest

import ttnn
import ttml
from ttml.modules import ColumnParallelLinear, LinearLayer, RowParallelLinear
from sync_gradients_placements_common import (
    COLUMN_LORA_A,
    DIM,
    FSDP_REPLICATED_NORMS,
    NATIVE,
    NORMS,
    ROW_LORA_B,
    TP_SHARDED_SUFFIXES,
    Model,
    _assert_mean_over_axis,
    _assert_per_axis_labels,
    _backward,
    _build_fsdp_model,
    _device,
    _input,
    _placements,
    _reduce_set,
    _shards,
    assert_sft_trainer_clips_by_whole_model_norm,
    assert_sync_reduces_exactly,
    is_sharded_on_axis,
    llama_backward,
    reductions_by_rule,
    tiny_llama,
)
from tp_block import TPBlock
from ttml.parallel import TPStrategy

pytestmark = [
    pytest.mark.requires_device,
    pytest.mark.timeout(1800),
    pytest.mark.usefixtures("strict_ccl_topology"),
]


# --- local mesh ------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ddp_mesh(fresh_device_mesh):
    """``[1, 2]`` with axes ``("tp", "dp")``: TP of size 1, the data-parallel axis on the two devices."""
    with fresh_device_mesh((1, 2), ("tp", "dp"), what="DDP placements tests") as mesh:
        yield mesh


# (strategy, LoRA, gradients summed over tp).
# Under TP, replicated parameters see the whole sequence, so their gradients are complete. The exception is the
# column-parallel lora_A, which sees only its rank's columns. Under SP, the norms and the row-parallel lora_B see only
# their rank's tokens.
LLAMA_TP_CASES = {
    "tp": (TPStrategy.TENSOR, False, []),
    "tp-lora": (TPStrategy.TENSOR, True, [COLUMN_LORA_A]),
    "sp": (TPStrategy.TENSOR_SEQUENCE, False, [NORMS]),
    "sp-lora": (TPStrategy.TENSOR_SEQUENCE, True, [NORMS, COLUMN_LORA_A, ROW_LORA_B]),
}

# (FSDP replicate= patterns, gradients averaged over fsdp).
# FSDP reduce-scatters the gradients of the parameters it shards, so the sync averages only the replicated ones.
LLAMA_FSDP_CASES = {
    "fsdp": ([], []),
    "fsdp-replicated-norms": (FSDP_REPLICATED_NORMS, [NORMS]),
}

# The clipping tests need a case where a clip before the sync would take another norm on some device, by more than
# 2 * CLIP_RTOL. With LoRA the summed gradients (lora_A, and lora_B under SP) move a device's norm by about 8-18%; the
# norms' partial gradients alone (sp) and the FSDP-replicated norms move it by under 0.1%, and tp and fsdp sum or
# average nothing.
CLIP_TP_CASES = ["tp-lora", "sp-lora"]


# --- TP on [1, 2] ("dp", "tp") ----------------------------------------------------------------------------------


class TestTP:
    def test_tp_params_read_sharded_on_tp_only(self, tp_mesh):
        tp, dp = tp_mesh.axis_index("tp"), tp_mesh.axis_index("dp")
        model = TPBlock(DIM)
        params = model.parameters()
        x = _input((1, 1, DIM, DIM))
        assert len(_placements(x.get_value(NATIVE))) == 2, "a tensor created without a mapper is labelled per axis"
        _backward(model, x)

        _assert_per_axis_labels(params, 2)
        for name, t in params.items():
            value = t.get_value(NATIVE)
            tp_sharded = name.endswith(TP_SHARDED_SUFFIXES)
            assert is_sharded_on_axis(value, tp) == tp_sharded, name
            assert not is_sharded_on_axis(value, dp), name
            # DDP (were it enabled on "dp") reduces every parameter; nothing is ever reduced along "tp".
            assert _reduce_set(value, (dp,)) == {dp}, name
            assert _reduce_set(value, (dp, tp)) == ({dp} if tp_sharded else {dp, tp}), name
            assert t.is_grad_initialized(), name
            assert len(_placements(t.get_grad())) == 2, f"{name}: gradient label is not per axis"

    def test_collapsed_shard_label_reads_as_shard_on_the_tp_axis(self, tp_mesh, expect_error):
        """Negative control. ``{2}, [Shard(2)]`` from the whole-mesh 1-D mapper reads as Shard on the tp axis (axis 1)
        and Replicate on the size-1 dp axis, so a TP-sharded parameter created this way is never reduced along a DDP
        axis with its own shard. A collapsed label that does not cover the mesh is refused, not guessed."""
        tp, dp = tp_mesh.axis_index("tp"), tp_mesh.axis_index("dp")
        collapsed = _input(
            (1, 1, DIM, DIM), ttml.core.distributed.shard_tensor_to_mesh_mapper(_device(), 2, None)
        ).get_value(NATIVE)
        assert len(_placements(collapsed)) == 1, "precondition: collapsed 1-D label"
        assert is_sharded_on_axis(collapsed, tp)
        assert not is_sharded_on_axis(collapsed, dp)

        forged = _input((1, 1, DIM, DIM)).get_value(NATIVE)
        coords = list(forged.tensor_topology().mesh_coords())
        forged.update_tensor_topology(ttnn.TensorTopology(ttnn.MeshShape([1]), [ttnn.PlacementShard(0)], coords[:1]))
        with expect_error(RuntimeError, "cannot read the tensor's placement per mesh axis"):
            is_sharded_on_axis(forged, tp)

    def test_a_host_tensor_has_no_label_to_read_or_write(self, tp_mesh, expect_error):
        host = _input((1, 1, DIM, DIM)).get_value(NATIVE).cpu()
        with expect_error(RuntimeError, "not allocated on a device mesh"):
            ttml.core.distributed.placements_per_axis(host)
        with expect_error(RuntimeError, "not allocated on a device mesh"):
            ttml.core.distributed.set_placements_per_axis(host, [ttnn.PlacementReplicate()] * 2)

    def test_constant_inits_are_labelled_per_axis(self, tp_mesh):
        """Eager ``ttml.init.ones / zeros / constant`` (norm weights, zero-init biases) replicate with one Replicate
        per mesh axis, like every other tensor created without a mapper. Negative control: they moved a host tensor to
        the mesh, which carries the collapsed ``{2}, [Replicate]``."""
        for name, init, value in (
            ("ones", ttml.init.ones(), 1.0),
            ("zeros", ttml.init.zeros(), 0.0),
            ("constant", ttml.init.constant(0.5), 0.5),
        ):
            t = init((1, 1, 1, DIM)).get_value(NATIVE)
            placements = _placements(t)
            assert len(placements) == 2, f"{name}: label {t.tensor_topology()} is not per axis"
            assert all(isinstance(p, ttnn.PlacementReplicate) for p in placements), f"{name}: {placements}"
            for device, shard in enumerate(_shards(t)):
                np.testing.assert_array_equal(
                    shard, np.full((1, 1, 1, DIM), value, dtype=shard.dtype), err_msg=f"{name}: device {device}"
                )

    @pytest.mark.parametrize("fill", [ttml.init.zeros_, ttml.init.normal_], ids=["zeros_", "normal_"])
    def test_in_place_inits_keep_a_sharded_weight_sharded(self, tp_mesh, fill):
        up = ColumnParallelLinear(DIM, DIM, has_bias=False)
        down = RowParallelLinear(DIM, DIM, has_bias=False)
        before = [str(p) for p in _placements(up.weight.tensor.get_value(NATIVE))]
        fill(up.weight)
        value = up.weight.tensor.get_value(NATIVE)
        assert [str(p) for p in _placements(value)] == before
        if fill is ttml.init.normal_:
            first, second = _shards(value)
            assert not np.array_equal(first, second), "both devices hold the same slice"
        ttml.ops.unary.mean(down(up(_input((1, 1, DIM, DIM))))).backward(False)
        ttml.autograd.AutoContext.get_instance().reset_graph()

    @pytest.mark.parametrize("composite", [False, True], ids=["fused", "composite"])
    def test_swiglu_refuses_dropout_on_a_row_parallel_w2(self, tp_mesh, expect_error, monkeypatch, composite):
        if composite:
            monkeypatch.setenv("TTML_SWIGLU_FORCE_COMPOSITE", "1")
        w1, w3 = (ColumnParallelLinear(DIM, 2 * DIM, has_bias=False) for _ in range(2))
        w2 = RowParallelLinear(2 * DIM, DIM, has_bias=False)
        x = _input((1, 1, 32, DIM))
        with expect_error(RuntimeError, "swiglu cannot apply dropout when w2 is sharded along its input features"):
            ttml.ops.swiglu.swiglu(x, w1.weight.tensor, w2.weight.tensor, w3.weight.tensor, 0.1)

    def test_synchronize_over_tp_leaves_the_tp_shards_alone(self, tp_mesh):
        """``synchronize_gradients(params, [tp])`` averages only the gradients of parameters replicated on tp; a
        TP-sharded gradient holds a different piece on each device and comes back bit for bit. Negative control:
        without the per-parameter filter, each TP shard was averaged with the other device's."""
        tp = tp_mesh.axis_index("tp")
        model = TPBlock(DIM)
        params = model.parameters()
        _backward(model, _input((1, 1, DIM, DIM)))
        before = {name: _shards(t.get_grad()) for name, t in params.items()}
        sharded = [name for name in params if name.endswith(TP_SHARDED_SUFFIXES)]
        assert sharded and any(
            not np.array_equal(*before[name]) for name in sharded
        ), "precondition: the TP shards differ, so averaging them would show"

        ttml.core.distributed.synchronize_gradients(params, [tp])

        for name, t in params.items():
            after = _shards(t.get_grad())
            if name in sharded:
                for device, (b, a) in enumerate(zip(before[name], after)):
                    np.testing.assert_array_equal(a, b, err_msg=f"{name}: device {device}'s piece was averaged on tp")
            else:
                _assert_mean_over_axis(before[name], after, tp_mesh.shape, tp, name)

    @pytest.mark.parametrize("case", list(LLAMA_TP_CASES))
    def test_sync_sums_exactly_the_partial_gradients(self, tp_mesh, case):
        """The sums follow the ``mark_partial`` marks, not the gradients' labels."""
        strategy, lora, summed = LLAMA_TP_CASES[case]
        model = tiny_llama(strategy, lora=lora)
        params = model.parameters()
        llama_backward(model, ())
        assert_sync_reduces_exactly(params, reductions_by_rule(params, [("tp", "sum", p) for p in summed]))

    @pytest.mark.parametrize("case", CLIP_TP_CASES)
    def test_sft_trainer_clips_by_the_whole_model_norm(self, tp_mesh, case):
        """LoRA's partial gradients (the column-parallel lora_A; under SP also the row-parallel lora_B and the norms)
        must be summed by the sync before the clip, or each device would take a different norm."""
        strategy, lora, _ = LLAMA_TP_CASES[case]
        assert_sft_trainer_clips_by_whole_model_norm(tiny_llama(strategy, lora=lora), ())


# --- FSDP on [1, 2] ("dp", "fsdp") ------------------------------------------------------------------------------


class TestFSDP:
    @pytest.mark.parametrize("init", ["eager", "lazy"])
    def test_fsdp_params_skip_the_fsdp_axis(self, fsdp_mesh, init):
        fsdp, dp = fsdp_mesh.axis_index("fsdp"), fsdp_mesh.axis_index("dp")
        model = _build_fsdp_model(init)
        params = model.parameters()
        _backward(model, _input((1, 1, DIM, DIM)))

        _assert_per_axis_labels(params, 2)
        assert any(ttml.fsdp.is_fsdp_managed(t) for t in params.values())
        assert not all(ttml.fsdp.is_fsdp_managed(t) for t in params.values())
        for name, t in params.items():
            value = t.get_value(NATIVE)
            managed = ttml.fsdp.is_fsdp_managed(t)
            assert is_sharded_on_axis(value, fsdp) == managed, name
            assert not is_sharded_on_axis(value, dp), name
            # HSDP reduces a managed parameter on "dp" only (its backward hook reduce-scattered "fsdp"), the
            # unmanaged head on both.
            assert _reduce_set(value, (dp, fsdp)) == ({dp} if managed else {dp, fsdp}), name
            # The reduce-scattered gradient of a managed parameter is labelled Shard on "fsdp" by the collective.
            assert is_sharded_on_axis(t.get_grad(), fsdp) == managed, name

    def test_forged_shard_label_drops_the_axis_from_the_reduce_set(self, fsdp_mesh):
        """Negative control: the reader trusts the label. Forging Shard on the fsdp axis of the replicated head flips
        its reduce set from {dp, fsdp} to {dp}."""
        fsdp, dp = fsdp_mesh.axis_index("fsdp"), fsdp_mesh.axis_index("dp")
        model = Model()
        head = model.parameters()["Model/head/weight"].get_value(NATIVE)
        assert _reduce_set(head, (dp, fsdp)) == {dp, fsdp}
        placements = _placements(head)
        placements[fsdp] = ttnn.PlacementShard(2)
        topology = head.tensor_topology()
        head.update_tensor_topology(
            ttnn.TensorTopology(topology.distribution_shape(), placements, list(topology.mesh_coords()))
        )
        assert _reduce_set(head, (dp, fsdp)) == {dp}

    def test_collapsed_shard_label_reads_as_sharded_on_the_fsdp_axis(self, fsdp_mesh, expect_error):
        """The whole-mesh 1-D mapper's collapsed ``{2}, [Shard(2)]`` reads per axis as ``is_sharded_on_axis`` reads it:
        Shard on the fsdp axis, Replicate on the size-1 dp axis. So ``fully_shard`` refuses it as already sharded on
        "fsdp", eager and lazy, as it refuses the N-D ``[Replicate, Shard(2)]``. Negative control: main read it as
        Replicate on the fsdp axis and sharded the parameter again."""
        from ttml import fsdp as fsdp_module
        from ttml.modules.parameter import replace_lazy_mapper

        mesh_shape = tuple(fsdp_mesh.shape)
        linear = LinearLayer(DIM, DIM, has_bias=False)
        weight = linear.weight.tensor.get_value(NATIVE)
        coords = list(weight.tensor_topology().mesh_coords())
        weight.update_tensor_topology(
            ttnn.TensorTopology(ttnn.MeshShape([len(coords)]), [ttnn.PlacementShard(2)], coords)
        )
        assert len(_placements(weight)) == 1, "precondition: collapsed 1-D label"
        reading = fsdp_module._param_placements(linear.weight)
        assert [isinstance(p, ttnn.PlacementShard) for p in reading] == [size > 1 for size in mesh_shape], reading
        with expect_error(RuntimeError, "already sharded on mesh axis 'fsdp'"):
            ttml.fsdp.fully_shard(linear)

        with ttml.lazy_init():
            lazy = LinearLayer(DIM, DIM, has_bias=False)
        replace_lazy_mapper(lazy.weight, ttml.core.distributed.shard_tensor_to_mesh_mapper(_device(), 2, None))
        with expect_error(RuntimeError, "already sharded on mesh axis"):
            ttml.fsdp.fully_shard(lazy)

    @pytest.mark.parametrize("case", list(LLAMA_FSDP_CASES))
    def test_sync_averages_exactly_the_replicated_gradients(self, fsdp_mesh, case):
        replicate, averaged = LLAMA_FSDP_CASES[case]
        model = tiny_llama(TPStrategy.NONE, fsdp_replicate=replicate)
        params = model.parameters()
        llama_backward(model, ("fsdp",))
        assert_sync_reduces_exactly(params, reductions_by_rule(params, [("fsdp", "mean", p) for p in averaged]))


# --- DDP on [1, 2] ("tp", "dp") ---------------------------------------------------------------------------------


class TestDDP:
    def test_grads_are_averaged_and_read_replicate_on_the_dp_axis(self, ddp_mesh):
        """Batch of two sharded along "dp": every device computes a different gradient. After the reduction every
        gradient holds the mean of the two and reads Replicate on both axes, with one placement per axis."""
        dp = ddp_mesh.axis_index("dp")
        model = Model()
        params = model.parameters()
        x = _input((2, 1, DIM, DIM), ddp_mesh.axis_mapper("dp", tdim=0))
        _backward(model, x)

        before = {name: _shards(t.get_grad()) for name, t in params.items()}
        for name, shards in before.items():
            if name.endswith("weight"):
                assert not np.array_equal(shards[0], shards[1]), f"{name}: precondition, the two devices agree"
        for name, t in params.items():
            assert _reduce_set(t.get_value(NATIVE), (dp,)) == {dp}, name

        ttml.core.distributed.synchronize_gradients(params, [dp])

        for name, t in params.items():
            grad = t.get_grad()
            assert len(_placements(grad)) == 2, name
            assert not is_sharded_on_axis(grad, dp), name
            assert not is_sharded_on_axis(grad, 1 - dp), name
            _assert_mean_over_axis(before[name], _shards(grad), ddp_mesh.shape, dp, name)

    def test_collapsed_grad_label_is_read_reduced_and_relabelled(self, ddp_mesh):
        """Negative control. A gradient labelled with the whole-mesh mapper's collapsed ``{2}, [Shard(0)]`` reads as
        Shard on the dp axis and comes back from the reduction averaged and Replicate everywhere. On this line mesh the
        all_reduce keeps the collapsed spelling, ``{2}, [Replicate]``, so the placement count is not checked."""
        dp = ddp_mesh.axis_index("dp")
        model = Model()
        params = model.parameters()
        _backward(model, _input((2, 1, DIM, DIM), ddp_mesh.axis_mapper("dp", tdim=0)))

        before = {}
        for name, t in params.items():
            grad = t.get_grad()
            before[name] = _shards(grad)
            coords = list(grad.tensor_topology().mesh_coords())
            grad.update_tensor_topology(
                ttnn.TensorTopology(ttnn.MeshShape([len(coords)]), [ttnn.PlacementShard(0)], coords)
            )
            assert len(_placements(t.get_grad())) == 1, "precondition: the gradient carries the collapsed label"
            assert is_sharded_on_axis(t.get_grad(), dp), name
            assert not is_sharded_on_axis(t.get_grad(), 1 - dp), name

        ttml.core.distributed.synchronize_gradients(params, [dp])

        for name, t in params.items():
            grad = t.get_grad()
            assert not is_sharded_on_axis(grad, dp), name
            assert not is_sharded_on_axis(grad, 1 - dp), name
            assert all(not isinstance(p, ttnn.PlacementShard) for p in _placements(grad)), name
            _assert_mean_over_axis(before[name], _shards(grad), ddp_mesh.shape, dp, name)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
