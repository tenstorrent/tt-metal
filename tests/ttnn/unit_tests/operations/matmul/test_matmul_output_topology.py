# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mesh-topology labels of ttnn.matmul and ttnn.linear outputs.

a's M dim and b's N dim become the output's last two dims, but transpose_a / transpose_b store them on the other side
of K in the operand. A Shard on a transposed operand's M or N follows it to the output dim it becomes, and a Shard
counted from the front of an operand of lower rank than the output to the output dim it lines up with, so the output
gathered along the dim its label names is the product of the gathered operands. A Shard keeps its spelling (a negative
dim stays negative).

Operands split on the contracted dim K leave each device a partial sum, which no placement describes yet (#62347). The
mesh axis that splits K gets a placeholder, a's Shard as a spells it (what the default label gives it), and every other
axis gets the operands' Shards renumbered to the output dims they become, even when the placeholder names the same dim:
the collectives that finish the sum overwrite the placeholder. The composed results on 2-D meshes are checked in
tests/nightly/t3000/ccl/test_matmul_contracted_split_labels.py.

Otherwise (no transpose flag and no K split, or a preallocated output of another shape than the operands give) the
output keeps the default label, the union of the operands' labels.

The wrapper's own rank-changing reshapes (a rank-1 b, operand batch ranks aligned against a batched b) renumber the
labels they copy. With a bias that broadcasts the product to a higher rank or that the wrapper adds after the matmul,
each mesh axis takes the bias's Shard, else the product's renumbered, so neither a Shard only the bias has nor the K
placeholder is lost.

The 1x2 mesh's first axis has one device: a Shard on it leaves every device the whole dim, but the label still names
it, which is how these tests put a label on each of two mesh axes.
"""

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc

pytestmark = pytest.mark.parametrize("mesh_device", [(1, 2)], indirect=True)

S, K, N = 64, 64, 128  # rows, contracted dim, columns
REPLICATE = "PlacementReplicate()"


def SHARD(dim):
    return f"PlacementShard({dim})"


def _put(tensor, mesh_device, placement, nd=True, first_axis=None):
    """`tensor` on the 1x2 mesh, labelled [first_axis or Replicate, placement] (one placement per mesh axis) or, with
    nd=False, with the collapsed 1-D label ShardTensorToMesh / ReplicateTensorToMesh give."""
    if nd:
        first_axis = first_axis or ttnn.PlacementReplicate()
        mapper = ttnn.create_mesh_mapper(mesh_device, ttnn.MeshMapperConfig([first_axis, placement]))
    elif isinstance(placement, ttnn.PlacementShard):
        mapper = ttnn.ShardTensorToMesh(mesh_device, dim=placement.dim)
    else:
        mapper = ttnn.ReplicateTensorToMesh(mesh_device)
    return ttnn.from_torch(tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=mapper)


def _replicated(tensor, mesh_device, nd=True):
    return _put(tensor, mesh_device, ttnn.PlacementReplicate(), nd)


def _sharded(tensor, mesh_device, dim, nd=True, first_axis=None):
    return _put(tensor, mesh_device, ttnn.PlacementShard(dim), nd, first_axis)


def _placements(tensor):
    return [repr(placement) for placement in tensor.tensor_topology().placements()]


def _device_tensors(tensor):
    return [ttnn.to_torch(device_tensor) for device_tensor in ttnn.get_device_tensors(tensor)]


def _gathered(tensor):
    """The tensor a 1xN mesh tensor's label describes: its device tensors concatenated along the dim its last mesh
    axis, the one with N devices, is split on."""
    pieces = _device_tensors(tensor)
    placement = tensor.tensor_topology().placements()[-1]
    if not isinstance(placement, ttnn.PlacementShard):
        return pieces[0]
    return torch.cat(pieces, dim=placement.dim)


def _summed(tensor):
    """The product a tensor of partial sums along the 1xN mesh's second axis stands for."""
    return sum(_device_tensors(tensor))


# ---------------------------------------------------------------------------------------------------------------------
# Transposed and lower-rank operands
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("nd", [True, False], ids=["nd", "collapsed"])
def test_transposed_weight_split_on_out(mesh_device, nd):
    """A [out, in] weight, as torch.nn.Linear stores it, split on out: with transpose_b each device computes its slice
    of the output's columns."""
    x, w = torch.randn(1, 1, S, K), torch.randn(1, 1, N, K)

    out = ttnn.linear(_replicated(x, mesh_device, nd), _sharded(w, mesh_device, 2, nd), transpose_b=True)

    assert _placements(out) == ([REPLICATE, SHARD(3)] if nd else [SHARD(3)])
    assert_with_pcc(x @ w.mT, _gathered(out), 0.999)


@pytest.mark.parametrize("dim, expected", [(0, SHARD(3)), (-2, SHARD(-1))])
def test_transposed_lower_rank_weight_split_on_out(mesh_device, dim, expected):
    """A 2-D [out, in] weight split on out against a 4-D activation: out is the output's last dim, in either spelling."""
    x, w = torch.randn(1, 1, S, K), torch.randn(N, K)

    out = ttnn.linear(_replicated(x, mesh_device), _sharded(w, mesh_device, dim), transpose_b=True)

    assert _placements(out) == [REPLICATE, expected]
    assert_with_pcc(x @ w.mT, _gathered(out), 0.999)


def test_bias_split_on_out(mesh_device):
    """A [1, out] bias split with the transposed weight it is added to."""
    x, w, bias = torch.randn(1, 1, S, K), torch.randn(1, 1, N, K), torch.randn(1, N)

    out = ttnn.linear(
        _replicated(x, mesh_device),
        _sharded(w, mesh_device, 2),
        bias=_sharded(bias, mesh_device, 1),
        transpose_b=True,
    )

    assert _placements(out) == [REPLICATE, SHARD(3)]
    assert_with_pcc(x @ w.mT + bias, _gathered(out), 0.999)


def test_bias_label_of_higher_mesh_rank_split_on_out(mesh_device):
    """Collapsed 1-D labels on x and w and a per-axis label on the [1, out] bias: the bias's label, of the higher mesh
    rank, is the one the output takes, so its Shard(1) moves to the output's columns too."""
    x, w, bias = torch.randn(1, 1, S, K), torch.randn(1, 1, N, K), torch.randn(1, N)

    out = ttnn.linear(
        _replicated(x, mesh_device, nd=False),
        _sharded(w, mesh_device, 2, nd=False),
        bias=_sharded(bias, mesh_device, 1),
        transpose_b=True,
    )

    assert _placements(out) == [REPLICATE, SHARD(3)]
    assert_with_pcc(x @ w.mT + bias, _gathered(out), 0.999)


def test_transposed_activation_split_on_rows(mesh_device):
    """An a stored [K, M] and split on M: with transpose_a each device computes its slice of the output's rows."""
    a, b = torch.randn(1, 1, K, S), torch.randn(1, 1, K, N)

    out = ttnn.matmul(_sharded(a, mesh_device, 3), _replicated(b, mesh_device), transpose_a=True)

    assert _placements(out) == [REPLICATE, SHARD(2)]
    assert_with_pcc(a.mT @ b, _gathered(out), 0.999)


def test_lower_rank_operand_split_on_out(mesh_device):
    """A 2-D [in, out] b split on out (dim 1) against a 4-D a with transpose_a: out is the output's last dim."""
    a, b = torch.randn(1, 1, K, S), torch.randn(K, N)

    out = ttnn.matmul(_replicated(a, mesh_device), _sharded(b, mesh_device, 1), transpose_a=True)

    assert _placements(out) == [REPLICATE, SHARD(3)]
    assert_with_pcc(a.mT @ b, _gathered(out), 0.999)


def test_transposed_and_lower_rank_shards_on_two_axes(mesh_device):
    """a split on M on the first mesh axis and a 3-D b split on N on the second: each Shard lands on its own output dim,
    so neither axis is labelled Replicate."""
    a, b = torch.randn(1, 1, K, S), torch.randn(1, K, N)

    out = ttnn.matmul(
        _put(a, mesh_device, ttnn.PlacementReplicate(), first_axis=ttnn.PlacementShard(3)),
        _sharded(b, mesh_device, 2),
        transpose_a=True,
    )

    assert _placements(out) == [SHARD(2), SHARD(3)]
    assert_with_pcc(a.mT @ b, _gathered(out), 0.999)


@pytest.mark.parametrize("dim", [3, -1])
def test_untransposed_weight_label_unchanged(mesh_device, dim):
    """A [in, out] weight split on out: without a transpose flag the default label already names the output's columns."""
    x, w = torch.randn(1, 1, S, K), torch.randn(1, 1, K, N)

    out = ttnn.matmul(_replicated(x, mesh_device), _sharded(w, mesh_device, dim))

    assert _placements(out) == [REPLICATE, SHARD(dim)]
    assert_with_pcc(x @ w, _gathered(out), 0.999)


# ---------------------------------------------------------------------------------------------------------------------
# Operands split on the contracted dim K
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("nd", [True, False], ids=["nd", "collapsed"])
@pytest.mark.parametrize("transpose_b", [False, True])
def test_contracted_dim_split_labels_a_placeholder(mesh_device, transpose_b, nd):
    """Both operands split on K: each device holds a partial sum. The K axis gets a's Shard(3) as a placeholder, not
    Replicate, which would claim every device holds the whole product; collapsed operands keep the collapsed spelling.
    """
    x, w = torch.randn(1, 1, S, K), torch.randn(1, 1, K, N)
    w_stored = w.mT.contiguous() if transpose_b else w

    out = ttnn.matmul(
        _sharded(x, mesh_device, 3, nd),
        _sharded(w_stored, mesh_device, 3 if transpose_b else 2, nd),
        transpose_b=transpose_b,
    )

    assert _placements(out) == ([REPLICATE, SHARD(3)] if nd else [SHARD(3)])
    assert_with_pcc(x @ w, _summed(out), 0.999)


@pytest.mark.parametrize("w_out_dim, expected", [(3, SHARD(3)), (-1, SHARD(-1))])
def test_contracted_dim_split_keeps_the_weight_shard_on_the_other_axis(mesh_device, w_out_dim, expected):
    """x split on K on the second mesh axis; a 4-D weight split on N on the first and on K on the second. The first
    axis is labelled with the weight's N Shard even when it names the same output dim as the placeholder: the default
    label drops a Shard(3) there (dim 3 is already claimed by x's Shard(3)) and calls the first axis Replicate."""
    x, w = torch.randn(1, 1, S, K), torch.randn(1, 1, K, N)

    out = ttnn.matmul(
        _sharded(x, mesh_device, 3),
        _sharded(w, mesh_device, 2, first_axis=ttnn.PlacementShard(w_out_dim)),
    )

    assert _placements(out) == [expected, SHARD(3)]
    assert_with_pcc(x @ w, _summed(out), 0.999)


@pytest.mark.parametrize(
    "w_dims, expected",
    [((-1, -2), [SHARD(-1), SHARD(3)]), ((1, 0), [SHARD(3), SHARD(3)])],
    ids=["negative", "positive"],
)
def test_contracted_dim_split_lower_rank_weight(mesh_device, w_dims, expected):
    """The shape of #35362's repro on a 1x2 mesh: x [1, 1, S, K] split on K, a 2-D [K, N] weight split on N on the
    first mesh axis and on K on the second. The weight's N Shard is the output's last dim in either spelling; the
    negative spelling is the label the default gives too."""
    x, w = torch.randn(1, 1, S, K), torch.randn(K, N)
    n_dim, k_dim = w_dims

    out = ttnn.matmul(
        _sharded(x, mesh_device, 3),
        _sharded(w, mesh_device, k_dim, first_axis=ttnn.PlacementShard(n_dim)),
    )

    assert _placements(out) == expected
    assert_with_pcc(x @ w, _summed(out), 0.999)


def test_contracted_dim_split_with_a_moved_shard(mesh_device):
    """a split on K on the first mesh axis, which has one device (the whole of K: no partial sums), and a transposed
    weight split on out on the second: the weight's Shard moves to the output's columns."""
    x, w = torch.randn(1, 1, S, K), torch.randn(1, 1, N, K)

    out = ttnn.linear(
        _put(x, mesh_device, ttnn.PlacementReplicate(), first_axis=ttnn.PlacementShard(3)),
        _sharded(w, mesh_device, 2),
        transpose_b=True,
    )

    assert _placements(out) == [REPLICATE, SHARD(3)]
    assert_with_pcc(x @ w.mT, _gathered(out), 0.999)


def test_contracted_dim_split_with_bias_adds_it_on_every_device(mesh_device):
    """A replicated bias with operands split on K: every device adds it to its partial sum (matmul logs a warning once),
    so the partial sums add up to the product plus the bias once per device. The label is the placeholder's."""
    x, w, bias = torch.randn(1, 1, S, K), torch.randn(1, 1, K, N), torch.randn(1, N)

    out = ttnn.linear(_sharded(x, mesh_device, 3), _sharded(w, mesh_device, 2), bias=_replicated(bias, mesh_device))

    assert _placements(out) == [REPLICATE, SHARD(3)]
    devices = mesh_device.get_num_devices()
    assert_with_pcc(x @ w + devices * bias, _summed(out), 0.999)


def test_contracted_dim_split_placeholder_survives_a_post_processed_bias(mesh_device):
    """The [Shard(3), Shard(3)] label of test_contracted_dim_split_keeps_the_weight_shard_on_the_other_axis with a
    replicated [1, 1] bias, which is narrower than a row of N values, so the wrapper adds it after the matmul. The add's
    default label would call the second axis Replicate (dim 3 is already claimed by the first) and drop the partial
    sums; the wrapper keeps the product's label."""
    x, w, bias = torch.randn(1, 1, S, K), torch.randn(1, 1, K, N), torch.randn(1, 1)

    out = ttnn.linear(
        _sharded(x, mesh_device, 3),
        _sharded(w, mesh_device, 2, first_axis=ttnn.PlacementShard(3)),
        bias=_replicated(bias, mesh_device),
    )

    assert _placements(out) == [SHARD(3), SHARD(3)]
    devices = mesh_device.get_num_devices()
    assert_with_pcc(x @ w + devices * bias, _summed(out), 0.999)


# ---------------------------------------------------------------------------------------------------------------------
# The wrapper's rank-changing reshapes
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dim, expected", [(3, SHARD(2)), (-1, SHARD(-1))])
def test_vector_b_with_transposed_activation_split_on_rows(mesh_device, dim, expected):
    """A rank-1 b: the wrapper runs it as [K, 1] and reshapes the [..., M, 1] product to [..., M]. An a stored [K, M]
    and split on M is labelled on the output's last dim, M, in either spelling."""
    a, b = torch.randn(1, 1, K, S), torch.randn(K)

    out = ttnn.matmul(_sharded(a, mesh_device, dim), _replicated(b, mesh_device), transpose_a=True)

    assert _placements(out) == [REPLICATE, expected]
    assert_with_pcc(a.mT @ b, _gathered(out), 0.999)


@pytest.mark.parametrize("dim, expected", [(2, SHARD(2)), (-1, SHARD(-2))])
def test_higher_rank_bias_with_transposed_activation_split_on_rows(mesh_device, dim, expected):
    """A 3-D a stored [1, K, M] split on M, with a 4-D bias: the product [1, M, N] gains a leading dim, so a Shard on M
    counted from the front moves up by one; counted from the end it stays -2."""
    a, b, bias = torch.randn(1, K, S), torch.randn(K, N), torch.randn(1, 1, 1, N)

    out = ttnn.linear(
        _sharded(a, mesh_device, dim),
        _replicated(b, mesh_device),
        bias=_replicated(bias, mesh_device),
        transpose_a=True,
    )

    assert tuple(out.shape) == (1, 1, S // 2, N)
    assert _placements(out) == [REPLICATE, expected]
    assert_with_pcc(a.mT @ b + bias, _gathered(out), 0.999)


def test_higher_rank_bias_split_on_its_batch(mesh_device):
    """Replicated 2-D operands and a [2, 1, N] bias split on its batch: each device adds its own batch of the bias, so
    the [1, S, N] result is labelled Shard(0). The bias's Shard is not shifted with the product's dims."""
    x, w, bias = torch.randn(S, K), torch.randn(K, N), torch.randn(2, 1, N)

    out = ttnn.linear(_replicated(x, mesh_device), _replicated(w, mesh_device), bias=_sharded(bias, mesh_device, 0))

    assert tuple(out.shape) == (1, S, N)
    assert _placements(out) == [REPLICATE, SHARD(0)]
    assert_with_pcc(x @ w + bias, _gathered(out), 0.999)


def test_higher_rank_bias_split_on_its_batch_with_rows_split_on_the_other_axis(mesh_device):
    """A 3-D a split on M on the first mesh axis and a [2, 1, 1, N] bias split on its batch on the second: M moves up
    to the result's dim 2 and the bias's batch Shard stays on the second axis."""
    a, b, bias = torch.randn(1, S, K), torch.randn(K, N), torch.randn(2, 1, 1, N)

    out = ttnn.linear(
        _put(a, mesh_device, ttnn.PlacementReplicate(), first_axis=ttnn.PlacementShard(1)),
        _replicated(b, mesh_device),
        bias=_sharded(bias, mesh_device, 0),
    )

    assert tuple(out.shape) == (1, 1, S, N)
    assert _placements(out) == [SHARD(2), SHARD(0)]
    assert_with_pcc(a @ b + bias, _gathered(out), 0.999)


@pytest.mark.parametrize("dim, expected", [(0, SHARD(1)), (-3, SHARD(-3))])
def test_lower_rank_activation_against_batched_weight(mesh_device, dim, expected):
    """A 3-D a against a batched 4-D b, both split on the batch: the wrapper gives a a leading dim of size 1, so a's
    batch Shard counted from the front moves to the output's dim 1."""
    a, b = torch.randn(4, S, K), torch.randn(1, 4, K, N)

    out = ttnn.matmul(_sharded(a, mesh_device, dim), _sharded(b, mesh_device, 1))

    assert _placements(out) == [REPLICATE, expected]
    assert_with_pcc(a @ b, _gathered(out), 0.999)


# ---------------------------------------------------------------------------------------------------------------------
# Preallocated outputs
# ---------------------------------------------------------------------------------------------------------------------


def test_preallocated_output_label_replaced(mesh_device):
    """A preallocated output of the product's shape whose label still describes earlier contents (a Shard on the first
    mesh axis): the output takes the operands' label, not the buffer's."""
    x, w = torch.randn(1, 1, S, K), torch.randn(1, 1, N, K)
    out = _sharded(torch.zeros(1, 1, S, N), mesh_device, 3, first_axis=ttnn.PlacementShard(0))

    ttnn.linear(_replicated(x, mesh_device), _sharded(w, mesh_device, 2), transpose_b=True, optional_output_tensor=out)

    assert _placements(out) == [REPLICATE, SHARD(3)]
    assert_with_pcc(x @ w.mT, _gathered(out), 0.999)


def test_preallocated_output_label_replaced_when_no_shard_moves(mesh_device):
    """A transposed weight with replicated operands moves no Shard, but a preallocated output that held a column split
    still takes the operands' label: every device holds the whole product."""
    x, w = torch.randn(1, 1, S, K), torch.randn(1, 1, N, K)
    out = _sharded(torch.zeros(1, 1, S, 2 * N), mesh_device, 3)

    ttnn.linear(_replicated(x, mesh_device), _replicated(w, mesh_device), transpose_b=True, optional_output_tensor=out)

    assert _placements(out) == [REPLICATE, REPLICATE]
    assert_with_pcc(x @ w.mT, _gathered(out), 0.999)


def test_preallocated_output_of_another_shape_keeps_default_label(mesh_device):
    """A preallocated output may fold leading dims into its rows: a 3-D out for a 4-D product. Its dims are not the
    operands', so it keeps the default label, which here names its columns."""
    x, w = torch.randn(1, 1, S, K), torch.randn(1, 1, N, K)
    out = _replicated(torch.zeros(1, S, N // 2), mesh_device)

    ttnn.linear(_replicated(x, mesh_device), _sharded(w, mesh_device, 2), transpose_b=True, optional_output_tensor=out)

    assert _placements(out) == [REPLICATE, SHARD(2)]
    assert_with_pcc((x @ w.mT)[0], _gathered(out), 0.999)
