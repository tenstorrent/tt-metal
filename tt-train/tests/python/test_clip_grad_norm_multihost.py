# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""clip_grad_norm on a mesh whose devices are split over several hosts. Launched by hand, never in CI: it needs such a
mesh, for example two linked Blackhole Galaxies as one [16, 4] mesh:

    MGD=tt_metal/fabric/mesh_graph_descriptors/16x4_dual_bh_galaxy_2d_mesh_graph_descriptor.textproto
    tt-run --mesh-graph-descriptor $MGD --hosts <galaxy-1>,<galaxy-2> --mpi-args "--tag-output" -- \\
        python -m pytest -p no:cacheprovider tt-train/tests/python/test_clip_grad_norm_multihost.py

Every process runs the module on the whole system mesh, as axes ("dp", "tp"), and checks every device of the mesh:
reading a tensor back through a composer gathers the other hosts' shards.
Replicated gradients, as data parallelism across hosts leaves them, need no gather, so every device clips by the norm of
the whole model; error_if_nonfinite reads the norms back from all hosts. A sharded gradient is refused. Without tt-run
the module skips."""

import numpy as np
import pytest

import ttml
import ttnn

MAX_NORM_RATIO = 0.5


def _multi_process() -> bool:
    # The context is opened lazily, with the first mesh; open it now to count the processes before opening one.
    if not ttnn.distributed_context_is_initialized():
        ttnn.init_distributed_context()
    return int(ttnn.distributed_context_get_size()) > 1


@pytest.fixture(scope="module")
def mesh():
    if not _multi_process():
        pytest.skip("needs a mesh over several hosts; launch with tt-run")
    shape = tuple(ttnn._ttnn.multi_device.SystemMeshDescriptor().shape())
    assert len(shape) == 2, f"expected a 2D system mesh, got {shape}"
    ttml.open_device_mesh(ttml.Mesh(shape, ("dp", "tp")))
    yield ttml.mesh()
    ttml.close_device_mesh()


def _device_values(tensor) -> list[np.ndarray]:
    """The values on every device of the mesh, in mesh order, gathered from all hosts."""
    if not isinstance(tensor, ttml.autograd.Tensor):
        tensor = ttml.autograd.create_tensor(tensor, False)
    device = ttml.autograd.AutoContext.get_instance().get_device()
    composer = ttml.core.distributed.concat_mesh_to_tensor_composer(device, 0)
    return list(tensor.to_numpy(ttnn.DataType.FLOAT32, composer=composer).astype(np.float64))


def _param(value: np.ndarray, grad: np.ndarray, mapper=None):
    """A parameter with a gradient, each process writing its own `value` and `grad` to its devices."""

    def to_device(array):
        return ttml.autograd.Tensor.from_numpy(array, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16, mapper).get_value()

    param = ttml.autograd.create_tensor(to_device(value), True)
    param.set_grad(to_device(grad))
    return param


def _params(shapes, mapper=None) -> ttml.NamedParameters:
    """Parameters with gradients, the same on every process (a fixed seed); replicated unless `mapper` shards them."""
    params = ttml.NamedParameters()
    rng = np.random.default_rng(7)
    for i, shape in enumerate(shapes):
        value = rng.standard_normal(shape, dtype=np.float32)
        params[f"p{i}"] = _param(value, rng.standard_normal(shape, dtype=np.float32), mapper)
    return params


@pytest.mark.parametrize("error_if_nonfinite", [False, True])
def test_replicated_gradients_clip_by_the_whole_model_norm(mesh, error_if_nonfinite):
    params = _params([(1, 1, 64, 128), (1, 1, 20, 80), (1, 1, 1, 4096)])
    before = {name: _device_values(param.get_grad()) for name, param in params.items()}
    expected = np.sqrt(sum(float(np.sum(values[0] ** 2)) for values in before.values()))
    max_norm = MAX_NORM_RATIO * expected

    norm = ttml.core.clip_grad_norm(params, max_norm, 2.0, error_if_nonfinite)

    norms = [float(values.flat[0]) for values in _device_values(norm)]
    assert len(norms) == mesh.num_devices()
    for device, value in enumerate(norms):
        assert value == pytest.approx(expected, rel=1e-6), f"norm on device {device}"
    coef = max_norm / (expected + 1e-6)
    for name, param in params.items():
        for device, (after, original) in enumerate(zip(_device_values(param.get_grad()), before[name])):
            np.testing.assert_allclose(
                after, original * coef, rtol=1e-2, atol=1e-6, err_msg=f"{name} on device {device}"
            )


def test_nonfinite_norm_on_another_host_raises_on_every_process(mesh, expect_error):
    """Only the last process's copy of a replicated gradient holds an inf. Every process raises, as error_if_nonfinite
    reads the norms of all hosts, and leaves the gradients unscaled; one that read its own devices alone would go on."""
    grad = np.ones((1, 1, 32, 64), dtype=np.float32)
    if int(ttnn.distributed_context_get_rank()) == int(ttnn.distributed_context_get_size()) - 1:
        grad[0, 0, 0, 0] = np.inf
    params = ttml.NamedParameters()
    params["diverged"] = _param(np.zeros_like(grad), grad)
    before = _device_values(params["diverged"].get_grad())
    finite = [bool(np.isfinite(values).all()) for values in before]
    assert any(finite) and not all(finite), "the inf should be on the last process's devices only"

    with expect_error(RuntimeError, "is non-finite on device"):
        ttml.core.clip_grad_norm(params, 1.0, 2.0, True)

    for device, (after, original) in enumerate(zip(_device_values(params["diverged"].get_grad()), before)):
        np.testing.assert_array_equal(after, original, err_msg=f"grad on device {device}")


def test_sharded_gradient_is_refused(mesh, expect_error):
    params = _params([(1, 1, 32, 64 * mesh.axis_size("tp"))], mesh.axis_mapper("tp", tdim=3))

    with expect_error(RuntimeError, "sharded on a mesh with devices on other hosts"):
        ttml.core.clip_grad_norm(params, 1.0, 2.0, False)
