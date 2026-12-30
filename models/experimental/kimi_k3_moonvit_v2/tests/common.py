# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Test constants and helpers shared across this folder."""

from __future__ import annotations

import dataclasses
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import comp_pcc
from models.experimental.kimi_k3_moonvit_v2.reference.checkpoint import (
    CHECKPOINT_ENV,
    checkpoint_path,
    load_vision_state_dict,
)
from models.experimental.kimi_k3_moonvit_v2.reference.kimi_k3_vision import KimiK3VisionModel, load_vision_config
from models.experimental.kimi_k3_moonvit_v2.tests import host_prep
from models.experimental.kimi_k3_moonvit_v2.tt.ccl import (
    RING_FABRIC_CONFIG,
    RING_MESH_AXIS,
    RING_NUM_LINKS,
    ParallelFactor,
    TT_CCL,
    ring_fabric_router_config,
)
from models.experimental.kimi_k3_moonvit_v2.tt.device_input import sp_mesh_mapper
from models.experimental.kimi_k3_moonvit_v2.tt.bucket import Bucket
from models.experimental.kimi_k3_moonvit_v2.tt.bucket_config import RING_SIZE
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import MoonViTConfig
from models.experimental.kimi_k3_moonvit_v2.tt.trace import TRACE_REGION_SIZE
from models.experimental.kimi_k3_moonvit_v2.tt.trace import ModelTraces as _ModelTraces
from models.experimental.kimi_k3_moonvit_v2.tt.trace import Trace as _Trace
from models.experimental.kimi_k3_moonvit_v2.tt.vision_model import TT_MoonViT_Vision_Model

# Weights. A test that builds `reference` carries one or both of these marks,
# and conftest.py runs it once per mark: SYNTHETIC with random weights, REAL with the checkpoint at
# $KIMI_K3_HF_MODEL. `-m synthetic` or `-m real` selects by weights.
SYNTHETIC_MARK = "synthetic"
REAL_MARK = "real"
WEIGHTS = [SYNTHETIC_MARK, REAL_MARK]
SYNTHETIC = getattr(pytest.mark, SYNTHETIC_MARK)
REAL = getattr(pytest.mark, REAL_MARK)

# The tests CI runs, with real weights only (`-m "ci and real"`).
CI_MARK = "ci"
CI = getattr(pytest.mark, CI_MARK)

# Layers, for tests that take `layer`. Independent of the weights.
NUM_LAYERS = MoonViTConfig().num_hidden_layers


def layer_id(layer: int) -> str:
    return f"layer{layer}"


# MOONVIT_TEST_LAYER (e.g. "5") runs that one layer in place of SAMPLED_LAYERS.
LAYERS_ENV = "MOONVIT_TEST_LAYER"


def _sampled_layers() -> list[int]:
    """The first and last layer, or the one layer of $MOONVIT_TEST_LAYER."""
    value = os.environ.get(LAYERS_ENV)
    if not value:
        return [0, NUM_LAYERS - 1]
    if not value.isdigit() or int(value) >= NUM_LAYERS:
        raise ValueError(f"${LAYERS_ENV} must be one layer, 0 to {NUM_LAYERS - 1}; got {value!r}")
    return [int(value)]


SAMPLED_LAYERS = pytest.mark.parametrize("layer", _sampled_layers(), ids=layer_id)
# Every layer, whatever $MOONVIT_TEST_LAYER says.
ALL_LAYERS = pytest.mark.parametrize("layer", range(NUM_LAYERS), ids=layer_id)


def running_label(label: str) -> str:
    """`label`, or the running test's id when it is empty."""
    return label or os.environ.get("PYTEST_CURRENT_TEST", "quality").split(" ")[0]


def assert_quality_parts(
    parts: list[tuple[str, torch.Tensor, torch.Tensor]], pcc: float, relative_rmse: float | None, label: str
) -> None:
    """`quality` of each `(name, golden, actual)` in `parts`. Every part is checked and logged before
    any failure is raised."""
    failed = []
    for name, golden, actual in parts:
        q = quality(golden, actual)
        logger.info(f"{label} {name}: {format_quality(q)}")
        failed += [f"{name} {failure}" for failure in quality_failures(q, pcc, relative_rmse)]
    assert not failed, f"{label}: {failed}"


# The ring (`tt/ccl.py`: fabric and links) along mesh axis 1. On a LoudBox (8 chips, 2x4 mesh, torus
# links along the 4-long axis) it is the first row: `mesh_device` in conftest.py opens all 8 chips and
# hands the test that row. On a Galaxy (8x4) it opens all 32 and does the same.
LOUDBOX_SHAPE = (2, RING_SIZE)
GALAXY_SHAPE = (8, RING_SIZE)
RING_FABRIC = {"fabric_config": RING_FABRIC_CONFIG, "fabric_router_config": ring_fabric_router_config()}


def mesh_params(shape: tuple[int, int], device_params: dict, id: str):
    """Run a test on one mesh: parametrizes `mesh_device` and `device_params`."""
    return pytest.mark.parametrize(
        ("mesh_device", "device_params"), [pytest.param(shape, device_params, id=id)], indirect=True
    )


def ring_params(**device_params):
    """The ring, with `device_params` added to its fabric config."""
    return mesh_params((1, RING_SIZE), {**RING_FABRIC, **device_params}, "ring1x4")


# Attention needs the ring, so only tests with attention in them use it. Parts that work on each row
# alone run on one P150, standing in for one chip of the ring: it runs that chip's quarter of the
# padded sequence (`one_chip_config`, `ChipRows`), never the whole of it.
RING = ring_params()
RING_TRACE = ring_params(trace_region_size=TRACE_REGION_SIZE)
P150 = mesh_params((1, 1), {}, "p150")

# Untimed replays, then timed ones (`Trace.time_replays`).
TRACE_WARMUP = 2
TRACE_ITERATIONS = 10

# ttsim (TT_METAL_SIMULATOR) simulates one chip far slower than silicon, too slow for the
# buckets of the model. Sim tests opt in with `@SIMULATOR`; on ttsim, conftest.py
# skips every other device test. Each row-wise part has one: one chip, random weights, `grids.SIMULATOR_GRID`
# in `grids.SIMULATOR_BUCKET`, so the chip runs its quarter, 128 rows. They also run on hardware.
ON_SIMULATOR = bool(os.environ.get("TT_METAL_SIMULATOR"))
SIMULATOR_MARK = "simulator"


def SIMULATOR(test):
    """Mark `test` as a sim test: the `simulator` mark and one P150. Weights come from the test's
    own SYNTHETIC or REAL."""
    return P150(getattr(pytest.mark, SIMULATOR_MARK)(test))


def one_chip_config(config: MoonViTConfig) -> MoonViTConfig:
    """The config the TT modules build with on one P150: every bucket is one ring chip's
    share of it, `padded_length / RING_SIZE` rows, so the chip sees the shapes a ring chip sees. Host
    prep and `check_grid` keep the full config: the input is the ring's, and `ChipRows` cuts the
    chip's quarter from it."""
    buckets = tuple(
        dataclasses.replace(bucket, padded_length=bucket.padded_length // RING_SIZE) for bucket in config.buckets
    )
    return dataclasses.replace(config, max_patches=config.max_patches // RING_SIZE, buckets=buckets)


def ring_parallel(mesh_device) -> tuple[ParallelFactor, TT_CCL]:
    """The ring's `(sequence_parallel, ccl)` for `resolve_parallel`."""
    ccl = TT_CCL(mesh_device, num_links=RING_NUM_LINKS, topology=ttnn.Topology.Ring)
    return ParallelFactor(RING_SIZE, RING_MESH_AXIS), ccl


def build_model(mesh_device, config, reference) -> TT_MoonViT_Vision_Model:
    """The full model on the ring, with `reference`'s weights."""
    sequence_parallel, ccl = ring_parallel(mesh_device)
    tt = TT_MoonViT_Vision_Model(config, mesh_device=mesh_device, sequence_parallel=sequence_parallel, ccl=ccl)
    tt.load_torch_state_dict(reference.state_dict())
    return tt


def quality(golden: torch.Tensor, actual: torch.Tensor) -> dict[str, float]:
    """How close `actual` is to `golden`:

    - `pcc`: Pearson correlation (`comp_pcc`). Blind to a scale or offset error.
    - `relative_rmse`: RMS error over the golden's standard deviation. Catches what PCC misses.
    - `ccc`: concordance correlation, PCC lowered by any scale or offset difference.
    - `max_abs`, `max_rel`: the largest element differences (as `comp_allclose` reports them; `max_rel`
      over nonzero golden values), for diagnosis.
    - `nonfinite`: NaN and Inf values in `actual`. `comp_pcc` sets them to zero, so PCC alone misses a few.
    """
    golden, actual = golden.float(), actual.float()
    _, pcc = comp_pcc(golden, actual, 0.0)
    g, a = golden.flatten().double(), actual.flatten().double()
    std_g, std_a = g.std().item(), a.std().item()
    cov = ((g - g.mean()) * (a - a.mean())).mean().item()
    ccc = 2 * cov / (std_g**2 + std_a**2 + (g.mean() - a.mean()).item() ** 2)
    relative_rmse = (g - a).pow(2).mean().sqrt().item() / std_g
    diff = (golden - actual).abs()
    nonzero = golden != 0
    max_rel = (diff[nonzero] / golden[nonzero].abs()).max().item() if nonzero.any() else 0.0
    max_abs = diff.max().item()
    nonfinite = int((~torch.isfinite(actual)).sum())
    return {
        "pcc": pcc,
        "relative_rmse": relative_rmse,
        "ccc": ccc,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "nonfinite": nonfinite,
    }


def format_quality(q: dict[str, float]) -> str:
    return (
        f"PCC {q['pcc']:.6f}, relative RMSE {q['relative_rmse']:.2%}, CCC {q['ccc']:.6f}, "
        f"max abs {q['max_abs']:.3g}, max rel {q['max_rel']:.3g}, {q['nonfinite']} NaN or Inf"
    )


def quality_failures(q: dict[str, float], pcc: float, relative_rmse: float | None) -> list[str]:
    failures = []
    if q["nonfinite"]:
        failures.append(f"{q['nonfinite']} NaN or Inf values")
    if not q["pcc"] >= pcc:
        failures.append(f"PCC {q['pcc']:.6f} < {pcc}")
    if relative_rmse is not None and not q["relative_rmse"] <= relative_rmse:
        failures.append(f"relative RMSE {q['relative_rmse']:.2%} > {relative_rmse:.2%}")
    return failures


def assert_quality(
    golden: torch.Tensor, actual: torch.Tensor, pcc: float = 0.99, relative_rmse: float | None = None, label: str = ""
) -> dict[str, float]:
    """Assert no NaN or Inf, PCC >= `pcc` and relative RMSE <= `relative_rmse`; log every `quality` measure.

    CCC and the largest element differences are logged, not asserted. `relative_rmse=None` logs it without asserting
    it."""
    label = running_label(label)
    q = quality(golden, actual)
    logger.info(f"{label}: {format_quality(q)}")
    failures = quality_failures(q, pcc, relative_rmse)
    assert not failures, f"{label}: {failures}"
    return q


def random_tensor(*shape: int, dtype: torch.dtype = torch.bfloat16, seed: int = 0) -> torch.Tensor:
    """Standard-normal test input from its own seeded generator, so it does not depend on the global
    RNG or on which tests ran before."""
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def random_patches(config: MoonViTConfig, grid_thws: list[tuple[int, int, int]], seed: int = 0):
    """Patches in the processor's output range ((x/255 - 0.5)/0.5 lies in [-1, 1])."""
    n = sum(t * h * w for t, h, w in grid_thws)
    g = torch.Generator().manual_seed(seed)
    pixels = torch.rand((n, config.in_channels, config.patch_size, config.patch_size), generator=g) * 2 - 1
    return pixels, torch.tensor(grid_thws, dtype=torch.int64)


def build_reference(weights: str) -> KimiK3VisionModel:
    """bf16, eval mode, as the checkpoint runs."""
    path = checkpoint_path()
    if weights == REAL_MARK and path is None:
        pytest.skip(f"set ${CHECKPOINT_ENV} to a Kimi-K3 checkpoint folder")
    vision_config = load_vision_config(path)
    torch.manual_seed(0)
    model = KimiK3VisionModel(vision_config)
    if weights == REAL_MARK:
        model.load_state_dict(load_vision_state_dict(path))
    else:
        # RMSNorm initializes to ones, which would hide a norm weight that fails to load.
        with torch.no_grad():
            for name, param in model.named_parameters():
                if "norm" in name:
                    param.copy_(1.0 + 0.1 * torch.randn_like(param))
    return model.to(torch.bfloat16).eval()


def reference_rope(reference, grid_thws: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(cu_seqlens, max_seqlen, rope_freqs_cis)` as `MoonViT3dEncoder.forward` builds them."""
    rope_freqs_cis = reference.vision_tower.encoder.rope_2d.get_freqs_cis(
        grid_thws=grid_thws, device=torch.device("cpu")
    )
    lengths = torch.cat(
        (
            torch.zeros(1, dtype=grid_thws.dtype, device=grid_thws.device),
            grid_thws[:, 0] * grid_thws[:, 1] * grid_thws[:, 2],
        )
    )
    max_seqlen = lengths.max()
    cu_seqlens = lengths.cumsum(dim=0, dtype=torch.int32)
    return cu_seqlens, max_seqlen, rope_freqs_cis


def _sp_axis(mesh_device) -> int | None:
    """The mesh axis the sequence is split along: the ring's, or None on one chip."""
    return RING_MESH_AXIS if tuple(mesh_device.shape)[RING_MESH_AXIS] > 1 else None


def sp_shard(x: torch.Tensor, mesh_device, rows: int, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT) -> ttnn.Tensor:
    """(L, C) or (H, L, C) on the host -> [1, 1 or H, rows, C] `dtype` on device, zero-padded to `rows`,
    split along the ring, or whole on one chip. fp32 for the encoder's residual stream
    (block inputs) and the position embeddings added into it; row major for the patches, which the
    patch embed tiles on device."""
    x = x if x.ndim == 3 else x[None]
    if x.shape[-2] > rows:
        raise ValueError(f"{x.shape[-2]} rows do not fit the padded length {rows}")
    padded = torch.nn.functional.pad(x, (0, 0, 0, rows - x.shape[-2]))[None]
    mapper = sp_mesh_mapper(mesh_device, _sp_axis(mesh_device))
    return ttnn.from_torch(padded, device=mesh_device, dtype=dtype, layout=layout, mesh_mapper=mapper)


def sp_gather(x: ttnn.Tensor, mesh_device, logical_n: int) -> torch.Tensor:
    """The inverse of `sp_shard`: -> (logical_n, C), or (H, logical_n, C) when H > 1."""
    sp_axis = _sp_axis(mesh_device)
    if sp_axis is None:
        composer = ttnn.ConcatMeshToTensor(mesh_device, dim=0)
    else:
        dims = [0, 0]
        dims[sp_axis] = 2
        composer = ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims)
    out = ttnn.to_torch(x, mesh_composer=composer)[0, :, :logical_n]
    return out[0] if out.shape[0] == 1 else out


def logical_length_tensor(mesh_device, n: int) -> ttnn.Tensor:
    """The unpadded patch count as the `logical_n` the ring attention reads: [1, 1, 1, 1] uint32, row
    major, replicated. The model writes it into a `DeviceInput` instead, so a trace can replay it."""
    return ttnn.from_torch(
        torch.tensor([n], dtype=torch.int64).reshape(1, 1, 1, 1),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


@dataclasses.dataclass(frozen=True)
class ChipRows:
    """The rows of one padded sequence that the one chip under test holds: `n` real rows padded to `rows`,
    the ring's length, in the order the ring splits them (window order for patches in the model).

    They are one ring chip's quarter, `rows // RING_SIZE` rows: the last chip that holds real rows, so the
    quarter has real rows and, unless the image fills the padded length, the padding after them, as that
    ring chip has.

    Host tensors have their rows on dim 0, real (`n`) or already padded (`rows`).
    """

    n: int
    rows: int

    @property
    def share(self) -> int:
        """Padded rows on the chip."""
        return self.rows // RING_SIZE

    @property
    def start(self) -> int:
        """The first padded row on the chip."""
        return min((self.n - 1) // self.share, RING_SIZE - 1) * self.share

    @property
    def real_slice(self) -> slice:
        """The real rows on the chip."""
        return slice(self.start, min(self.start + self.share, self.n))

    def real_rows(self, x: torch.Tensor) -> torch.Tensor:
        """The real rows on the chip: the rows of a golden to compare with `gather`."""
        return x[self.real_slice]

    def padded_rows(self, x: torch.Tensor) -> torch.Tensor:
        """`x` zero-padded to `rows`, then the `share` rows on the chip."""
        return host_prep.pad_rows(x, self.rows)[self.start : self.start + self.share]

    def shard(self, x: torch.Tensor, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT) -> ttnn.Tensor:
        """(L, C) or (L, H, C) on the host -> the chip's rows on device, [1, 1 or H, share, C]."""
        x = self.padded_rows(x)
        return sp_shard(x if x.ndim == 2 else x.transpose(0, 1), mesh_device, self.share, dtype, layout)

    def gather(self, x: ttnn.Tensor, mesh_device) -> torch.Tensor:
        """The inverse of `shard` with the padding dropped: -> (real rows, C) or (real rows, H, C)."""
        out = sp_gather(x, mesh_device, self.real_slice.stop - self.real_slice.start)
        return out if out.ndim == 2 else out.transpose(0, 1)


def time_executions(
    mesh_device, execute, label: str, iterations: int = TRACE_ITERATIONS, warmup: int = TRACE_WARMUP
) -> float:
    """Milliseconds per `execute()` (which enqueues trace replays without waiting) on the current inputs: `warmup`
    untimed, then `iterations` back to back with one wait for the device at the end, so that wait is spread over all
    of them (as the CCL perf tests time their traces). Nothing is written or read in between. Logged and returned;
    `test_model_trace_perf` asserts on the returned time."""
    for _ in range(warmup):
        execute()
    ttnn.synchronize_device(mesh_device)
    start_ns = time.perf_counter_ns()
    for _ in range(iterations):
        execute()
    ttnn.synchronize_device(mesh_device)
    milliseconds = (time.perf_counter_ns() - start_ns) / iterations / 1e6
    logger.info(f"{label}: {milliseconds:.3f} ms per traced replay ({iterations} replays)")
    return milliseconds


class Trace(_Trace):
    """`tt/trace.py`'s `Trace`, plus timing. For a part of the model (a layer); the model is traced with
    `ModelTraces`, as production traces it."""

    def time_replays(self, label: str, iterations: int = TRACE_ITERATIONS, warmup: int = TRACE_WARMUP) -> float:
        """Milliseconds per replay (`time_executions`)."""
        return time_executions(self.mesh_device, self._execute, label, iterations, warmup)


class ModelTraces(_ModelTraces):
    """`tt/trace.py`'s `ModelTraces` (the model as the service traces it), plus timing."""

    def time_replays(
        self,
        label: str,
        bucket: Bucket,
        frames: int,
        iterations: int = TRACE_ITERATIONS,
        warmup: int = TRACE_WARMUP,
    ) -> float:
        """Milliseconds per `replay(bucket, frames)`, the encoder trace then the merge-and-project trace
        (`time_executions`)."""
        return time_executions(self.mesh_device, lambda: self._execute(bucket, frames), label, iterations, warmup)

    def time_encoder_replays(
        self, label: str, bucket: Bucket, iterations: int = TRACE_ITERATIONS, warmup: int = TRACE_WARMUP
    ) -> float:
        """Milliseconds per replay of the bucket's encoder trace alone (`time_executions`)."""
        return time_executions(self.mesh_device, bucket.traces.encoder._execute, label, iterations, warmup)


def assert_same_as_untraced(untraced: torch.Tensor, traced: torch.Tensor, label: str = "") -> None:
    """A replay runs the same programs on the same inputs as the untraced run, so it must match it
    exactly."""
    assert torch.equal(
        untraced, traced
    ), f"{label}: traced output differs from the untraced run ({format_quality(quality(untraced, traced))})"
