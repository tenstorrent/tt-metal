# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The device mesh a run trains on, before it opens (``MeshPlan``): what the checks before a device opens see.

The config's ``device_config`` describes it, read with ``ttml.common.config.DeviceConfig`` as train.py reads it:
``mesh_shape`` and which parallelism its axes carry. Data parallel splits each batch over ``enable_ddp``'s axis, and
FSDP over ``enable_fsdp``'s, which also shards every weight not in ``fsdp_replicate_params``; tensor parallel (Llama)
splits the layers over ``enable_tp``'s."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MeshPlan:
    """The mesh ``device_config`` describes, built (its axes named) but not open."""

    device_config: Any  # ttml.common.config.DeviceConfig
    mesh: Any  # ttml.Mesh, closed until open()

    @property
    def tensor_parallel(self) -> bool:
        return bool(self.device_config.enable_tp)

    @property
    def data_parallel(self) -> bool:
        """Whether each batch splits over the devices: data parallel or FSDP."""
        return bool(self.device_config.enable_ddp or self.device_config.enable_fsdp)

    @property
    def fsdp(self) -> bool:
        return bool(self.device_config.enable_fsdp)

    @property
    def fsdp_replicate(self) -> list[str]:
        """The patterns of the parameters FSDP keeps whole on every device (``fsdp_replicate_params``)."""
        return list(self.device_config.fsdp_replicate_params)

    @property
    def lazy_parameter_init(self) -> bool:
        return bool(self.device_config.lazy_parameter_init)

    @property
    def data_axis(self) -> str:
        """The axis each batch splits over: ``"fsdp"`` under FSDP, else ``"dp"``."""
        if self.fsdp and self.device_config.enable_ddp:
            raise ValueError("MeshPlan does not support enable_ddp with enable_fsdp (HSDP)")
        return "fsdp" if self.fsdp else "dp"

    @property
    def tp_strategy(self) -> Any:
        """The ``ttml.parallel.TPStrategy`` a model is built with: ``TENSOR`` with tensor parallel, else None."""
        from ttml.parallel import TPStrategy

        return TPStrategy.TENSOR if self.tensor_parallel else None

    @property
    def tp_size(self) -> int:
        """How many devices the ``"tp"`` axis splits a model's layers over (1 without tensor parallel)."""
        return self.mesh.axis_size("tp") if self.tensor_parallel else 1

    @property
    def dp_size(self) -> int:
        """How many devices each batch splits over (1 without data parallel or FSDP)."""
        return self.mesh.axis_size(self.data_axis) if self.data_parallel else 1

    def check_batch(self, batch_size: int, field: str) -> None:
        """Refuse a non-positive batch or one the data-parallel (or FSDP) devices can't split evenly."""
        from ttml.common.utils import validate_positive_int

        batch_size = validate_positive_int(batch_size, what=field)
        if batch_size % self.dp_size:
            raise ValueError(
                f"{field} ({batch_size}) must divide by the {self.dp_size} data-parallel devices of "
                f"device_config.mesh_shape {list(self.device_config.mesh_shape)}"
            )

    def batch_mapper(self) -> Any:
        """The mapper that splits a batch's rows over the data-parallel (or FSDP) devices, or None without either.
        Needs the open mesh."""
        return self.mesh.axis_mapper(self.data_axis, tdim=0) if self.data_parallel else None

    def open(self) -> None:
        import ttml

        ids = self.device_config.device_ids
        ttml.open_device_mesh(self.mesh, tuple(ids) if ids else None)

    def close(self) -> None:
        import ttml

        ttml.close_device_mesh()


def plan_mesh(device_config: Any) -> MeshPlan:
    """The mesh *device_config* (a ``DeviceConfig``) describes, not open yet."""
    from ttml.common.utils import build_mesh

    return MeshPlan(device_config, build_mesh(device_config))
