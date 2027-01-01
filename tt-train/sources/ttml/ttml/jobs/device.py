# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The device mesh a run trains on, before it opens (``MeshPlan``): what the checks before a device opens see.

The config's ``device_config`` describes it, read with ``ttml.common.config.DeviceConfig`` as train.py reads it:
``mesh_shape`` and which parallelism its axes carry. Data parallel splits each batch over ``enable_ddp``'s axis;
tensor parallel (Llama) the layers over ``enable_tp``'s."""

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
        return bool(self.device_config.enable_ddp)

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
        """How many devices the ``"dp"`` axis splits each batch over (1 without data parallel)."""
        return self.mesh.axis_size("dp") if self.data_parallel else 1

    def check_batch(self, batch_size: int, field: str) -> None:
        """Refuse a non-positive batch or one the data-parallel devices can't split evenly."""
        from ttml.common.utils import validate_positive_int

        batch_size = validate_positive_int(batch_size, what=field)
        if batch_size % self.dp_size:
            raise ValueError(
                f"{field} ({batch_size}) must divide by the {self.dp_size} data-parallel devices of "
                f"device_config.mesh_shape {list(self.device_config.mesh_shape)}"
            )

    def batch_mapper(self) -> Any:
        """The mapper that splits a batch's rows over the data-parallel devices, or None without data parallel. Needs
        the open mesh."""
        return self.mesh.axis_mapper("dp", tdim=0) if self.data_parallel else None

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
