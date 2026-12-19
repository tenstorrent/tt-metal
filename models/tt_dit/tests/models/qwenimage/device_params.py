# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from models.tt_dit.pipelines.pipeline_api import MissingPresetError
from models.tt_dit.pipelines.qwenimage.pipeline_qwenimage import QwenImagePipeline
from models.tt_dit.utils.test import REQ_EXACT, preset_row

SHAPES = [(2, 2), (2, 4), (4, 8)]


def _dbcache_row(shape: tuple[int, int]):
    """DBCache traces the leading block and the epilogue separately from the remaining blocks: 1.1x the trace region."""
    try:
        trace_region_size = int(QwenImagePipeline.get_device_params(shape)["trace_region_size"] * 1.1)
    except MissingPresetError:
        return preset_row(QwenImagePipeline, shape, device=REQ_EXACT, id=f"{shape[0]}x{shape[1]}")  # a skipped row
    device = {**REQ_EXACT, "trace_region_size": trace_region_size}
    return preset_row(QwenImagePipeline, shape, device=device, id=f"{shape[0]}x{shape[1]}")


# (mesh_device, device_params, pipeline_config) rows, shared by the pipeline and performance tests. A row whose mesh
# the machine doesn't have skips itself, as does a shape this chip type has no preset for.
MESH_DEVICE_PARAMS = [preset_row(QwenImagePipeline, s, device=REQ_EXACT, id=f"{s[0]}x{s[1]}") for s in SHAPES]
DBCACHE_MESH_DEVICE_PARAMS = [_dbcache_row(s) for s in SHAPES]
EDIT_MESH_DEVICE_PARAMS = [
    preset_row(QwenImagePipeline, s, device=REQ_EXACT, config={"edit": True}, id=f"{s[0]}x{s[1]}") for s in SHAPES
]
