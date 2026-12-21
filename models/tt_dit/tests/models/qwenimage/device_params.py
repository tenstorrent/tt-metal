# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from models.common.utility_functions import is_blackhole
from models.tt_dit.pipelines.qwenimage.pipeline_qwenimage import QwenImagePipeline
from models.tt_dit.utils.test import REQ_EXACT, preset_row

# (mesh_device, device_params, pipeline_config) rows, shared by the pipeline and performance tests. A row whose mesh
# the machine doesn't have skips itself, as does a shape this chip type has no preset for.
MESH_DEVICE_PARAMS = [
    preset_row(QwenImagePipeline, (2, 2), device=REQ_EXACT, id_fields=()),
    preset_row(QwenImagePipeline, (2, 4), device=REQ_EXACT, id_fields=()),
    preset_row(QwenImagePipeline, (4, 8), device=REQ_EXACT, id_fields=()),
]

# DBCache traces the leading block and the epilogue separately from the remaining blocks: 1.1x the trace region
# (Blackhole 790 MB, Wormhole 2x4 110 MB and 4x8 560 MB).
DBCACHE_MESH_DEVICE_PARAMS = [
    preset_row(QwenImagePipeline, (2, 2), device={**REQ_EXACT, "trace_region_size": 869_000_000}, id_fields=()),
    preset_row(
        QwenImagePipeline,
        (2, 4),
        device={**REQ_EXACT, "trace_region_size": 869_000_000 if is_blackhole() else 121_000_000},
        id_fields=(),
    ),
    preset_row(
        QwenImagePipeline,
        (4, 8),
        device={**REQ_EXACT, "trace_region_size": 869_000_000 if is_blackhole() else 616_000_000},
        id_fields=(),
    ),
]

EDIT_MESH_DEVICE_PARAMS = [
    preset_row(QwenImagePipeline, (2, 2), device=REQ_EXACT, config={"edit": True}, id_fields=()),
    preset_row(QwenImagePipeline, (2, 4), device=REQ_EXACT, config={"edit": True}, id_fields=()),
    preset_row(QwenImagePipeline, (4, 8), device=REQ_EXACT, config={"edit": True}, id_fields=()),
]
