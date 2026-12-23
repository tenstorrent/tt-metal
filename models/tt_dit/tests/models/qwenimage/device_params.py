# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from models.common.utility_functions import is_blackhole
from models.tt_dit.pipelines.qwenimage.pipeline_qwenimage import QwenImagePipeline
from models.tt_dit.utils.test import REQ_EXACT, preset_row

# (mesh_device, device_params, pipeline_config) rows, shared by the pipeline and performance tests. A row whose mesh
# the machine doesn't have skips itself, as does a shape this chip type has no preset for.
MESH_DEVICE_PARAMS = [
    preset_row(QwenImagePipeline, (2, 2), id="2x2", device=REQ_EXACT),
    preset_row(QwenImagePipeline, (2, 4), id="2x4", device=REQ_EXACT),
    preset_row(QwenImagePipeline, (4, 8), id="4x8", device=REQ_EXACT),
]

# DBCache traces the leading block and the epilogue separately from the remaining blocks: 1.1x the trace region
# (Blackhole 790 MB, Wormhole 2x4 110 MB and 4x8 560 MB).
DBCACHE_MESH_DEVICE_PARAMS = [
    preset_row(QwenImagePipeline, (2, 2), id="2x2", device={**REQ_EXACT, "trace_region_size": 869_000_000}),
    preset_row(
        QwenImagePipeline,
        (2, 4),
        id="2x4",
        device={**REQ_EXACT, "trace_region_size": 869_000_000 if is_blackhole() else 121_000_000},
    ),
    preset_row(
        QwenImagePipeline,
        (4, 8),
        id="4x8",
        device={**REQ_EXACT, "trace_region_size": 869_000_000 if is_blackhole() else 616_000_000},
    ),
]

# The edit checkpoints trace one spatial bucket per number of input images (up to 3 for Edit-2509 and 2511) instead of
# one per resolution. Measured on WH 2x4: Edit 95 MB, Edit-2509 187 MB. WH 4x8 is not measured.
EDIT_MESH_DEVICE_PARAMS = [
    preset_row(QwenImagePipeline, (2, 2), id="2x2", device=REQ_EXACT),
    preset_row(
        QwenImagePipeline,
        (2, 4),
        id="2x4",
        device={**REQ_EXACT, "trace_region_size": 790_000_000 if is_blackhole() else 200_000_000},
    ),
    preset_row(
        QwenImagePipeline,
        (4, 8),
        id="4x8",
        device={**REQ_EXACT, "trace_region_size": 790_000_000 if is_blackhole() else 600_000_000},
    ),
]
