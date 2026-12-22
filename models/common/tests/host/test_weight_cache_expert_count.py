# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

from models.common.weight_cache import WEIGHT_CACHE_FORMAT_VERSION, build_cached_state_dict, marker_path


def test_build_cached_state_dict_reads_multi_digit_expert_indices(tmp_path):
    keys = [f"model.layers.0.block_sparse_moe.experts.{i}.w1.weight" for i in range(12)]
    marker_path(tmp_path).write_text(
        json.dumps(
            {
                "format_version": WEIGHT_CACHE_FORMAT_VERSION,
                "weights": {key: [[1, 1], "torch.float32"] for key in keys},
                "is_moe": True,
                "host_weights": [],
            }
        )
    )

    args = SimpleNamespace()
    state_dict = build_cached_state_dict(tmp_path, args=args, host={})

    assert args.num_experts == 12
    assert len(list(state_dict.keys())) == len(keys)
