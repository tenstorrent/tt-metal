# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Device-free checks of the Blaze writer-to-producer contract."""

import json

import pytest

from models.demos.deepseek_v41_flash_d_p.tt.runners.reload_replicas import apply_replica_map


def contract():
    configs = []
    remote = []
    for name, width, writers in (("kv", 1024, [20, 21]), ("keys", 192, [20, 24])):
        configs.append(
            dict(
                name=name,
                layers=[20, 21, 24, 28],
                alloc=[20],
                of={21: 20, 24: 20, 28: 20},
                rows=32,
                ratio=1,
                record_bytes=32 * width,
            )
        )
        remote.append(
            dict(name=name, chunk_n_tokens=32, chunk_size_bytes=32 * width, producers={str(i): 20 for i in writers})
        )
    return configs, dict(version=1, configs=remote)


def test_independent_history_writers(tmp_path):
    configs, manifest = contract()
    path = tmp_path / "map.json"
    path.write_text(json.dumps(manifest))
    apply_replica_map(configs, [20, 21, 24, 28], path)
    assert [c["layers"] for c in configs] == [[20, 21], [20, 24]]
    assert [c["engine"] for c in configs] == [[0, 1], [0, 2]]
    assert [c["alloc"] for c in configs] == [[20], [20]]


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "kv"},
        {"chunk_n_tokens": 16},
        {"chunk_size_bytes": 32 * 1024},
        {"producers": {"24": 20}},
        {"producers": {"20": 20, "24": 24}},
        {"producers": {"20": 20, "99": 20}},
    ],
)
def test_bad_history_contract(tmp_path, bad):
    configs, manifest = contract()
    manifest["configs"][1].update(bad)
    path = tmp_path / "map.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        apply_replica_map(configs, [20, 21, 24, 28], path)
