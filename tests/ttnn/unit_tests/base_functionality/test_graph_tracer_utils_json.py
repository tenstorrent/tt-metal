# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import json

from ttnn.graph_tracer_utils import GraphTracerUtils


def test_serialized_graph_is_json_serializable_when_an_argument_is_unparsed():
    captured_graph = [
        {
            "params": {"name": "PermuteDeviceOperation"},
            "arguments": [
                "SmallVector<uint32_t, 4>(0, 2, 1, 3)",
                "Shape(storage=..., logical_shape={1, 1, 2048, 512})",
            ],
        }
    ]
    data = GraphTracerUtils.serialize_graph(captured_graph)
    arg = data["content"][0]["arguments"][1]["UnparsedElement"]
    assert isinstance(arg["error"], str)
    assert json.loads(json.dumps(data)) == data
