# SPDX-License-Identifier: Apache-2.0
"""Optional HTTP sweep instrumentation. Only the final probe copies data off chip."""

from pathlib import Path

import torch

LAYERS = 28
# Timed standard sweep includes 5 x 16 completions of 128 tokens.
# Each multi-user step consumes at least two tokens. Include speculative
# trailing steps and page zero, the counter page.
PAGES = 1 + 5 * 16 * (128 + 2) // 2
WIDTH = 512
TRIGGER = Path("flush_routes")
ARTIFACT = Path("served_routes.pt")


def parse(blob):
    """Page zero holds one counter per layer. Detect overflow and partial writes."""
    data = blob.view(PAGES, LAYERS, WIDTH)
    count = int(data[0, 0, 0])
    if not 0 < count < PAGES or not (data[0, :, 0] == count).all():
        raise ValueError(f"Invalid or overflowing route counters {data[0, :, 0].tolist()}")
    records = data[1 : count + 1]
    if not (records[:, :, 16] == torch.arange(1, count + 1)[:, None]).all():
        raise ValueError("Missing step or layer")
    rows = records[:, 0, 17].clone()
    if not (records[:, :, 17] == rows[:, None]).all() or not set(rows.tolist()) <= {2, 4, 8, 16}:
        raise ValueError("Inconsistent batch")
    ids = records.view(count, LAYERS, 16, 32)[..., :10].clone()
    ids.masked_fill_(torch.arange(16)[None, None, :, None] >= rows[:, None, None, None], -1)
    return rows, ids.to(torch.int16)


class RouteObserver:
    def __init__(self, runtime, model):
        self.runtime = runtime
        self.tensor = runtime.zeros(PAGES * LAYERS, WIDTH)
        layers = [layer for kind, layer in zip(model.pattern, model.layers, strict=True) if kind == "E"]
        assert len(layers) == LAYERS
        for i, layer in enumerate(layers):
            layer.route_observer = (self.tensor.buffer_address(), i)

    def reset(self):
        self.runtime.put(self.tensor, torch.zeros(PAGES * LAYERS, WIDTH, dtype=torch.int32))
        self.runtime.sync()

    def checkpoint(self):
        if not TRIGGER.exists() or ARTIFACT.exists():
            return
        import ttnn

        self.runtime.sync()
        replicas = ttnn.get_device_tensors(self.tensor)
        assert len(replicas) == 4
        rows, ids = parse(ttnn.to_torch(replicas[0]))
        for replica in replicas[1:]:
            other_rows, other_ids = parse(ttnn.to_torch(replica))
            assert torch.equal(rows, other_rows) and torch.equal(ids, other_ids)
        torch.save(dict(rows=rows, ids=ids), ARTIFACT)
