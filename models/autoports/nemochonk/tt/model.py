# SPDX-License-Identifier: Apache-2.0
"""TP4 transformer ownership and replay bindings shared by the generator and layer tests."""

import os
import time
from pathlib import Path

import torch

import ttnn

from .attention import Attention
from .dense import BF16, Dense, Exchange, flat
from .mixer import GDP, Mixer
from .moe import MoE, MoeExchange
from .terminal import Embedding, Head


class Model:
    def __init__(self, mesh, ckpt, capacity, max_seq_len, *, cache_dir=None):
        assert tuple(mesh.shape) == (1, 4) and 1 <= capacity <= 16
        self.mesh = mesh
        self.capacity = capacity
        self.max_seq_len = max_seq_len
        if cache_dir is None:
            cache_dir = Path(os.environ["HF_HOME"]) / "tt-nemochonk" / "734979ee6f2e51b194a223139ce58b00f7a6dde2"
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        self.pattern = ckpt.config["hybrid_layer_pattern"]
        self.embedding = Embedding(mesh, ckpt)
        self.head = Head(mesh, ckpt)
        self.layers = []
        for i, kind in enumerate(self.pattern):
            print(f"loading {i:02d} {kind} after {time.monotonic()-start:.2f}s", flush=True)
            if kind == "M":
                layer = Mixer(mesh, ckpt, i, GDP, 4)
            elif kind == "*":
                layer = Mixer(mesh, ckpt, i, Attention, 3)
            elif kind == "-":
                layer = Dense(mesh, ckpt, i)
            else:
                assert kind == "E"
                layer = MoE(mesh, ckpt, i - 1, cache_dir)
            self.layers.append(layer)
        self.exchange = Exchange(mesh)
        self.moe_exchange = MoeExchange(mesh)
        self.residuals = [flat(mesh, 9) for _ in range(3)]
        ttnn.synchronize_device(mesh)
        print(f"model loaded in {time.monotonic()-start:.2f}s", flush=True)

    def allocate_kv_cache(self, pages, block_size):
        assert block_size == 32 and pages > 1

        def allocate(width):
            return ttnn.empty(
                [pages * block_size, width],
                layout=ttnn.ROW_MAJOR_LAYOUT,
                dtype=BF16,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        cache = {}
        for i, kind in enumerate(self.pattern):
            if kind == "*":
                cache[i] = (allocate(512), allocate(128), block_size)
            elif kind == "M":
                stage = self.layers[i].stage
                if self.capacity != 1:
                    stage.reset(torch.zeros(self.capacity, 24, 3, 704), torch.zeros(self.capacity, 24, 128, 64))
                cache[i] = (stage.history, stage.state)
        return cache

    def reset(self, cache):
        # Position zero reads an all-zero carry and overwrites both state tensors.
        # Attention never touches a position beyond the current causal prefix.
        ttnn.synchronize_device(self.mesh)

    def bind_decode(self, cache, tokens, positions, page_table, state_ids, batch):
        assert batch == 1
        res = self.residuals
        ops = [self.embedding.bind(tokens, res[0], batch)]
        dense_site = moe_site = 0
        for i, (kind, layer) in enumerate(zip(self.pattern, self.layers)):
            src = res[i % 3]
            dst = res[(i + 1) % 3]
            if kind == "E":
                run, _ = layer.bind(self.moe_exchange, moe_site, res[(i - 1) % 3], src, dst)
                moe_site = 1 - moe_site
            else:
                if kind == "*":
                    layer.stage.cache = (positions, page_table, *cache[i])
                elif kind == "M":
                    layer.stage.history, layer.stage.state = cache[i]
                    layer.stage.routing = (state_ids, positions)
                run, _, _ = layer.bind(self.exchange, dense_site, src, dst)
                dense_site = 1 - dense_site
            ops.append(run)
        project, logits = self.head.bind(res[len(self.layers) % 3], batch)
        ops.append(project)

        def step():
            for op in ops:
                op()

        return step, logits
