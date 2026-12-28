# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Conditional replay of the 1M suffix with teacher or device history. Never used in the model."""

import argparse
import json
import time
from pathlib import Path

import torch

from .compare import compare, replay
from .gpqa_stream import session
from .max_context import ATTENTION, Inputs
from .max_later import ROWS, TOTAL
from .max_mamba import unpack
from .max_reconstruct import load

START = TOTAL - ROWS
HISTORY = START // 128
NAMES = ("k", "v", "k_low", "v_low")


def encode(rows, name):
    """Convert true older K and V to the representation used by the serving kernels."""
    assert name in NAMES and rows.dtype == torch.float32
    assert rows.ndim == 3 and rows.shape[1:] == (2, 128) and len(rows) % 128 == 0
    out = torch.empty_like(rows, dtype=torch.bfloat16)
    for x, y in zip(rows.split(4096), out.split(4096), strict=True):
        if name.startswith("k"):
            groups = x.view(-1, 8)
            peak = groups.abs().amax(dim=1, keepdim=True)
            step = torch.exp2((torch.frexp(peak).exponent - 6).float().clamp_min(-126))
            high = (torch.round(groups / step).clamp_(-63, 63) * step).view_as(x)
        else:
            high = x.bfloat16().float()
        y.copy_(x - high if name.endswith("_low") else high)
    return out.transpose(0, 1).contiguous().view(2, -1, 128, 128)


def pack(history, state):
    """Invert max_mamba.unpack for the causal carry controls."""
    a = torch.cat([part.reshape(4, -1, 3) for part in history.split((4096, 1024, 1024), 1)], 1)
    h = a.reshape(4, 48, 32, 3).transpose(2, 3).reshape(4, -1)
    s = state.reshape(4, 32, 2, 16, 4, 2, 16).permute(0, 1, 4, 2, 5, 3, 6).reshape(4, -1)
    actual = unpack((h, s))
    assert torch.equal(actual[0], history) and torch.equal(actual[1], state)
    return h, s


def copy(mesh, target, data, *, tile=False):
    import ttnn

    assert data.shape[0] == 4 and list(data.shape[1:]) == list(target.shape)
    host = ttnn.from_torch(
        data.flatten(0, 1).contiguous(),
        layout=ttnn.TILE_LAYOUT if tile else ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )
    ttnn.copy_host_to_device_tensor(host, target)
    ttnn.synchronize_device(mesh)


class Intervention(Inputs):
    def attach(self, adapter, cache):
        from ..tt import attention

        self.adapter = adapter
        self.cache = cache
        self.model_tt = adapter.generator.model
        self.prefix = adapter.generator.prefix
        assert self.model_tt.capacity == 16
        assert attention.key_bits() == 5 and attention.qk_clip()
        assert set(ATTENTION) == attention.split_keys() == attention.split_values()
        self.slot = self.prefix.free.pop()
        self.key = self.gold["tokens"][:START].int().numpy().tobytes()
        self.prefix.saved[self.key] = self.slot
        self.prev = {}
        self.prev_state = None
        self.control = load(self.a.captures / "observed.pt")
        assert torch.equal(self.control, load(self.a.original))

    def seed(self, i, use_teacher):
        layer = self.model_tt.layers[i]
        if use_teacher:
            ref = load(self.a.later / f"boundary-{i}.pt")
            assert ref["count"] == ROWS
            before = pack(ref["history"], ref["state"])
        else:
            before = load(self.a.captures / f"state-{i}.pt")
        slots = self.model_tt.capacity + 2 + self.model_tt.prefix_slots
        for target, width, values in zip(layer["aux"][-2:], (96, 1024), before, strict=True):
            data = torch.zeros(4, slots, values.shape[1], dtype=values.dtype)
            data[:, self.slot].copy_(values)
            copy(self.model_tt.mesh, target, data.view(4, -1, width))

    def update(self, i, keys, values):
        wanted = (i in keys, i in values)
        if self.prev.get(i) == wanted:
            return
        capture = self.capture(i)
        # compare.replay uses physical page 1 for the first logical page.
        assert torch.equal(capture["table"].long().flatten(), torch.arange(1, TOTAL // 128 + 1))
        teacher = self.teacher_kv(i) if any(wanted) else None
        for j, (name, target) in enumerate(zip(NAMES, self.model_tt.layers[i]["aux"], strict=True)):
            part = j % 2
            if i in self.prev and self.prev[i][part] == wanted[part]:
                continue
            old = capture[name]
            assert old.shape[0] == 2 and old.dtype == torch.bfloat16
            pages = torch.zeros_like(old)
            older = encode(teacher[part][:START], name) if wanted[part] else old[:, 1 : 1 + HISTORY]
            assert older.shape == (2, HISTORY, 128, 128)
            pages[:, 1 : 1 + HISTORY].copy_(older)
            # The suffix is completely recomputed. Its cache rows, the null
            # page, and every spare page start cleared on each copied plane.
            copy(self.model_tt.mesh, target, pages.repeat_interleave(2, dim=0), tile=True)
        self.prev[i] = wanted
        print("updated", i, wanted, flush=True)

    def trial(self, label, keys=(), values=(), states=()):
        before = time.monotonic()
        for i, kind in enumerate(self.types):
            if kind == "linear_attention":
                if self.prev_state is None or (i in states) != (i in self.prev_state):
                    self.seed(i, i in states)
            if kind == "full_attention":
                self.update(i, keys, values)
        self.prev_state = states
        assert self.prefix.saved[self.key] == self.slot
        hits = self.prefix.hits
        start = time.monotonic()
        z = replay(self.adapter, self.cache, self.gold, 1024, restore=START)
        assert self.prefix.hits == hits + 1 and torch.isfinite(z).all()
        end = time.monotonic()
        if not keys and not values and not states:
            torch.testing.assert_close(z, self.control, rtol=0, atol=0)
        stats = compare(z, self.gold, aggregate=True)
        print(
            json.dumps(
                dict(
                    condition=label,
                    keys=list(keys),
                    values=list(values),
                    states=list(states),
                    exact=int((z == self.control).sum()),
                    load_s=start - before,
                    forward_s=end - start,
                    **stats,
                )
            ),
            flush=True,
        )


def experiments(args):
    d = Intervention(args)
    with session() as (adapter, cache):
        d.attach(adapter, cache)
        d.trial("control")
        if args.depth:
            for last in (5, 11, 12, 18, 19, 25, 26, 32, 33, 41, 42, 51):
                kv = tuple(i for i in ATTENTION if i <= last)
                layers = tuple(i for i in range(last + 1) if d.types[i] == "linear_attention")
                d.trial(f"history-through-{last}", kv, kv, layers)
        elif args.cluster:
            # Earlier full-KV runs showed a sharp increase across 14–18.
            # Check separately before and after substituting attention history.
            for name, kv in (("device", ()), ("teacher", ATTENTION)):
                for selected in ((), (14,), (16,), (18,), (14, 16), (14, 16, 18)):
                    suffix = "-".join(map(str, selected)) or "none"
                    d.trial(f"{name}-kv-states-{suffix}", kv, kv, selected)
        elif args.all_recurrent:
            layers = tuple(i for i, kind in enumerate(d.types) if kind == "linear_attention")
            assert len(layers) == 23
            for start, stop in ((0, 19), (19, 42), (42, 52)):
                selected = tuple(i for i in layers if start <= i < stop)
                d.trial(f"states-{start}-{stop-1}", states=selected)
            d.trial("all-states", states=layers)
            d.trial("all-history", ATTENTION, ATTENTION, layers)
            for i in layers:
                other = tuple(layer for layer in layers if layer != i)
                d.trial(f"all-except-state-{i}", ATTENTION, ATTENTION, other)
            d.trial("all-history-restored", ATTENTION, ATTENTION, layers)
            d.trial("all-kv", ATTENTION, ATTENTION)
        elif args.early:
            for last in (12, 26, 33):
                layers = [i for i in ATTENTION if i <= last]
                d.trial(f"through-{last}", layers, layers)
        else:
            states = [i for i in range(19, 42) if d.types[i] == "linear_attention"]
            for i in ATTENTION:
                d.trial(f"only-{i}", (i,), (i,))
            d.trial("all-values", (), ATTENTION)
            d.trial("all-kv", ATTENTION, ATTENTION)
            d.trial("all-kv-and-middle-states", ATTENTION, ATTENTION, states)
            d.trial("all-keys", ATTENTION)
            d.trial("middle-states", states=states)
        d.trial("control-restored")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("later", type=Path)
    p.add_argument("captures", type=Path)
    p.add_argument("original", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--depth", action="store_true", help="Restore both history types through increasing depths")
    mode.add_argument("--cluster", action="store_true", help="Isolate the states of layers 14, 16 and 18")
    mode.add_argument("--all-recurrent", action="store_true", help="Independent state groups and complete histories")
    mode.add_argument("--early", action="store_true", help="Cumulative controls through layer 33, before L42 is ready")
    torch.set_num_threads(3)
    experiments(p.parse_args())
