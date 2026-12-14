# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The routed-expert tensors the decode model and the prefill stack share (goal50/SHARED_EXPERTS.md step 3).

    shared = SharedLayers(mesh_device, layers=[1, 2, 3])     # format-2 files (prepare.py --order shared), each once
    shared.register()                                        # BEFORE the prefill stack is built: those layers' TtMoe
                                                             # run sliced on views of the tensors
    ... build the stack, capture its trace ...
    gate_up = shared.gate_up(layer)                          # the decode model's gate | up stream of a shared layer
    down = shared.down(layer)                                # its down stream, when decode reads the shared order too
    ...
    shared.close()                                           # registry cleared, tensors freed

What a layer of the list holds on a chip: ONE gate | up tensor [1, 1, 66 * 12288, 256] (116.8 MB) and one down tensor
[1, 1, 66 * 256, 6144] (58.4 MB), DRAM interleaved, BFP4. The decode program reads gate | up with the define
HY4_GATE_UP_SHARED and, with HY4_DOWN_SHARED, the down tensor too; without that define decode loads its own format-1
down stream and the down tensor here is the stack's alone. The defines are the program's: with one layer shared,
EVERY MoE layer's stream of that kind has to be in the shared order: ``own_stream(mesh_device, layer, kind)`` loads
a layer that is not shared from the same files (the decode side's own copy).

Every load checks the files' stamp and model record (prepare.py load_shared): by default the record must name the
run's checkpoint ($HY4_HF_MODEL); ``model=`` takes another record (prepare.py's docstring).

Diagnostic, off by default: HY4_SHARED_BFP8_LAYERS (layers and ranges, e.g. "16-51" or "16-33,40") loads those
layers of the list from the BFP8 container (prepare.py --dtype bfloat8_b) under HY4_SHARED_BFP8_STREAMS instead of
the BFP4 files: the prefill stack's sliced routed experts of those layers then run on BFP8 weights (the stock routed
op; the ``unit`` trim refuses them). The decode program reads BFP4 only, so ``gate_up`` / ``down`` of such a layer
raise: a model with a decode side cannot be built with it. Unset: everything as before."""

from __future__ import annotations

import os

import ttnn

from . import prepare

SPLIT = "tp8g4"
ROOT = os.environ.get("HY4_SHARED_STREAMS", "generated/hy4_preview/weights/moe_shared")
KINDS = ("gate_up", "down")
DEFINES = {"gate_up": ("HY4_GATE_UP_SHARED", "1"), "down": ("HY4_DOWN_SHARED", "1")}
BFP8_LAYERS_ENV, BFP8_ROOT_ENV = "HY4_SHARED_BFP8_LAYERS", "HY4_SHARED_BFP8_STREAMS"


def layer_set(value: str) -> set:
    """ "16-51,60" -> {16, ..., 51, 60}."""
    out = set()
    for part in (v.strip() for v in value.split(",")):
        if part:
            lo, _, hi = part.partition("-")
            out |= set(range(int(lo), int(hi or lo) + 1))
    return out


def bfp8_layers(layers) -> tuple:
    """(layers of ``layers`` read from the BFP8 container, its root): HY4_SHARED_BFP8_LAYERS / _STREAMS (the module
    docstring); ((), None) when unset. Every named layer must be in ``layers`` (no silent no-op)."""
    value = os.environ.get(BFP8_LAYERS_ENV, "").strip()
    if not value:
        return (), None
    named, root = layer_set(value), os.environ.get(BFP8_ROOT_ENV, "")
    assert root, f"{BFP8_LAYERS_ENV}={value} needs {BFP8_ROOT_ENV} (the BFP8 container's directory)"
    assert named <= set(layers), f"{BFP8_LAYERS_ENV}: layers {sorted(named - set(layers))} are not shared layers"
    return tuple(sorted(named)), root


def own_stream(mesh_device, layer, kind="gate_up", root=None, split=SPLIT, model="backbone"):
    """A layer's stream of ``kind`` in the shared order as a mesh tensor of the caller's own (a layer the prefill
    stack does not share, in a program built with the kind's define)."""
    return prepare.load_shared(mesh_device, root or ROOT, layer, split, kinds=(kind,), model=model)[kind]


class SharedLayers:
    """The shared tensors of ``layers`` (checkpoint layer numbers = the stack's global layer indices), loaded once."""

    def __init__(self, mesh_device, layers, root=None, split=SPLIT, kinds=KINDS, model="backbone"):
        self.mesh_device, self.split, self.root = mesh_device, split, root or ROOT
        self.layers = sorted({int(layer) for layer in layers})
        self.routed = prepare.container_stamp(split)["routed_entries"]
        self.bfp8, self.root_bfp8 = bfp8_layers(self.layers)
        self.tensors = {
            layer: (
                prepare.load_shared(
                    mesh_device, self.root_bfp8, layer, split, kinds=tuple(kinds), model=model, dtype="bfloat8_b"
                )
                if layer in self.bfp8
                else prepare.load_shared(mesh_device, self.root, layer, split, kinds=tuple(kinds), model=model)
            )
            for layer in self.layers
        }
        if self.bfp8:
            from loguru import logger

            logger.warning(f"HY4_BFP8 routed experts of layers {list(self.bfp8)} in BFP8 from {self.root_bfp8}")
        self._registered = False

    def __contains__(self, layer) -> bool:
        return int(layer) in self.tensors

    def _decode_side(self, layer):
        assert int(layer) not in self.bfp8, f"layer {layer} holds BFP8 experts ({BFP8_LAYERS_ENV}): decode reads BFP4"
        return self.tensors[int(layer)]

    def gate_up(self, layer):
        return self._decode_side(layer)["gate_up"]

    def down(self, layer):
        return self._decode_side(layer)["down"]

    def bytes_per_chip(self) -> int:
        """DRAM a chip the tensors take."""
        return sum(
            int(t.shape[-2]) * int(t.shape[-1]) // 1024 * (1088 if t.dtype == ttnn.bfloat8_b else 576)
            for ts in self.tensors.values()
            for t in ts.values()
        )

    def register(self) -> None:
        """The prefill stack built after this runs these layers' routed experts sliced on views of the tensors
        (models/demos/deepseek_v3_d_p/tt/hy4/shared_experts.py; tt_prefill_block.py reads the registry)."""
        from models.demos.deepseek_v3_d_p.tt.hy4 import shared_experts as stack

        for layer, t in self.tensors.items():
            assert "down" in t, "the stack reads a sliced layer's down weights through views too"
            stack.register(layer, stack.SharedExpertTensors(t["gate_up"], t["down"], routed=self.routed))
        self._registered = True

    def close(self) -> None:
        if self._registered:
            from models.demos.deepseek_v3_d_p.tt.hy4 import shared_experts as stack

            stack.clear()
            self._registered = False
        for ts in self.tensors.values():
            for t in ts.values():
                ttnn.deallocate(t)
        self.tensors = {}
