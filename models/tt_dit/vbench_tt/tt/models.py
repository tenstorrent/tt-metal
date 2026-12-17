# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""``TTModels``: scorer.TorchModels with the ported forward passes running on a Tenstorrent mesh.

Weights come from the same torch models VBench loads, so the CPU and device backends share one source
of truth. ``VBENCH_TT_MODELS`` (comma-separated, default all) picks which models run on the device;
the rest stay on the CPU, which lets one metric's port be checked at a time.
"""

from __future__ import annotations

import os
import time

from models.tt_dit.vbench_tt.scorer import TorchModels

PORTED = ("dino", "clip_vbench", "open_clip", "raft", "amt", "musiq", "aesthetic", "viclip")


class TTModels(TorchModels):
    device = "tt"

    def __init__(self, mesh=None, on_device=None):
        super().__init__()
        self._mesh = mesh
        env = os.environ.get("VBENCH_TT_MODELS")
        self.on_device = set(on_device or (env.split(",") if env else PORTED))
        unknown = self.on_device - set(PORTED)
        if unknown:
            raise ValueError(f"Not ported to TT: {sorted(unknown)}; ported: {PORTED}")
        self._tt = {}

    @property
    def mesh(self):
        if self._mesh is None:
            from .common import open_mesh

            start = time.perf_counter()
            self._mesh = open_mesh(trace_region_size=int(os.environ.get("VBENCH_TT_TRACE_REGION", 0)))
            self.load_s["mesh"] = time.perf_counter() - start
        return self._mesh

    def close(self):
        import ttnn

        if self._mesh is not None:
            self._tt.clear()
            ttnn.close_mesh_device(self._mesh)
            self._mesh = None

    def load(self, name):
        torch_model = super().load(name)
        if name in self.on_device and name not in self._tt:
            start = time.perf_counter()
            self._tt[name] = getattr(self, f"_port_{name}")(torch_model)
            self.load_s[name] = self.load_s.get(name, 0.0) + time.perf_counter() - start
        return torch_model

    def tt(self, name):
        self.load(name)
        return self._tt[name]

    # Ports: torch model -> device model.
    def _port_dino(self, model):
        from .vit_models import TTDino

        return TTDino(self.mesh, model)

    def _port_clip_vbench(self, model):
        from .vit_models import TTClipImage

        return TTClipImage(self.mesh, model.visual.float())

    def _port_open_clip(self, encoder):
        from .vit_models import TTClipImage, TTClipText

        return {"image": TTClipImage(self.mesh, encoder.model.visual), "text": TTClipText(self.mesh, encoder.model)}

    def _port_aesthetic(self, models):
        from .vit_models import TTClipImage

        return TTClipImage(self.mesh, models["clip"].visual.float())  # the LAION head stays on the host

    def _port_viclip(self, model):
        from .vit_models import TTViClipVision

        return TTViClipVision(self.mesh, model.vision_encoder)  # the text tower stays on the host

    def _port_raft(self, model):
        from .raft import TTRaft

        return TTRaft(self.mesh, model)

    def _port_amt(self, model):
        from .amt import TTAmt

        return TTAmt(self.mesh, model)

    def _port_musiq(self, model):
        from .musiq import TTMusiq

        return TTMusiq(self.mesh, model)

    # Forward passes: whole batches per call on the device.
    def dino(self, images):
        return self.tt("dino")(images) if "dino" in self.on_device else super().dino(images)

    def clip_vbench(self, images):
        return (
            self.tt("clip_vbench")(images.float()) if "clip_vbench" in self.on_device else super().clip_vbench(images)
        )

    def open_clip_image(self, images):
        return (
            self.tt("open_clip")["image"](images) if "open_clip" in self.on_device else super().open_clip_image(images)
        )

    def open_clip_text(self, tokens):
        return self.tt("open_clip")["text"](tokens) if "open_clip" in self.on_device else super().open_clip_text(tokens)

    def aesthetic_clip(self, images):
        if "aesthetic" not in self.on_device:
            return super().aesthetic_clip(images)
        return self.tt("aesthetic")(images.float()).float()

    def viclip_vision(self, video):
        return self.tt("viclip")(video.float()) if "viclip" in self.on_device else super().viclip_vision(video)

    def raft(self, image1, image2):
        return self.tt("raft")(image1, image2) if "raft" in self.on_device else super().raft(image1, image2)

    def amt(self, in0, in1, embt):
        return self.tt("amt")(in0, in1, embt) if "amt" in self.on_device else super().amt(in0, in1, embt)

    def musiq(self, frames):
        return self.tt("musiq")(frames) if "musiq" in self.on_device else super().musiq(frames)
