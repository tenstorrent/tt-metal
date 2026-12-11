# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""VBench 0.1.5 per-clip metrics with persistent, swappable scoring models.

VBench loads each dimension's model inside ``compute_<dimension>`` on every call and decodes the video
once per dimension. ``Scorer`` loads each model once per process, decodes each video once per reader
(decord for the appearance metrics, OpenCV for the temporal ones, as VBench does), and encodes the CLIP
score's prompt once. The surrounding math (preprocessing, similarity, thresholds) is VBench's, so the
only difference between backends is the model forward pass:

- ``cpu``: VBench's own torch models, one frame or frame pair per call as VBench runs them, so scores
  match VBench.
- ``tt``: the same weights on a Tenstorrent mesh (``models.tt_dit.vbench_tt.tt``), whole batches per call.

Each backend is a ``Models`` object whose methods take and return torch tensors.
"""

from __future__ import annotations

import time
import typing
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

VBENCH_METRICS = (
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "dynamic_degree",
    "imaging_quality",
)
CLIP_SCORE = "clip_score"
METRICS = (*VBENCH_METRICS, CLIP_SCORE)

# Which model each metric runs, so a caller can load (and time) them up front.
METRIC_MODELS = {
    "subject_consistency": ("dino",),
    "background_consistency": ("clip_vbench",),
    "motion_smoothness": ("amt",),
    "dynamic_degree": ("raft",),
    "imaging_quality": ("musiq",),
    CLIP_SCORE: ("open_clip",),
}

# test_pipeline_wan.py's CLIP check: mean over this many evenly spaced frames.
CLIP_SCORE_FRAMES = 8

# How far a ``tt`` score may sit from the CPU reference on one clip: VBench's own scoring
# (models.tt_dit.utils.vbench.score_vbench) for the VBench metrics, the ``cpu`` backend for the CLIP
# score. Each leaves margin above the largest difference measured on the Wan2.2 reference clips at
# bf16. dynamic_degree is a yes/no answer, so it must match exactly.
SCORE_TOLERANCE = {
    "subject_consistency": 0.003,
    "background_consistency": 0.004,
    "motion_smoothness": 0.002,
    "dynamic_degree": 0.0,
    "imaging_quality": 0.002,
    CLIP_SCORE: 0.25,
}


def _submodules(dimension):
    from vbench.utils import init_submodules

    return init_submodules([dimension])[dimension]


class TorchModels:
    """VBench's CPU models, each loaded on first use. ``load_s`` records each model's load time."""

    device = "cpu"

    def __init__(self):
        torch.serialization.add_safe_globals([typing.OrderedDict])  # VBench 0.1.5 checkpoints
        self._models = {}
        self.load_s = {}

    def load(self, name):
        if name not in self._models:
            start = time.perf_counter()
            self._models[name] = getattr(self, f"_load_{name}")()
            self.load_s[name] = time.perf_counter() - start
        return self._models[name]

    # Loaders: exactly what each compute_<dimension> builds.
    def _load_dino(self):
        from models.tt_dit.utils.vbench import fetch_dino_hub_repo

        fetch_dino_hub_repo()  # so this load hits the cache, not the rate-limited GitHub API
        return torch.hub.load(**_submodules("subject_consistency")).eval()

    def _load_clip_vbench(self):
        import clip

        vit_path = _submodules("background_consistency")[0]
        model, _ = clip.load(vit_path, device="cpu")
        return model.eval()

    def _load_amt(self):
        from vbench.motion_smoothness import MotionSmoothness

        sub = _submodules("motion_smoothness")
        return MotionSmoothness(sub["config"], sub["ckpt"], "cpu").model

    def _load_raft(self):
        from easydict import EasyDict
        from vbench.dynamic_degree import DynamicDegree

        args = EasyDict(
            model=_submodules("dynamic_degree")["model"], small=False, mixed_precision=False, alternate_corr=False
        )
        return DynamicDegree(args, "cpu").model

    def _load_musiq(self):
        from pyiqa.archs.musiq_arch import MUSIQ

        model = MUSIQ(pretrained_model_path=_submodules("imaging_quality")["model_path"])
        model.training = False
        return model.eval()

    def _load_open_clip(self):
        from models.tt_dit.tests.dataset_eval.clip_encoder import CLIPEncoder

        return CLIPEncoder()

    # Forward passes, torch in and out.
    def dino(self, images):
        """(T, 3, H, W) normalized frames -> (T, 768) CLS features, one frame per call as VBench."""
        model = self.load("dino")
        return torch.cat([model(image[None]) for image in images])

    def clip_vbench(self, images):
        """(T, 3, 224, 224) -> (T, 512) image features, one batched call as VBench."""
        return self.load("clip_vbench").encode_image(images)

    def open_clip_image(self, images):
        """(T, 3, 224, 224) -> (T, 512) image features, one frame per call as CLIPEncoder."""
        model = self.load("open_clip").model
        return torch.cat([model.encode_image(image[None]).float() for image in images])

    def open_clip_text(self, tokens):
        return self.load("open_clip").model.encode_text(tokens).float()

    def open_clip_preprocess(self):
        return self.load("open_clip").preprocess

    def amt(self, in0, in1, embt):
        """Interpolated middle frames for (N, 3, H, W) frame pairs, one pair per call as VBench."""
        model = self.load("amt")
        return torch.cat(
            [model(a[None], b[None], embt, scale_factor=1.0, eval=True)["imgt_pred"] for a, b in zip(in0, in1)]
        )

    def raft(self, image1, image2):
        """Upsampled flow (N, 2, H, W) for (N, 3, H, W) frame pairs in [0, 255], one pair per call."""
        model = self.load("raft")
        return torch.cat([model(a[None], b[None], iters=20, test_mode=True)[1] for a, b in zip(image1, image2)])

    def musiq(self, frames):
        """(T, 3, H, W) frames in [0, 1] -> (T,) MUSIQ scores, one frame per call as VBench."""
        model = self.load("musiq")
        return torch.cat([model(frame[None]).reshape(1) for frame in frames])


@dataclass
class Video:
    """One clip, decoded once per reader VBench uses."""

    path: str
    _decord: torch.Tensor | None = None
    _cv2: list | None = None
    fps: float = 0.0

    @property
    def decord_frames(self):
        """(T, C, H, W) float frames with integer values in [0, 255], as vbench.utils.load_video."""
        if self._decord is None:
            from vbench.utils import load_video

            self._decord = load_video(self.path)
        return self._decord

    @property
    def cv2_frames(self):
        """RGB uint8 HWC frames, as MotionSmoothness / DynamicDegree get_frames."""
        if self._cv2 is None:
            import cv2

            video = cv2.VideoCapture(self.path)
            self.fps = video.get(cv2.CAP_PROP_FPS)
            frames = []
            while video.isOpened():
                ok, frame = video.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            video.release()
            if not frames:
                raise ValueError(f"Cannot read video: {self.path}")
            self._cv2 = frames
        return self._cv2


def _consistency(features):
    """VBench's per-video mean of (sim to previous + sim to first) / 2 over frames 1..T-1."""
    features = F.normalize(features.float(), dim=-1, p=2)
    total = 0.0
    for i in range(1, len(features)):
        sim_pre = max(0.0, F.cosine_similarity(features[i - 1 : i], features[i : i + 1]).item())
        sim_fir = max(0.0, F.cosine_similarity(features[0:1], features[i : i + 1]).item())
        total += (sim_pre + sim_fir) / 2
    return total / (len(features) - 1)


@dataclass
class Scorer:
    """Scores clips with persistent models. ``timings`` accumulates seconds per metric and step."""

    models: object = field(default_factory=TorchModels)
    timings: dict = field(default_factory=dict)
    _text_features: dict = field(default_factory=dict)

    @contextmanager
    def _timed(self, key):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.timings[key] = self.timings.get(key, 0.0) + time.perf_counter() - start

    def load(self, metrics):
        """Load the models ``metrics`` need, so a timed run does not count their load."""
        for metric in metrics:
            for name in METRIC_MODELS[metric]:
                self.models.load(name)

    def score(self, path, *, prompt=None, dimensions):
        video = Video(str(path))
        scores = {}
        for metric in dimensions:
            if metric not in METRICS:
                raise ValueError(f"Unsupported metric {metric!r}; supported: {METRICS}")
            with self._timed(metric):
                scores[metric] = float(getattr(self, metric)(video, prompt))
        return scores

    # --- VBench metrics ---------------------------------------------------------------------------
    def subject_consistency(self, video, prompt=None):
        from vbench.utils import dino_transform

        images = dino_transform(224)(video.decord_frames)
        with torch.no_grad():
            return _consistency(self.models.dino(images))

    def background_consistency(self, video, prompt=None):
        from vbench.utils import clip_transform

        images = clip_transform(224)(video.decord_frames)
        with torch.no_grad():
            return _consistency(self.models.clip_vbench(images))

    def imaging_quality(self, video, prompt=None):
        from vbench.imaging_quality import transform

        images = transform(video.decord_frames, "longer")
        with torch.no_grad():
            scores = self.models.musiq(images)
        return float(sum(float(s) for s in scores) / len(scores)) / 100.0

    def motion_smoothness(self, video, prompt=None):
        """MotionSmoothness.motion_score with VBench's CPU settings (scale 1, padding 16, one pass)."""
        import cv2
        from vbench.third_party.amt.utils.utils import InputPadder, check_dim_and_resize, img2tensor, tensor2img

        frames = video.cv2_frames
        inputs = check_dim_and_resize([img2tensor(frame) for frame in frames[0::2]])
        padder = InputPadder(inputs[0].shape, 16)
        inputs = padder.pad(*inputs)
        embt = torch.tensor(1 / 2).float().view(1, 1, 1, 1)
        with torch.no_grad():
            middle = self.models.amt(torch.cat(inputs[:-1]), torch.cat(inputs[1:]), embt)
        outputs = [inputs[0]]
        for pred, nxt in zip(middle, inputs[1:]):
            outputs += [pred[None], nxt]
        outputs = [tensor2img(out) for out in padder.unpad(*outputs)]
        diffs = [np.mean(cv2.absdiff(a, b)) for a, b in zip(frames[1::2], outputs[1::2])]
        return (255.0 - np.mean(np.array(diffs))) / 255.0

    def dynamic_degree(self, video, prompt=None):
        """DynamicDegree.infer: 1 if enough frame pairs (sampled at ~8 fps) have large RAFT flow."""
        from vbench.dynamic_degree import DynamicDegree
        from vbench.third_party.RAFT.core.utils_core.utils import InputPadder

        frames = video.cv2_frames
        interval = max(1, round(video.fps / 8))
        frames = [torch.from_numpy(f.astype(np.uint8)).permute(2, 0, 1).float()[None] for f in frames[::interval]]
        dynamic = DynamicDegree.__new__(DynamicDegree)  # for set_params / get_score / check_move only
        dynamic.set_params(frame=frames[0], count=len(frames))
        padder = InputPadder(frames[0].shape)
        padded = [padder.pad(f)[0] for f in frames]
        with torch.no_grad():
            flows = self.models.raft(torch.cat(padded[:-1]), torch.cat(padded[1:]))
        self.last_flow_magnitudes = [dynamic.get_score(img, flow[None]) for img, flow in zip(padded[:-1], flows)]
        return float(dynamic.check_move(self.last_flow_magnitudes))

    # --- CLIP score -------------------------------------------------------------------------------
    def clip_score(self, video, prompt):
        """test_pipeline_wan.py's check: mean CLIP similarity x100 over 8 evenly spaced frames."""
        import open_clip
        from PIL import Image

        frames = video.decord_frames
        indices = np.linspace(0, len(frames) - 1, min(CLIP_SCORE_FRAMES, len(frames)), dtype=int)
        preprocess = self.models.open_clip_preprocess()
        images = torch.stack(
            [preprocess(Image.fromarray(frames[i].permute(1, 2, 0).numpy().astype(np.uint8))) for i in indices]
        )
        with torch.no_grad():
            if prompt not in self._text_features:
                text = self.models.open_clip_text(open_clip.tokenize([prompt]))
                self._text_features[prompt] = text / text.norm(dim=-1, keepdim=True)
            image = self.models.open_clip_image(images)
        image = image / image.norm(dim=-1, keepdim=True)
        return float((image @ self._text_features[prompt].T).mean()) * 100.0


_SCORERS = {}


def get_scorer(backend="cpu"):
    """One ``Scorer`` per backend per process, so models stay loaded across clips."""
    if backend not in _SCORERS:
        if backend == "cpu":
            _SCORERS[backend] = Scorer(TorchModels())
        elif backend == "tt":
            from models.tt_dit.vbench_tt.tt.models import TTModels

            _SCORERS[backend] = Scorer(TTModels())
        else:
            raise ValueError(f"Unknown VBench backend {backend!r}")
    return _SCORERS[backend]


def close_scorer(backend):
    """Drop a backend's scorer and release what its models hold (for ``tt``, the mesh)."""
    scorer = _SCORERS.pop(backend, None)
    if scorer is not None and hasattr(scorer.models, "close"):
        scorer.models.close()


def score_clip(video_path, *, prompt=None, dimensions, backend="cpu"):
    """Bundle scorer (``vbench_bundle`` manifest ``scorer``): VBench scores for one clip."""
    from models.tt_dit.utils.torch_threads import cap_torch_threads_to_half_the_cpus

    with cap_torch_threads_to_half_the_cpus():
        return get_scorer(backend).score(video_path, prompt=prompt, dimensions=dimensions)


# A device backend must score every clip in one process that holds the device.
score_clip.in_process = lambda kwargs: kwargs.get("backend", "cpu") != "cpu"
