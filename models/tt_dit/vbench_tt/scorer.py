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

# VBench's prompt-adherence dimensions: each scores only clips made from that dimension's VBench prompts.
PROMPT_SUITE_METRICS = ("object_class", "multiple_objects", "color", "spatial_relationship", "human_action")
VBENCH_METRICS = (
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "dynamic_degree",
    "imaging_quality",
    "temporal_flickering",
    "aesthetic_quality",
    "overall_consistency",
    *PROMPT_SUITE_METRICS,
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
    "temporal_flickering": (),
    "aesthetic_quality": ("aesthetic",),
    "overall_consistency": ("viclip",),
    "object_class": ("grit_det",),
    "multiple_objects": ("grit_det",),
    "color": ("grit",),
    "spatial_relationship": ("grit_det",),
    "human_action": ("umt",),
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
    # No model, so both backends do the same arithmetic. VBench sums float32 differences of BGR frames;
    # the scorer's are RGB, which reorders the float32 sum and moves the score by ~1e-7.
    "temporal_flickering": 1e-6,
    "aesthetic_quality": 0.002,
    "overall_consistency": 0.002,
    CLIP_SCORE: 0.25,
}

# The prompt-suite metrics check a clip against its VBench prompt's entry in VBench_full_info.json
# (``prompt_en``, ``dimension``, ``auxiliary_info``), so they score only clips made from those prompts. They
# run VBench's models (GRiT, UMT) on the CPU on every backend: neither is ported.
# Frames VBench samples per clip for them, evenly spaced.
PROMPT_SUITE_FRAMES = 16
# human_action: a Kinetics-400 class counts when its sigmoid score is at least this, among the top 5.
HUMAN_ACTION_THRESHOLD = 0.85

# VBench aesthetic_quality's batch of frames per CLIP call.
AESTHETIC_BATCH = 32
# VBench overall_consistency's frames per clip (ViCLIP's input length), sampled from the middle.
VICLIP_FRAMES = 8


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

    def _load_aesthetic(self):
        """VBench's aesthetic_quality: OpenAI CLIP ViT-L/14 and the LAION linear head on its features."""
        import clip
        from vbench.aesthetic_quality import get_aesthetic_model

        vit_path, head_dir = _submodules("aesthetic_quality")
        model, _ = clip.load(vit_path, device="cpu")
        return {"clip": model.eval(), "head": get_aesthetic_model(head_dir)}

    def _load_viclip(self):
        """VBench's overall_consistency: ViCLIP ViT-L/14 (video and text towers)."""
        import os

        from vbench.third_party.ViCLIP.simple_tokenizer import SimpleTokenizer
        from vbench.third_party.ViCLIP.viclip import ViCLIP
        from vbench.utils import CACHE_DIR

        tokenizer = SimpleTokenizer(os.path.join(CACHE_DIR, "ViCLIP/bpe_simple_vocab_16e6.txt.gz"))
        return ViCLIP(tokenizer=tokenizer, **_submodules("overall_consistency")).eval()

    def _load_grit(self, task=None):
        """VBench's GRiT ViT-B dense captioner (color), or its object detector (task="ObjectDet")."""
        from vbench.third_party.grit_model import DenseCaptioning

        model = DenseCaptioning(torch.device("cpu"))
        weight = _submodules("color" if task is None else "object_class")["model_weight"]
        if task is None:
            model.initialize_model(model_weight=weight)
        else:
            model.initialize_model_det(model_weight=weight)
        return model

    def _load_grit_det(self):
        return self._load_grit("ObjectDet")

    def _load_umt(self):
        """VBench's human_action: UMT ViT-L/16 fine-tuned on Kinetics-400, built as compute_human_action.
        Called directly rather than through timm.create_model, which in timm 1.x passes a cache_dir the
        builder does not take (VBench's own compute_human_action fails there). timm.create_model drops
        None arguments, so VBench's drop_block_rate=None is left out."""
        from vbench.third_party.umt.models.modeling_finetune import vit_large_patch16_224

        model = vit_large_patch16_224(
            pretrained=False,
            num_classes=400,
            all_frames=16,
            tubelet_size=1,
            use_learnable_pos_emb=False,
            fc_drop_rate=0.0,
            drop_rate=0.0,
            drop_path_rate=0.2,
            attn_drop_rate=0.0,
            use_checkpoint=False,
            checkpoint_num=16,
            use_mean_pooling=True,
            init_scale=0.001,
        )
        model.load_state_dict(torch.load(_submodules("human_action")[0], map_location="cpu"), strict=False)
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

    def aesthetic_clip(self, images):
        """(B, 3, 224, 224) -> (B, 768) CLIP ViT-L/14 image features, one batched call as VBench."""
        return self.load("aesthetic")["clip"].encode_image(images).float()

    def aesthetic_head(self, features):
        """(B, 768) unit-norm features -> (B,) LAION aesthetic scores (0-10); on the host for every backend."""
        return self.load("aesthetic")["head"](features).squeeze(dim=-1)

    def viclip_vision(self, video):
        """(1, T, 3, 224, 224) frames -> (1, 768) ViCLIP video features."""
        return self.load("viclip").encode_vision(video, test=True).float()

    def viclip_text(self, prompt):
        """A prompt -> (1, 768) ViCLIP text features; on the host for every backend (32 tokens, once)."""
        return self.load("viclip").encode_text(prompt).float()

    def open_clip_image(self, images):
        """(T, 3, 224, 224) -> (T, 512) image features, one frame per call as CLIPEncoder."""
        model = self.load("open_clip").model
        return torch.cat([model.encode_image(image[None]).float() for image in images])

    def open_clip_text(self, tokens):
        return self.load("open_clip").model.encode_text(tokens).float()

    def grit(self, frames, task="grit_det"):
        """GRiT captions per (H, W, 3) uint8 frame, as DenseCaptioning.run_caption_tensor, one frame per call."""
        model = self.load(task)
        return [model.run_caption_tensor(frame)[0] for frame in frames]

    def umt(self, video):
        """(1, 3, 16, 224, 224) normalized clip -> (1, 400) Kinetics-400 logits."""
        return self.load("umt")(video)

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

    def score(self, path, *, prompt=None, dimensions, info=None):
        """Scores for one clip. ``info`` is the clip's VBench prompt entry; a prompt-suite metric needs it,
        and VBench scores the prompt text against ``info["prompt_en"]``. A metric with no score for this
        clip (a prompt-suite metric for another dimension's prompt, or color when GRiT finds no such
        object) is left out."""
        video = Video(str(path))
        if info is not None:
            prompt = info["prompt_en"]
        scores = {}
        for metric in dimensions:
            if metric not in METRICS:
                raise ValueError(f"Unsupported metric {metric!r}; supported: {METRICS}")
            if metric in PROMPT_SUITE_METRICS:
                if info is None or metric not in info.get("dimension", ()):
                    continue
                with self._timed(metric):
                    value = getattr(self, metric)(video, info)
            else:
                with self._timed(metric):
                    value = getattr(self, metric)(video, prompt)
            if value is not None:
                scores[metric] = float(value)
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

    def temporal_flickering(self, video, prompt=None):
        """VBench's cal_score: 1 - the mean absolute difference of consecutive frames / 255. VBench means
        it for static scenes; on moving video it mostly measures motion."""
        import cv2

        frames = video.cv2_frames  # RGB; VBench reads BGR, the same values in another channel order
        diffs = [
            np.mean(cv2.absdiff(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)))
            for a, b in zip(frames[:-1], frames[1:])
        ]
        return (255.0 - float(np.mean(diffs))) / 255.0

    def aesthetic_quality(self, video, prompt=None):
        """VBench's laion_aesthetic: mean LAION aesthetic score / 10 over every frame."""
        from vbench.utils import clip_transform

        frames = video.decord_frames
        scores = []
        with torch.no_grad():
            for start in range(0, len(frames), AESTHETIC_BATCH):
                images = clip_transform(224)(frames[start : start + AESTHETIC_BATCH])
                features = F.normalize(self.models.aesthetic_clip(images), dim=-1, p=2)
                scores.append(self.models.aesthetic_head(features))
        return float(torch.cat(scores).mean() / 10)

    def overall_consistency(self, video, prompt):
        """VBench's overall_consistency: ViCLIP cosine similarity of 8 middle-sampled frames and the prompt."""
        from vbench.utils import clip_transform, read_frames_decord_by_fps

        if not prompt:
            raise ValueError("overall_consistency needs the prompt the clip was made from")
        images = clip_transform(224)(read_frames_decord_by_fps(video.path, num_frames=VICLIP_FRAMES, sample="middle"))
        key = ("viclip", prompt)
        with torch.no_grad():
            if key not in self._text_features:
                text = self.models.viclip_text(prompt)
                self._text_features[key] = text / text.norm(dim=-1, keepdim=True)
            vision = self.models.viclip_vision(images[None])
        vision = vision / vision.norm(dim=-1, keepdim=True)
        return float((vision @ self._text_features[key].T)[0, 0])

    # --- Embeddings for paired comparison --------------------------------------------------------
    def embed(self, path):
        """{"viclip": (768,) ViCLIP clip features as overall_consistency computes them, "clip": (T, 768)
        CLIP ViT-L/14 features of every frame as aesthetic_quality computes them}, both unnormalized."""
        from vbench.utils import clip_transform, read_frames_decord_by_fps

        from models.tt_dit.utils.torch_threads import cap_torch_threads_to_half_the_cpus

        video = Video(str(path))
        with self._timed("embed"), torch.no_grad(), cap_torch_threads_to_half_the_cpus():
            images = clip_transform(224)(
                read_frames_decord_by_fps(video.path, num_frames=VICLIP_FRAMES, sample="middle")
            )
            viclip = self.models.viclip_vision(images[None])[0]
            frames = video.decord_frames
            clip = torch.cat(
                [
                    self.models.aesthetic_clip(clip_transform(224)(frames[i : i + AESTHETIC_BATCH]))
                    for i in range(0, len(frames), AESTHETIC_BATCH)
                ]
            )
        return {"viclip": viclip.float(), "clip": clip.float()}

    # --- VBench prompt suite: does the clip show what its prompt asks for? --------------------------
    def _suite_frames(self, video):
        """PROMPT_SUITE_FRAMES evenly spaced (H, W, 3) uint8 RGB frames, shorter side cut to 720 if over 768."""
        import cv2
        from vbench.utils import load_video

        frames = load_video(video.path, num_frames=PROMPT_SUITE_FRAMES, return_tensor=False)
        h, w = frames.shape[1:3]
        if min(h, w) > 768:
            scale = 720.0 / min(h, w)
            frames = np.stack([cv2.resize(f, (int(scale * w), int(scale * h))) for f in frames])
        return list(frames)

    def object_class(self, video, info):
        """Share of frames where GRiT's top detection names the prompt's object."""
        target = info["auxiliary_info"]["object_class"]["object"]
        with torch.no_grad():
            captions = self.models.grit(self._suite_frames(video))
        return np.mean([bool(c) and target in set(c[0][2]) for c in captions])

    def multiple_objects(self, video, info):
        """Share of frames where GRiT's top detection names both of the prompt's objects."""
        a, b = (k.strip() for k in info["auxiliary_info"]["multiple_objects"]["object"].split(" and "))
        with torch.no_grad():
            captions = self.models.grit(self._suite_frames(video))
        return np.mean([bool(c) and a in set(c[0][2]) and b in set(c[0][2]) for c in captions])

    def color(self, video, info):
        """Among frames where GRiT captions the object with some colour, the share captioning the prompt's
        colour; None (no score) when no frame shows the object coloured."""
        from vbench.color import check_generate

        colour = info["auxiliary_info"]["color"]["color"]
        target = info["prompt_en"].replace("a ", "").replace("an ", "").replace(colour, "").strip()
        with torch.no_grad():
            captions = self.models.grit(self._suite_frames(video), task="grit")
        predictions = [[[c[0], c[2][0]] for c in frame] if frame else [["", ""]] for frame in captions]
        with_object, with_colour = check_generate(colour, target, predictions)
        return with_colour / with_object if with_object else None

    def spatial_relationship(self, video, info):
        """Mean over frames of VBench's position score for the best-placed pair of the prompt's objects."""
        from vbench.spatial_relationship import check_generate

        with torch.no_grad():
            captions = self.models.grit(self._suite_frames(video))
        predictions = [[[c[0], c[1]] for c in frame] for frame in captions]
        return float(
            np.mean(check_generate(info["auxiliary_info"]["spatial_relationship"]["spatial_relationship"], predictions))
        )

    def human_action(self, video, info):
        """1 if a top-5 Kinetics-400 class at or above HUMAN_ACTION_THRESHOLD is the prompt's action."""
        from vbench.human_action import build_dict
        from vbench.third_party.umt.datasets.video_transforms import CenterCrop, Compose, Normalize, Resize
        from vbench.third_party.umt.datasets.volume_transforms import ClipToTensor
        from vbench.utils import load_video

        label = info["prompt_en"].lower().split("person is ")[-1]
        transform = Compose(
            [
                Resize(256, interpolation="bilinear"),
                CenterCrop(size=(224, 224)),
                ClipToTensor(),
                Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        images = load_video(video.path, transform, num_frames=PROMPT_SUITE_FRAMES)
        with torch.no_grad():
            probs, indices = torch.topk(torch.sigmoid(self.models.umt(images[None])), 5, dim=1)
        classes = build_dict()
        found = [
            classes[str(i)]
            for p, i in zip(probs[0].tolist(), indices[0].tolist())
            if round(p, 4) >= HUMAN_ACTION_THRESHOLD
        ]
        return float(label in found)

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


def score_clip(video_path, *, prompt=None, dimensions, backend="cpu", info=None):
    """Bundle scorer (``vbench_bundle`` manifest ``scorer``): VBench scores for one clip."""
    from models.tt_dit.utils.torch_threads import cap_torch_threads_to_half_the_cpus

    with cap_torch_threads_to_half_the_cpus():
        return get_scorer(backend).score(video_path, prompt=prompt, dimensions=dimensions, info=info)


# A device backend must score every clip in one process that holds the device.
score_clip.in_process = lambda kwargs: kwargs.get("backend", "cpu") != "cpu"
