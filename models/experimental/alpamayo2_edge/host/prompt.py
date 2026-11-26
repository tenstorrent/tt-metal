# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The driving prompt of one observation: token ids, M-RoPE positions and vision patches.

Follows the input preparation of NVlabs ``alpamayo2-edge`` (``helper.prepare_model_inputs``,
``chat_template.build_conversation``, ``models.utils.fuse_traj_tokens``) and the Cosmos3-Edge
processor's image-token expansion. The checkpoint's tokenizer renders the conversation with
its own chat template; frames are encoded by ``preprocessing.preprocess_frames``. The
reference and the TTNN model both run the prompt built here.

The prompt lists every frame, camera by camera and oldest first, as a camera name, a capture
time relative to the newest frame and the frame's image tokens. The ego history follows as
quantized per-step position deltas, then the navigation instruction and the task. The chat
template ends the prompt with an empty ``<think></think>``, after which the model writes its
reasoning.
"""

from dataclasses import dataclass

import torch

from models.experimental.alpamayo2_edge.config import PromptConfig, VisionConfig
from models.experimental.alpamayo2_edge.host.cameras import CAMERA_FRAME_COUNTS, CAMERA_NAMES
from models.experimental.alpamayo2_edge.host.mrope import mrope_position_ids
from models.experimental.alpamayo2_edge.host.preprocessing import preprocess_frames

DEFAULT_SYSTEM_PROMPT = "You are a driving assistant that generates safe and accurate actions."
DRIVING_TASK = (
    "Your task: output the chain-of-thought reasoning of the driving process, then output the future trajectory."
)
CLOSED_THINKING = "<think></think>"
IMAGE_PAD = "<|image_pad|>"
HISTORY_START, HISTORY_PAD, HISTORY_END = "<|traj_history_start|>", "<|traj_history|>", "<|traj_history_end|>"


@dataclass
class Observation:
    """One capture of every camera, in any frame order."""

    frames: torch.Tensor  # uint8 [n, 3, H, W]
    cameras: torch.Tensor  # int64 [n]
    timestamps_us: torch.Tensor  # int64 [n]
    # Ego positions at fixed steps, oldest first, in the ego frame of the newest one.
    ego_history_xyz: torch.Tensor  # float [history_steps, 3]
    nav_text: str
    # Ego rotations at the same steps; level and straight ahead when not given.
    ego_history_rot: torch.Tensor | None = None  # float [history_steps, 3, 3]

    def history_rotations(self) -> torch.Tensor:
        if self.ego_history_rot is not None:
            return self.ego_history_rot
        return torch.eye(3).expand(self.ego_history_xyz.shape[0], 3, 3)


@dataclass
class Prompt:
    input_ids: torch.Tensor  # int64 [S]
    position_ids: torch.Tensor  # int64 [3, S]
    # Offset of a generated token's M-RoPE position from its cache index (``mrope.decode_position``).
    rope_delta: int
    image_mask: torch.Tensor  # bool [S], the rows the vision tokens replace
    pixel_values: torch.Tensor  # float32 [num_patches, patch_dim], frames in prompt order
    grid_thw: torch.Tensor  # int64 [num_frames, 3]

    def __len__(self) -> int:
        return self.input_ids.shape[0]


def sort_frames(observation: Observation) -> Observation:
    """Frames by camera, then capture time: the order the prompt lists them in."""
    counts = dict(zip(*(t.tolist() for t in observation.cameras.unique(return_counts=True))))
    assert counts == CAMERA_FRAME_COUNTS, f"frames per camera {counts}, the driving profile needs {CAMERA_FRAME_COUNTS}"
    by_time = torch.argsort(observation.timestamps_us, stable=True)
    order = by_time[torch.argsort(observation.cameras[by_time], stable=True)]
    return Observation(
        frames=observation.frames[order],
        cameras=observation.cameras[order],
        timestamps_us=observation.timestamps_us[order],
        ego_history_xyz=observation.ego_history_xyz,
        nav_text=observation.nav_text,
        ego_history_rot=observation.ego_history_rot,
    )


def relative_time_labels(timestamps_us: torch.Tensor) -> list[str]:
    """``<t=-1.0s>`` per frame, relative to the last frame in prompt order."""
    labels = []
    for delta in (timestamps_us - timestamps_us[-1]).tolist():
        text = f"{delta / 1e6:.1f}"
        # Upstream formats with ``z.1f``, which needs Python 3.11; it prints -0.0 as 0.0.
        labels.append(f"<t={'0.0' if text == '-0.0' else text}s>")
    return labels


def conversation(observation: Observation, config: PromptConfig) -> list[dict]:
    """System and user messages of a sorted observation, with one image entry per frame."""
    content, previous = [], None
    for camera, label in zip(observation.cameras.tolist(), relative_time_labels(observation.timestamps_us)):
        if config.include_camera_ids and camera != previous:
            content.append({"type": "text", "text": CAMERA_NAMES[camera] + ": "})
        content.append({"type": "text", "text": label})
        content.append({"type": "image"})
        previous = camera
    content += [
        {"type": "text", "text": "\n"},
        {"type": "text", "text": HISTORY_START + HISTORY_PAD * config.tokens_per_history_traj + HISTORY_END},
        {"type": "text", "text": "\n"},
        {"type": "text", "text": "Navigation input is: " + observation.nav_text},
        {"type": "text", "text": "\n"},
        {"type": "text", "text": DRIVING_TASK},
    ]
    system = config.system_prompt if config.system_prompt is not None else DEFAULT_SYSTEM_PROMPT
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": content},
    ]


def history_tokens(ego_history_xyz: torch.Tensor, config: PromptConfig) -> torch.Tensor:
    """Token ids of the ego history: x, y, z of every step's position delta, each in one of
    ``history_vocab_size`` uniform bins."""
    assert ego_history_xyz.shape == (config.history_steps, 3), ego_history_xyz.shape
    delta = (ego_history_xyz[1:] - ego_history_xyz[:-1]).float()
    low, high = torch.tensor(config.history_xyz_min), torch.tensor(config.history_xyz_max)
    bins = ((delta - low) / (high - low) * (config.history_vocab_size - 1)).round().long()
    return bins.clamp(0, config.history_vocab_size - 1).flatten() + config.history_first_id


def expand_image_tokens(ids: torch.Tensor, image_token_id: int, tokens_per_image: list[int]) -> torch.Tensor:
    """Repeat each image's single placeholder token once per vision token of that image."""
    repeats = torch.ones_like(ids)
    placeholders = (ids == image_token_id).nonzero().flatten()
    assert len(placeholders) == len(
        tokens_per_image
    ), f"{len(placeholders)} placeholders, {len(tokens_per_image)} images"
    repeats[placeholders] = torch.tensor(tokens_per_image)
    return ids.repeat_interleave(repeats)


def build_prompt(observation: Observation, vision_config: VisionConfig, config: PromptConfig, tokenizer) -> Prompt:
    """The prompt of ``observation``, its frames reordered camera by camera, oldest first."""
    observation = sort_frames(observation)
    text = tokenizer.apply_chat_template(
        conversation(observation, config),
        tokenize=False,
        add_generation_prompt=True,
        add_vision_id=False,
        enable_thinking=False,
    )
    assert text.endswith(CLOSED_THINKING), "the chat template must end the generation prompt with an empty think block"
    assert text.count(IMAGE_PAD) == len(observation.frames), "one image placeholder per frame"
    pixel_values, grid_thw = preprocess_frames(observation.frames, observation.cameras, vision_config)
    ids = torch.tensor(tokenizer(text)["input_ids"])
    ids = expand_image_tokens(
        ids, config.image_token_id, (grid_thw.prod(-1) // vision_config.patches_per_token).tolist()
    )
    history = ids == config.history_pad_id
    assert int(history.sum()) == config.tokens_per_history_traj, int(history.sum())
    ids[history] = history_tokens(observation.ego_history_xyz, config)
    image_mask = ids == config.image_token_id
    positions, rope_delta = mrope_position_ids(image_mask, grid_thw, vision_config.spatial_merge_size)
    return Prompt(
        input_ids=ids,
        position_ids=positions,
        rope_delta=rope_delta,
        image_mask=image_mask,
        pixel_values=pixel_values,
        grid_thw=grid_thw,
    )
