# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU reference for the LLaDA 1.5 device tests: the model's own code and weights on two fixed inputs.

LLADA_MODEL_DIR: a download of huggingface.co/GSAI-ML/LLaDA-1.5; callers are skipped when it is not set.
LLADA_CACHE_DIR: where reference outputs are kept (default ~/.cache/llada15-reference), about 0.6 GB per run.
"""

import functools
import hashlib
import importlib
import json
import os
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, fields
from pathlib import Path
from types import ModuleType

import pytest
import torch
from safetensors import safe_open
from transformers import PreTrainedTokenizerFast

INPUT_LENGTH = 512
GEN_LENGTH = 256
NUM_MASKED = 128
EXTRA_MASKINGS = range(10, 14)  # seeds
MASK_TOKEN_ID = 126336
EOS_TOKEN_ID = 126081  # also the pad token

SYSTEM_INSTRUCTION = (
    "You are a prompt writer for an image and video generation model. Rewrite the user's short idea as one detailed "
    "prompt in English: keep the subject, action and setting the user gave, and add concrete visual detail "
    "(appearance, environment, lighting, camera framing and movement, style, mood). Write one paragraph of 120 to 200 "
    "words. Reply with the prompt only."
)

PADDED_USER = "a lighthouse in a storm, cinematic"

PADDED_ANSWER = (
    "A tall white lighthouse with a weathered red lantern room stands on a jagged black cliff as a violent storm "
    "breaks over the sea. Huge waves crash against the rocks and throw white spray high into the air, while sheets of "
    "rain blow sideways across the frame. The sky is a churning mass of dark grey and blue clouds, split by a sudden "
    "fork of lightning that lights the wet stone walls for an instant. The warm golden beam of the lamp sweeps slowly "
    "through the mist, the only steady light in the scene. The camera begins low over the water, close to the breaking "
    "waves, then rises and circles the tower in one smooth aerial move, revealing the small keeper's cottage behind it "
    "with a single glowing window. Cinematic wide shot, anamorphic lens, deep contrast, cold teal shadows against warm "
    "amber light, fine film grain, realistic water and rain, dramatic and lonely mood."
)

# Longer than needed: trimmed to the number of words that makes the templated prompt exactly INPUT_LENGTH tokens.
FULL_USER = (
    "I would like a short video of an old library with floating books, and I have a fairly clear picture of it in my "
    "head, so let me describe it. The library is very large and very old, the kind of place you would find in a "
    "forgotten monastery in the mountains. The shelves are made of dark oak and go up so high that you cannot really "
    "see where they end, and there are narrow iron staircases and wooden ladders on wheels that lead to the upper "
    "galleries. It is late in the afternoon in autumn, and the sun comes in through one tall arched window on the left "
    "side, so there are long beams of light with dust moving slowly in them. The books are the important part. Dozens "
    "of them have left the shelves and are drifting through the air, some closed, some open with the pages turning by "
    "themselves, as if somebody invisible were reading them. They should move gently, like fish in an aquarium, never "
    "like birds, and they should not flap their covers. Most of them are bound in worn leather, brown and dark green "
    "and red, with faded gold letters on the spine. In the middle of the room there is a long reading table with a "
    "green glass lamp, an open notebook, a pair of round spectacles and a cup of tea that is still steaming. There is "
    "a young librarian too, a woman with short grey hair and a long blue coat, who stands at the foot of a ladder and "
    "reaches up to take one of the books out of the air. She is calm and a little amused, because for her this happens "
    "every day. I want the camera to start close to the pages of one open book, and then to move backwards slowly "
    "until we see the whole hall and understand how big it is. Please do not add any other people, any text on the "
    "screen, or any modern objects such as computers or electric signs. The style should be realistic, like a scene "
    "from an expensive fantasy film, with warm colours, soft shadows and a quiet, magical feeling. If it helps, think "
    "of the smell of old paper, the sound of a clock ticking somewhere far away, and the feeling of being the only "
    "visitor on a rainy weekday. The whole thing should last about ten seconds, and it would be good if the last "
    "moment could be used as a still picture for a poster, with some empty space near the top of the frame."
)

FULL_ANSWER = (
    "Inside a vast, ancient library, towering dark oak shelves rise into shadow, linked by narrow iron staircases and "
    "rolling wooden ladders. Late autumn sunlight pours through a tall arched window on the left, casting long golden "
    "beams filled with slowly drifting dust. Dozens of leather-bound books in brown, dark green and red float gently "
    "through the air like fish in an aquarium, some closed, others open with their pages turning by themselves. The "
    "camera starts close on the yellowed pages of one open book, then glides slowly backwards to reveal the immense "
    "hall. At the foot of a ladder, a young librarian with short grey hair and a long blue coat calmly reaches up to "
    "take a book out of the air, a faint smile on her face. Below, a long reading table holds a green glass lamp, an "
    "open notebook, round spectacles and a steaming cup of tea. Realistic fantasy film style, warm colours, soft "
    "shadows, shallow depth of field, quiet and magical mood, empty space near the top of the frame."
)


@dataclass
class Case:
    input_ids: torch.Tensor  # [1, 768]
    attention_mask: torch.Tensor | None  # [1, 768], 0 on padding
    masked: torch.Tensor  # bool [256], generated positions that hold the mask token


def model_dir() -> Path:
    path = os.environ.get("LLADA_MODEL_DIR")
    if not path:
        pytest.skip("LLADA_MODEL_DIR is not set")
    return Path(path)


def load_state(prefix: str = "") -> dict[str, torch.Tensor]:
    """Checkpoint tensors whose key starts with ``prefix``, without the prefix, in the stored dtype."""
    directory = model_dir()
    weight_map = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    keys_by_file = defaultdict(list)
    for key, file in weight_map.items():
        if key.startswith(prefix):
            keys_by_file[file].append(key)
    state = {}
    for file, keys in keys_by_file.items():
        with safe_open(directory / file, framework="pt") as tensors:
            state.update({key.removeprefix(prefix): tensors.get_tensor(key) for key in keys})
    return state


@functools.cache
def _modeling() -> ModuleType:
    """The model's own modeling_llada.py. Its relative imports need a parent package."""
    package = ModuleType("llada_reference_code")
    package.__path__ = [str(model_dir())]
    sys.modules[package.__name__] = package
    return importlib.import_module(f"{package.__name__}.modeling_llada")


def _model_config():
    """ModelConfig from config.json. Its init_device is "meta", so modules hold no memory until weights are loaded."""
    config_class = _modeling().ModelConfig
    values = json.loads((model_dir() / "config.json").read_text())
    return config_class(**{f.name: values[f.name] for f in fields(config_class) if f.name in values})


def _load_weights(module, prefix, dtype):
    state = {key: tensor.to(dtype) for key, tensor in load_state(prefix).items()}
    module.load_state_dict(state, strict=True, assign=True)
    return module.eval().requires_grad_(False)


def build_block(layer: int, dtype=torch.float32):
    """The model's own LLaDALlamaBlock with the weights of ``layer``. Returns (hidden, None) when called."""
    modeling = _modeling()
    block = modeling.LLaDALlamaBlock(layer, _model_config(), modeling.BufferCache())
    return _load_weights(block, f"model.transformer.blocks.{layer}.", dtype)


@functools.cache
def _tokenizer():
    return PreTrainedTokenizerFast.from_pretrained(model_dir())


def _encode(text):
    return _tokenizer()(text, add_special_tokens=False)["input_ids"]


def _encode_prompt(user):
    messages = [{"role": "system", "content": SYSTEM_INSTRUCTION}, {"role": "user", "content": user}]
    return _encode(_tokenizer().apply_chat_template(messages, add_generation_prompt=True, tokenize=False))


def _encode_full_prompt():
    words = FULL_USER.split(" ")
    for count in range(len(words), 0, -1):
        prompt = _encode_prompt(" ".join(words[:count]))
        if len(prompt) == INPUT_LENGTH:
            return prompt
    raise AssertionError(f"no trim of the user text gives {INPUT_LENGTH} tokens")


def _build_case(name, masking=None) -> tuple[Case, torch.Tensor]:
    """The case, and the 256 generated tokens before masking. ``masking``: seed of another choice of positions."""
    if name == "full":
        prompt, answer, seed = _encode_full_prompt(), _encode(FULL_ANSWER), 0
        attention_mask = None
    elif name == "padded":
        prompt, answer, seed = _encode_prompt(PADDED_USER), _encode(PADDED_ANSWER), 1
        num_pads = INPUT_LENGTH - len(prompt)
        prompt = [EOS_TOKEN_ID] * num_pads + prompt
        attention_mask = torch.ones(1, INPUT_LENGTH + GEN_LENGTH, dtype=torch.long)
        attention_mask[:, :num_pads] = 0
    else:
        raise ValueError(f"unknown case {name!r}")

    target = torch.tensor(answer + [EOS_TOKEN_ID] * (GEN_LENGTH - len(answer)))
    masked = torch.zeros(GEN_LENGTH, dtype=torch.bool)
    masked[torch.randperm(GEN_LENGTH, generator=torch.Generator().manual_seed(masking or seed))[:NUM_MASKED]] = True
    generated = target.masked_fill(masked, MASK_TOKEN_ID)
    input_ids = torch.cat([torch.tensor(prompt), generated])[None]
    assert input_ids.shape == (1, INPUT_LENGTH + GEN_LENGTH)
    return Case(input_ids, attention_mask, masked), target


def load_case(name, masking=None) -> Case:
    """Case "full" has 512 real prompt tokens and no attention mask; "padded" a short prompt left-padded to 512."""
    return _build_case(name, masking)[0]


def _cache_path(name, case, dtype):
    digest = hashlib.sha256()
    for file in ("modeling_llada.py", "config.json", "model.safetensors.index.json"):
        digest.update((model_dir() / file).read_bytes())
    for tensor in (case.input_ids, case.attention_mask, case.masked):
        digest.update(b"none" if tensor is None else tensor.numpy().tobytes())
    directory = Path(os.environ.get("LLADA_CACHE_DIR") or Path.home() / ".cache" / "llada15-reference")
    return directory / f"{name}_{str(dtype).removeprefix('torch.')}_{digest.hexdigest()[:12]}.pt"


def _save(result, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        torch.save(result, file)
    os.replace(file.name, path)


def _load_model(dtype):
    return _load_weights(_modeling().LLaDAModel(_model_config(), init_params=False), "model.", dtype)


@torch.no_grad()
def _forward(case, dtype):
    model = _load_model(dtype)
    last_block = []  # the model only returns the last hidden state after ln_f
    model.transformer.blocks[-1].register_forward_hook(lambda module, args, output: last_block.append(output[0]))
    output = model(case.input_ids, attention_mask=case.attention_mask, output_hidden_states=True)
    *block_inputs, final = output.hidden_states
    return {
        "hidden": torch.cat([*block_inputs, *last_block]).float(),
        "final": final[0].float(),
        "logits": output.logits[0, INPUT_LENGTH:].float().clone(),  # torch.save would store all rows of a view
    }


def run_reference(name, dtype=torch.float32) -> dict:
    """Outputs of one forward, computed in ``dtype`` and returned as float32.

    hidden: [33, 768, 4096], the input of each block, then the output of the last block before ln_f.
    final: [768, 4096], after ln_f.
    logits: [256, 126464], generated positions only.
    """
    case = load_case(name)
    path = _cache_path(name, case, dtype)
    if not path.exists():
        _save(_forward(case, dtype), path)
    return torch.load(path, weights_only=True, mmap=True)


@torch.no_grad()
def masked_logits(name, dtype=torch.float32) -> list[tuple[Case, torch.Tensor]]:
    """The case under each of EXTRA_MASKINGS, with the logits of its masked positions [128, 126464] as float32."""
    cases = [load_case(name, seed) for seed in EXTRA_MASKINGS]
    paths = [_cache_path(f"{name}-masked", case, dtype) for case in cases]
    if not all(path.exists() for path in paths):
        model = _load_model(dtype)
        for case, path in zip(cases, paths):
            logits = model(case.input_ids, attention_mask=case.attention_mask).logits[0, INPUT_LENGTH:]
            _save(logits[case.masked].float(), path)
    return [(case, torch.load(path, weights_only=True)) for case, path in zip(cases, paths)]
