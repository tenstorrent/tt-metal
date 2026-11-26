# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge on device: the vision-language model up to the chain of thought, and the whole
model, which plans a trajectory from it with the action expert.

The host builds the prompt (``host/prompt.py``). ``generate`` draws the chain of thought on device
(``tt/text/sampling.py``); ``decode`` takes a token from the host and returns the next token's
logits, as the reference's ``decode`` does, for ``host/generation.py`` to draw from.
The device runs the vision tower, puts its tokens in the prompt's image rows, prefills the
language model and decodes one token per step, prefill and decode each from a trace. Every
input is written to the device before the device work it feeds starts, so neither the prefill
nor a decode step waits on the host.

``plan`` then runs the action expert's flow from a third trace over the same caches, which writes only
their last ``n_waypoints`` rows, and decodes its actions into a trajectory on the host
(``host/trajectory.py``).
"""

import torch

from models.experimental.alpamayo2_edge.config import (
    ActionConfig,
    ActionSpaceConfig,
    PromptConfig,
    TextConfig,
    VisionConfig,
)
from models.experimental.alpamayo2_edge.host.expert_inputs import expert_cache_start, flow_noise
from models.experimental.alpamayo2_edge.host.generation import (
    MAX_NEW_TOKENS,
    TEMPERATURE,
    TOP_P,
    Generation,
    sample,
)
from models.experimental.alpamayo2_edge.host.mrope import decode_position
from models.experimental.alpamayo2_edge.host.prompt import Prompt
from models.experimental.alpamayo2_edge.host.trajectory import Plan, action_to_trajectory
from models.experimental.alpamayo2_edge.tt.expert.model import TtActionExpert
from models.experimental.alpamayo2_edge.tt.expert.traced_flow import TtTracedFlow
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import MAX_CACHE_LEN, prefill_rows
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope
from models.experimental.alpamayo2_edge.tt.text.sampling import TtTokenSampler
from models.experimental.alpamayo2_edge.tt.text.traced_decode import TtTracedDecode
from models.experimental.alpamayo2_edge.tt.traced_prefill import TtTracedPrefill
from models.experimental.alpamayo2_edge.tt.vision.model import TtVisionTower
from models.experimental.alpamayo2_edge.weights import (
    expert_state_dicts,
    load_hf_config,
    text_state_dicts,
    vision_state_dicts,
)


class TtVisionLanguageModel:
    """``generate`` a prompt's chain of thought on device, or ``prefill`` it and ``decode`` the host's
    tokens one by one; the next prompt starts over in the same KV cache. Used as a context manager, it
    frees its traces and prefill inputs on exit.

    The prefill (``TtTracedPrefill``) and the decode step (``TtTracedDecode``) each own their device
    inputs and replay a trace; this class keeps the KV cache position between them::

        model.generate(prompt) -> the chain of thought, drawn on device
        model.prefill(prompt) -> first logits; model.decode(token) -> next logits
    """

    def __init__(
        self,
        device,
        vision_config: VisionConfig,
        text_config: TextConfig,
        visual_state_dict: dict,
        projector_state_dict: dict,
        text_state_dict: dict,
        lm_head_state_dict: dict,
        prompt_config: PromptConfig,
        max_cache_len: int = MAX_CACHE_LEN,
    ):
        """``prompt_config`` gives the ids ``generate`` masks out and stops at."""
        self.device = device
        self.vision_config = vision_config
        self.text_config = text_config
        self.max_cache_len = max_cache_len
        self.vision = TtVisionTower(device, vision_config, visual_state_dict, projector_state_dict)
        self.language_model = TtLanguageModel(device, text_config, text_state_dict, lm_head_state_dict, max_cache_len)
        # A prompt's rope delta is at most zero (an image advances the position by max(h, w), no more
        # than its h * w tokens), so a table of max_cache_len positions covers every cache index.
        self.rope = TtDecodeRope(device, text_config, max_cache_len)
        self.prompt_config = prompt_config
        sampler = TtTokenSampler(device, prompt_config, self.language_model.vocab)
        self.decode_step = TtTracedDecode(device, self.language_model, self.rope, sampler)
        self.prefill_step = TtTracedPrefill(device, self.vision, self.language_model, text_config)
        # Traces released whenever the prefill reallocates its inputs, which their replays would overwrite.
        self.later_traces = [self.decode_step]
        self.next_index = None
        self.rope_delta = None

    @classmethod
    def from_checkpoint(cls, device, vision_config: VisionConfig, text_config: TextConfig, **kwargs):
        """The model on the checkpoint's weights and prompt config, down to the configs' layer counts."""
        return cls(
            device,
            vision_config,
            text_config,
            *vision_state_dicts(vision_config),
            *text_state_dicts(text_config),
            PromptConfig.from_hf_config(load_hf_config()),
            **kwargs,
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()

    def add_later_trace(self, step):
        """Releases ``step``, a trace over this model's caches, with the decode step whenever the prefill
        reallocates its inputs. ``step``'s own inputs must already be allocated, before any trace here is
        captured, so that no replay overwrites them."""
        assert not any(
            trace.captured for trace in (self.prefill_step.trace, self.decode_step.trace)
        ), "add later traces before the model captures any"
        self.later_traces.append(step)

    def prefill(self, prompt: Prompt) -> torch.Tensor:
        """Fills the KV cache with ``prompt`` and makes ``decode`` continue it; returns the next
        token's logits ``[vocab]``."""
        assert (
            prefill_rows(len(prompt)) <= self.max_cache_len
        ), f"a {len(prompt)}-token prompt does not fit {self.max_cache_len} cache rows"
        if self.prefill_step.needs_new_inputs(prompt):
            for step in self.later_traces:
                step.release()
        self.next_index = self.rope_delta = None
        logits = self.prefill_step(prompt)
        self.next_index = len(prompt)
        self.rope_delta = prompt.rope_delta
        return logits

    def decode(self, token: int) -> torch.Tensor:
        """Appends ``token`` to the KV cache; returns the next token's logits ``[vocab]``."""
        return self.decode_and_draw(token)[0]

    def decode_and_draw(self, token: int) -> tuple[torch.Tensor, int]:
        """``decode``, also returning the most likely allowed token, drawn on device from the logits as
        ``generate`` draws at temperature 0."""
        return self._decode_step(seed=0, temperature=0, top_p=1.0, token=token, read_logits=True)

    def generate(
        self,
        prompt: Prompt,
        *,
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = TEMPERATURE,
        top_p: float = TOP_P,
        seed: int = 0,
    ) -> Generation:
        """Prefills ``prompt`` and draws its chain of thought as ``host/generation.generate`` does, until
        ``<|traj_future_start|>`` or ``max_new_tokens``; every drawn token is decoded, so the cache holds
        the prompt and all of them. The first token is drawn on the host from the prefill's logits, the
        rest on device, where each step leaves its token for the next (``TtTokenSampler``); the logits
        stay there, so the returned ``Generation`` has none."""
        assert max_new_tokens >= 1, "generate draws at least one token"
        config = self.prompt_config
        generator = torch.Generator().manual_seed(seed)
        tokens = [sample(self.prefill(prompt), config, generator, temperature, top_p)]
        # Only the first step takes its token from the host; later steps read the one the step before
        # drew on device.
        host_token = tokens[0]
        while True:
            step_seed = int(torch.randint(0, 2**31, (1,), generator=generator))
            _, drawn = self._decode_step(seed=step_seed, temperature=temperature, top_p=top_p, token=host_token)
            host_token = None
            if tokens[-1] == config.future_start_id or len(tokens) == max_new_tokens:
                return Generation(tokens=tokens, logits=[], finished=tokens[-1] == config.future_start_id)
            tokens.append(drawn)

    def _decode_step(self, **kwargs) -> tuple[torch.Tensor | None, int]:
        assert self.next_index is not None, "prefill a prompt first"
        assert self.next_index < self.max_cache_len, f"the {self.max_cache_len}-row KV cache is full"
        out = self.decode_step(self.next_index, decode_position(self.next_index, self.rope_delta), **kwargs)
        self.next_index += 1
        return out

    def release(self):
        """Frees every trace and the prefill inputs."""
        self.prefill_step.release()
        for step in self.later_traces:
            step.release()


class TtAlpamayo2Edge:
    """The whole model: ``plan`` draws a prompt's chain of thought (``TtVisionLanguageModel``), runs the action
    expert's flow over the language model's cache of it (``TtTracedFlow``), and decodes the actions into a
    trajectory on the host (``host/trajectory.py``). Used as a context manager, it frees every trace on exit.
    """

    def __init__(
        self,
        vlm: TtVisionLanguageModel,
        expert_config: TextConfig,
        action_config: ActionConfig,
        action_space_config: ActionSpaceConfig,
        expert_weights: tuple[dict, dict, dict],
    ):
        """``expert_weights`` are ``weights.expert_state_dicts``. Built before ``vlm`` captures any trace: the
        flow allocates its inputs here."""
        self.vlm = vlm
        self.action_config = action_config
        self.action_space_config = action_space_config
        expert = TtActionExpert(vlm.device, expert_config, action_config, *expert_weights)
        self.flow = TtTracedFlow(vlm.device, expert, expert_config, action_config, vlm.language_model.caches)
        vlm.add_later_trace(self.flow)
        self.max_chain_rows = expert_cache_start(vlm.max_cache_len, action_config.n_waypoints)

    @classmethod
    def from_checkpoint(cls, device, vision_config: VisionConfig, text_config: TextConfig, **kwargs):
        """The model on the checkpoint's weights and configs, down to ``text_config``'s layer count for both
        the language model and the expert, whose layers read the language model's caches."""
        hf_config = load_hf_config()
        expert_config = TextConfig.expert_from_hf_config(hf_config, text_config.num_hidden_layers)
        return cls(
            TtVisionLanguageModel.from_checkpoint(device, vision_config, text_config, **kwargs),
            expert_config,
            ActionConfig.from_hf_config(hf_config),
            ActionSpaceConfig.from_hf_config(hf_config),
            expert_state_dicts(expert_config),
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()

    def plan(
        self,
        prompt: Prompt,
        history_xyz: torch.Tensor,
        history_rot: torch.Tensor,
        *,
        max_new_tokens: int = MAX_NEW_TOKENS,
        temperature: float = TEMPERATURE,
        top_p: float = TOP_P,
        seed: int = 0,
    ) -> Plan:
        """The trajectory after ``prompt``, whose ego history ``[T, 3]``, ``[T, 3, 3]`` is in the t0 frame,
        ``action_space_config.dt`` apart. The chain of thought must reach ``<|traj_future_start|>``, the
        expert's anchor, as upstream requires, and end below the expert's cache rows. ``seed`` seeds the chain
        of thought and, separately, the flow's noise."""
        if len(prompt) + max_new_tokens > self.max_chain_rows:
            raise ValueError(
                f"a {len(prompt)}-token prompt and {max_new_tokens} new tokens may reach the expert's cache rows "
                f"at {self.max_chain_rows}"
            )
        chain = self.vlm.generate(
            prompt, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, seed=seed
        )
        if not chain.finished:
            raise ValueError(f"the chain of thought did not reach the expert's anchor in {max_new_tokens} tokens")
        # Every drawn token, the anchor too, is in the cache after the prompt.
        prefix_len = len(prompt) + len(chain.tokens)
        actions = self.flow(flow_noise(self.action_config, seed), prefix_len, prompt.rope_delta)
        xyz, rotations = action_to_trajectory(actions, history_xyz, history_rot, self.action_space_config)
        return Plan(chain_of_thought=chain, actions=actions, xyz=xyz, rotations=rotations)

    def release(self):
        """Frees every trace, the flow's among them, and the prefill inputs."""
        self.vlm.release()
