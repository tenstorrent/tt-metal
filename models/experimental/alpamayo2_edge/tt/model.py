# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Alpamayo 2 Edge driving inference on device: vision tower and LM prefill -> CoT decode -> expert flow ->
trajectory.

The chain of thought (CoT) ends at the anchor, ``cfg.tokens.future_start``: the expert's action tokens
follow it and attend over the cache up to and including it.

Each stage replays a trace: the prefill (``TtTracedPrefill``), one decode step (``TtTracedDecode``) and
the expert's whole flow (``TtTracedFlow``). The host writes a prompt's inputs, the sampling seed, the decode
positions and the flow's noise before the prefill starts. Every token of the chain of thought is then drawn
on device (``TtTokenSampler``, which also advances its seed), the anchor in place of the draw that reaches
the cap, and stays there as the next step's input; each step advances the cache index and rotary positions
on device (``TtDecodePositions``), where the flow reads them. The host reads the drawn tokens back, a step
behind the device, only to stop at the anchor. A forced chain of thought is written to the step's input
instead. ``action_to_traj`` runs on the host.

A draft of the chain of thought, such as a stream's previous one, is decoded by the prefill after the prompt and
checked there on device. The prefill advances the decode positions past the draft tokens it keeps, and the decode
steps start there; the host reads the prefill's draws to know how many steps to launch.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, replace

import torch

from models.experimental.alpamayo2_edge.common.action import action_to_traj
from models.experimental.alpamayo2_edge.common.config import Alpamayo2EdgeConfig, load_config, resolve_model_dir
from models.experimental.alpamayo2_edge.common.inputs import ModelInputs
from models.experimental.alpamayo2_edge.tt.expert.inputs import TtExpertInputs, expert_cache_start
from models.experimental.alpamayo2_edge.tt.expert.model import TtActionExpert
from models.experimental.alpamayo2_edge.tt.expert.traced_flow import TtTracedFlow
from models.experimental.alpamayo2_edge.tt.frame_store import FrameKeys
from models.experimental.alpamayo2_edge.tt.model_config import Precision, precision_from_env
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import MAX_CACHE_LEN, prefill_rows
from models.experimental.alpamayo2_edge.tt.positions import TtDecodePositions
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope
from models.experimental.alpamayo2_edge.tt.text.sampling import TtTokenSampler
from models.experimental.alpamayo2_edge.tt.trace import PendingTokens
from models.experimental.alpamayo2_edge.tt.traced_decode import TtTracedDecode
from models.experimental.alpamayo2_edge.tt.traced_prefill import FramePlan, TtTracedPrefill, prompt_len
from models.experimental.alpamayo2_edge.tt.vision.model import TtVisionTower

# The default cap on sampled CoT tokens; past it the device draws the anchor as the next token. It bounds the
# decode steps per decision. The official capture keeps upstream's larger MAX_NEW_TOKENS.
COT_CAP = 8
# The most draft tokens a prefill checks: a chain of thought at the default cap, its anchor included.
DRAFT_TOKENS = COT_CAP + 1
# Euler steps of the flow; the checkpoint's config runs 10. Halving them halves the flow's device time and keeps the
# trajectories within the accuracy the model is held to.
FLOW_STEPS = 5
# Frame store slots: the six cameras' newest frames of the last 24 ticks. A stream asks again for frames up to its
# longest offset, 2 s or 20 ticks, back, and the store gives a new frame the slot written longest ago among the frames
# the prompt does not list. Slots for 21 ticks hold the 2 s only while every tick writes six frames: the first ticks
# write more, the front cameras' 2 s frames age out, and each tick re-encoding them writes eight, which ages out the
# next ones, so a stream at exact offsets stays at eight frames a tick. Three ticks of slack let it settle at six.
FRAME_STORE_SLOTS = 6 * 24


@dataclass
class Prediction:
    xyz: torch.Tensor  # [1, n_waypoints, 3]
    rot: torch.Tensor  # [1, n_waypoints, 3, 3]
    cot_tokens: torch.Tensor  # [1, T], ending with the anchor
    actions: torch.Tensor  # [1, n_waypoints, 2] normalized (accel, curvature)


@dataclass
class TtRun:
    prediction: Prediction
    # [1, T, vocab]: the logits each forced CoT token follows, with `read_cot_logits`.
    cot_logits: torch.Tensor | None
    # Wall seconds from the prompt's first write to the trajectory on the host.
    seconds: float


class Alpamayo2EdgeTT:
    """The Alpamayo 2 Edge driving model on one device, one trajectory per prompt.

    Build it with `from_pretrained(device)` and call `infer` once per prepared sample (`common/inputs.py`
    `load_inputs`). Calls reuse the KV cache and the traces. A prompt of another prefill shape (`PrefillShape`:
    prefill rows, grids of the frames it encodes, frame store) reallocates the prefill's inputs, and every trace
    is captured again. Used as a context manager, it frees its traces on exit.
    """

    def __init__(
        self,
        device,
        cfg: Alpamayo2EdgeConfig,
        max_cache_len: int = MAX_CACHE_LEN,
        precision: Precision | None = None,
        flow_steps: int = FLOW_STEPS,
        frame_store_slots: int = FRAME_STORE_SLOTS,
    ):
        cfg = replace(cfg, action=replace(cfg.action, steps=flow_steps))
        self.cfg = cfg
        self.max_cache_len = max_cache_len
        self.precision = precision if precision is not None else precision_from_env()
        self.vision = TtVisionTower.from_checkpoint(device, cfg, self.precision)
        language_model = TtLanguageModel.from_checkpoint(device, cfg, self.precision, max_cache_len)
        self.sampler = TtTokenSampler(device, cfg.tokens, language_model.vocab, draft_tokens=DRAFT_TOKENS)
        # A prompt's rope delta is at most zero (an image advances the position by max(h, w), no more than its
        # h * w tokens), so a table of max_cache_len positions covers every cache index.
        rope = TtDecodeRope(device, cfg.text, max_cache_len)
        self.positions = TtDecodePositions(device, cfg.action.n_waypoints)
        self.prefill_step = TtTracedPrefill(
            device, self.vision, language_model, cfg.text, self.sampler, self.positions, frame_store_slots
        )
        self.decode_step = TtTracedDecode(device, language_model, rope, self.sampler, self.positions)
        # The flow's inputs are allocated here, before any trace is captured, so no replay overwrites them. The
        # action tokens' positions are text positions, so the decode's table serves them: `validate_supported`
        # holds the expert to the language model's rotary frequencies.
        expert_inputs = TtExpertInputs(
            device, rope, max_cache_len, cfg.action.n_waypoints, cfg.expert.heads // cfg.expert.kv_heads
        )
        expert = TtActionExpert.from_checkpoint(device, cfg, self.precision)
        self.flow = TtTracedFlow(device, expert, cfg.action, language_model.caches, self.positions, expert_inputs)
        self.max_chain_rows = expert_cache_start(max_cache_len, cfg.action.n_waypoints)

    @classmethod
    def from_pretrained(cls, device, cfg: Alpamayo2EdgeConfig | None = None, **kwargs) -> Alpamayo2EdgeTT:
        """Builds every block at the config's depths and loads the checkpoint into it.

        Args:
            cfg: As `load_config` returns it; defaults to the `nvidia/Alpamayo2-Edge` snapshot, with the
                `ALPAMAYO_NUM_LAYERS` override.
            precision: Each block's weight, activation and matmul precision; defaults to `ALPAMAYO_PRECISION`
                as `parse_precision` reads it, read once here.
            flow_steps: Euler steps of the expert's flow, in place of the config's.
            frame_store_slots: Frames the frame store keeps for keyed prompts (`run`'s `frame_keys`).
        """
        return cls(device, cfg if cfg is not None else load_config(resolve_model_dir()), **kwargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()

    def run(
        self,
        inp: ModelInputs,
        *,
        forced_cot: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        seed: int = 0,
        max_new_tokens: int = COT_CAP,
        read_cot_logits: bool = False,
        frame_keys: FrameKeys | None = None,
        cot_draft: Sequence[int] | None = None,
        greedy: bool = False,
    ) -> TtRun:
        """The trajectory of one prompt, with its CoT and wall time.

        Args:
            inp: A single unpadded prompt, as the official package prepares it.
            forced_cot: `[T]` ids decoded in place of sampling, the anchor last and only there.
            noise: `[1, n_waypoints, action_dim]` flow start; drawn from `seed` when omitted.
            seed: Seeds the CoT sampling and the default noise.
            max_new_tokens: Caps a sampled CoT: one without the anchor after `max_new_tokens` tokens gets
                the anchor as its next token, drawn on device. A forced CoT is not capped.
            read_cot_logits: Reads back the logits each forced token follows into `TtRun.cot_logits`.
            frame_keys: One key per frame, in the prompt's order, equal only for equal frames (for example
                camera and capture time). The image tokens of keyed frames stay on device, `frame_store_slots`
                frames at most, while the store keeps its shape (`StoreShape`: slots, largest frame in whole
                tiles); a keyed prompt encodes only the frames the store does not hold (`stored_frame_keys`). See
                `TtTracedPrefill`.
            cot_draft: A guess of a sampled CoT, such as the previous CoT of a stream, the anchor only last; only
                its first `DRAFT_TOKENS` ids count. The prefill decodes the draft after the prompt and draws each
                CoT token with the seed its decode step would take. The draft is kept up to its first token that
                differs from that draw; the draw takes its place, and the decode steps continue from there. The
                CoT is drawn as without a draft, though the prefill's logits may differ from the decode's at a
                near tie. Prompts with a draft have their own prefill shape, so a stream passes one from its
                second tick (an empty one at its first keeps the shape). A prompt whose draft rows would cross a
                prefill chunk runs without its draft.
            greedy: Draws the most likely token in place of sampling.

        Raises:
            ValueError: Arguments that do not fit the prompt or the cache, checked before any device work.
        """
        n = prompt_len(inp)
        draft = None if cot_draft is None else [int(t) for t in cot_draft][:DRAFT_TOKENS]
        if draft is not None and forced_cot is None and not self.prefill_step.drafts(n):
            draft = None
        self._check_args(n, forced_cot, noise, max_new_tokens, read_cot_logits, draft)
        plan = self.prefill_step.plan(inp, frame_keys, drafted=draft is not None)
        if noise is None:
            acfg = self.cfg.action
            noise = torch.randn(1, acfg.n_waypoints, acfg.action_dim, generator=torch.Generator().manual_seed(seed))
        # The device's own seed: drawn from `seed` so it stays apart from the noise, and below 2**31 so adding
        # one per draw never wraps the uint32.
        sampling_seed = int(torch.randint(0, 2**31, (1,), generator=torch.Generator().manual_seed(seed)))
        # A forced CoT writes every token over the draws, so only a sampled one needs the cap.
        cap = max_new_tokens if forced_cot is None else len(forced_cot)

        start = time.perf_counter()
        if self.prefill_step.needs_new_inputs(plan):
            # Their replays would overwrite the prefill's new inputs.
            self.decode_step.release()
            self.flow.release()
        # Command queue 0 runs these writes after the previous prompt's flow and before this prompt's prefill;
        # once the prefill starts, the host writes nothing but the tokens of a forced CoT.
        self.flow.set_noise(noise[0])
        self.sampler.set_greedy(greedy)
        # Step i decodes at cache row n + i and draws token i + 1, so the anchor takes the place of token `cap`.
        self.positions.write(n, int(inp.rope_deltas.reshape(-1)[0]), anchor_row=n + cap - 1)
        if forced_cot is not None:
            tokens = forced_cot.tolist()
            cot_logits = self._decode_forced(inp, plan, sampling_seed, tokens, read_cot_logits)
        else:
            tokens, cot_logits = self._decode_sampled(inp, plan, sampling_seed, cap, draft), None
        actions = self.flow()[None]
        xyz, rot = action_to_traj(actions, inp.ego_history_xyz, inp.ego_history_rot, self.cfg.action)
        return TtRun(
            prediction=Prediction(xyz=xyz, rot=rot, cot_tokens=torch.tensor([tokens]), actions=actions),
            cot_logits=cot_logits,
            seconds=time.perf_counter() - start,
        )

    def _check_args(self, n, forced_cot, noise, max_new_tokens, read_cot_logits, draft):
        """Raises on arguments `run` cannot serve."""
        acfg = self.cfg.action
        anchor = self.cfg.tokens.future_start
        if draft is not None:
            if forced_cot is not None:
                raise ValueError("a draft is for a sampled CoT")
            if anchor in draft[:-1] or not all(0 <= t < self.sampler.vocab for t in draft):
                raise ValueError("a CoT draft is vocabulary ids with the anchor last if at all")
        if forced_cot is not None:
            if forced_cot.ndim != 1 or (forced_cot == anchor).nonzero().flatten().tolist() != [len(forced_cot) - 1]:
                raise ValueError("a forced CoT is one row of ids with the anchor last and only there")
            cot_rows = len(forced_cot)
        elif read_cot_logits:
            raise ValueError("CoT logits are read for a forced CoT only")
        elif max_new_tokens < 1:
            raise ValueError("a sampled CoT takes at least one token")
        else:
            cot_rows = max_new_tokens + 1
        if n + cot_rows > self.max_chain_rows:
            raise ValueError(
                f"a {n}-token prompt and {cot_rows} CoT tokens may reach the expert's cache rows at "
                f"{self.max_chain_rows}"
            )
        prefill_len = n + (DRAFT_TOKENS if draft is not None else 0)
        if prefill_rows(prefill_len) > self.max_cache_len:
            raise ValueError(f"a {n}-token prompt and its draft rows do not fit the {self.max_cache_len}-row KV cache")
        noise_shape = (1, acfg.n_waypoints, acfg.action_dim)
        if noise is not None and tuple(noise.shape) != noise_shape:
            raise ValueError(f"noise must be {list(noise_shape)}, got {list(noise.shape)}")

    def _decode_forced(
        self, inp: ModelInputs, plan: FramePlan, seed: int, tokens: list[int], read_logits: bool
    ) -> torch.Tensor | None:
        """Prefills `inp` and decodes every forced token; with `read_logits`, returns the `[1, T, vocab]` logits
        each one follows, the prefill's first."""
        if not read_logits:
            self.prefill_step.queue(inp, plan, seed=seed)
            for token in tokens:
                self.decode_step.queue(token)
            return None
        logits = [self.prefill_step.read_logits(inp, plan, seed=seed)]
        for token in tokens[:-1]:
            logits.append(self.decode_step.read_logits(token))
        # The anchor's own row goes to the cache for the expert; nothing reads what follows it.
        self.decode_step.queue(tokens[-1])
        return torch.stack(logits)[None]

    def _decode_sampled(
        self, inp: ModelInputs, plan: FramePlan, seed: int, cap: int, draft: list[int] | None
    ) -> list[int]:
        """Prefills `inp` and decodes the drawn tokens until the anchor, which is decoded too and which the
        device draws itself as token `cap`.

        Step i decodes token i and draws token i + 1. Each step is queued before the host reads the token the
        step before it drew, so the device does not wait for the host; when that token is the anchor, the
        step already queued is the one that decodes it. With a draft, the host reads the prefill's draws first:
        a draft kept up to its anchor leaves no step to queue.
        """
        anchor = self.cfg.tokens.future_start
        if draft is None:
            first = self.prefill_step.launch(inp, plan, seed=seed)
            # The draw of the step that decodes tokens[-1].
            pending: PendingTokens = self.decode_step.launch()
            tokens = [first.result()]
        else:
            drawn = self.prefill_step.launch(inp, plan, seed=seed, draft=draft, anchor_index=cap).tokens()
            kept = TtTokenSampler.accepted_draft(drawn, draft)
            if kept == len(draft) and draft and draft[-1] == anchor:
                return draft
            tokens = draft[:kept] + [drawn[kept]]
            pending = self.decode_step.launch()
        while tokens[-1] != anchor:
            if len(tokens) > cap:
                # The cache holds no more rows than that for the chain of thought.
                raise RuntimeError(f"the device drew no anchor after {cap} tokens")
            queued = self.decode_step.launch()
            tokens.append(pending.result())
            pending = queued
        return tokens

    def stored_frame_keys(self) -> frozenset:
        """The keys of the frames the frame store holds; a keyed prompt that lists them encodes none of them."""
        return self.prefill_step.store.held_keys()

    def infer(self, inp: ModelInputs, **kwargs) -> Prediction:
        """`run(...).prediction`."""
        return self.run(inp, **kwargs).prediction

    def release(self):
        """Frees every trace, the prefill inputs and the frame store."""
        self.prefill_step.release()
        self.decode_step.release()
        self.flow.release()
