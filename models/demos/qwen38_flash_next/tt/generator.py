# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Generator for Qwen3.8-Flash-Next on Blackhole Galaxy: prefill + batched decode of up to 32 users, one per chip.

Mirrors the qwen36 generator contract (prefill_forward / decode_forward returning host logits) on the layout the vLLM
server runs (Qwen38FlashNextModel(slot_users=True), tt/slots.py): user i of a batch goes to mesh row i % rows,
column i // rows, so the users spread over the rows first (as vLLM's lanes fill). Prompts may have any length and
different lengths; every user decodes at its own position. Per-user state stays in the model: its chip's KV caches,
its row's GDN / PLE state for its column.

Greedy sampling on the host. With trace set, decode replays captured traces (tt/slot_trace.py): warm_up compiles every
prefill variant and captures every QSA width's trace before the first batch (prefill_forward runs it if nobody did),
and the traces stay captured across batches.
"""

import time
from typing import NamedTuple

import torch

from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.run_config import log_active_config
from models.demos.qwen38_flash_next.tt.slot_trace import SlotDecodeTrace


def user_slots(n_users, rows, cols):
    """Slots of a batch's users: user i on mesh row i % rows, column i // rows (slot cols * row + column)."""
    assert 0 < n_users <= rows * cols, f"{n_users} users on {rows * cols} chips"
    return [(i % rows) * cols + i // rows for i in range(n_users)]


class Generation(NamedTuple):
    tokens: torch.Tensor  # [batch, n] generated ids, n <= max_new_tokens; a user's tokens after its EOS are that EOS
    finished: list  # [batch] whether the user reached an EOS
    prefill_s: float
    decode_s: float
    decode_steps: int  # n - 1: the prefill produces the first token

    def row(self, i):
        """User i's generated ids up to (excluding) its EOS."""
        ids = self.tokens[i].tolist()
        return ids[: ids.index(ids[-1])] if self.finished[i] else ids


def eos_token_ids(checkpoint_dir):
    """All EOS ids of the checkpoint: generation_config.json lists both <|im_end|> and <|endoftext|>, config.json
    and the tokenizer only one of them."""
    from transformers import AutoConfig, GenerationConfig

    try:
        eos = GenerationConfig.from_pretrained(checkpoint_dir).eos_token_id
    except OSError:
        eos = AutoConfig.from_pretrained(checkpoint_dir).get_text_config().eos_token_id
    return tuple(eos) if isinstance(eos, (list, tuple)) else (eos,)


class Qwen38FlashNextGenerator:
    def __init__(self, model: Qwen38FlashNextModel, eos_token_ids=()):
        assert model.slots is not None, "the generator serves one user per chip: build the model with slot_users=True"
        self.model = model
        self.batch_size = model.rows * model.cols  # the most users of one batch: one per chip
        self.eos_token_ids = tuple(eos_token_ids)
        self.slots = []  # the slots of the current batch's users (prefill_forward)
        self.trace = False  # decode on captured traces (tt/slot_trace.py)
        self._decode_trace = None
        self.warm_up_report = None  # what warm_up did and how long it took

    @classmethod
    def from_pretrained(cls, mesh, n_layers=None, max_seq_len=2048, use_cache=True):
        """The checkpoint at HF_MODEL, streamed layer by layer; device weights cached under
        args.weight_cache_path() unless use_cache=False."""
        # max_batch_size counts users per device: one (see the ModelArgs).
        args = Qwen38FlashNextModelArgs(mesh, max_batch_size=1, max_seq_len=max_seq_len)
        cache_dir = args.weight_cache_path() if use_cache else None
        model = Qwen38FlashNextModel(
            mesh, args, args.checkpoint(), n_layers=n_layers, cache_dir=cache_dir, slot_users=True
        )
        return cls(model, eos_token_ids(args.CKPT_DIR))

    def warm_up(self):
        """Startup of a traced decode: run every prefill program variant (Qwen38FlashNextModel.warm_up_prefill), then
        capture the decode trace of every QSA width (SlotDecodeTrace.capture_all), so that serving never compiles a
        program or captures a trace. Ends every user; once only. -> {"prefill": ..., "decode": ..., "seconds": ...}"""
        if self.warm_up_report is not None:
            return self.warm_up_report
        t0 = time.perf_counter()
        self.model.slots.live[:] = False
        self.slots = []
        report = {"prefill": self.model.warm_up_prefill()}
        if self._decode_trace is None:
            self._decode_trace = SlotDecodeTrace(self.model)
        report["decode"] = self._decode_trace.capture_all()
        report["seconds"] = time.perf_counter() - t0
        self.warm_up_report = report
        return report

    def prefill_forward(self, prompts):
        """A new batch: prompts [batch, T] or a list of 1-D token ids (any lengths), one per user -> last-token logits
        [batch, vocab]. Earlier users end; the batch's users take the slots user_slots(batch)."""
        model = self.model
        if self.trace and self.warm_up_report is None:
            self.warm_up()
        log_active_config(model, traced=self.trace)  # logged again only when it changes
        prompts = [torch.as_tensor(p, dtype=torch.long).flatten() for p in prompts]
        model.slots.live[:] = False
        self.slots = user_slots(len(prompts), model.rows, model.cols)
        logits = model.prefill_slots(dict(zip(self.slots, prompts)))
        return torch.stack([logits[s] for s in self.slots])

    def decode_forward(self, tokens, active=None):
        """tokens [batch] (each user's next token) -> logits [batch, vocab]. active: optional bool [batch], the users
        that take the step (default all); the others keep their position and get unused logits."""
        model = self.model
        tokens = torch.as_tensor(tokens, dtype=torch.long).reshape(-1)
        assert tokens.numel() == len(self.slots), f"{tokens.numel()} tokens for {len(self.slots)} users"
        active = torch.ones(len(self.slots), dtype=torch.bool) if active is None else torch.as_tensor(active)
        grid_tokens = torch.zeros(model.rows, model.cols, dtype=torch.long)
        grid_active = torch.zeros(model.rows, model.cols, dtype=torch.bool)
        for i, s in enumerate(self.slots):
            rc = divmod(s, model.cols)
            grid_tokens[rc] = tokens[i]
            grid_active[rc] = bool(active[i])
        if self.trace:
            if self._decode_trace is None:
                self._decode_trace = SlotDecodeTrace(model)
            logits = self._decode_trace.decode(grid_tokens, grid_active)
        else:
            logits = model.decode_slots(grid_tokens, grid_active)
        return torch.stack([logits[divmod(s, model.cols)] for s in self.slots])

    def release_trace(self):
        """Free the captured decode traces (they are kept across batches otherwise)."""
        if self._decode_trace is not None:
            self._decode_trace.release()
            self._decode_trace = None

    @torch.no_grad()
    def generate(self, prompts, max_new_tokens, stop_at_eos=True):
        """Greedy decoding: prompts (see prefill_forward) -> Generation with ids [batch, n], n <= max_new_tokens.

        A user that reaches an EOS stops taking decode steps (its later ids are that EOS); with stop_at_eos, generation
        stops as soon as every user has reached one of self.eos_token_ids."""
        assert max_new_tokens >= 1, f"max_new_tokens={max_new_tokens}"
        eos = torch.tensor(self.eos_token_ids, dtype=torch.long)
        t0 = time.perf_counter()
        logits = self.prefill_forward(prompts)
        prefill_s = time.perf_counter() - t0
        out = []
        end = torch.full((logits.shape[0],), -1, dtype=torch.long)  # the EOS each user ended with, -1 while running
        t0 = time.perf_counter()
        while True:
            next_tokens = logits.argmax(dim=-1)
            out.append(torch.where(end >= 0, end, next_tokens))
            end = torch.where((end < 0) & torch.isin(next_tokens, eos), next_tokens, end)
            if len(out) == max_new_tokens or (stop_at_eos and bool((end >= 0).all())):
                break
            logits = self.decode_forward(next_tokens, active=end < 0)
        decode_s = time.perf_counter() - t0
        return Generation(torch.stack(out, dim=1), (end >= 0).tolist(), prefill_s, decode_s, len(out) - 1)
