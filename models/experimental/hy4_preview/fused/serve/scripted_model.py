# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Stand-ins for the device model with the ``DecodeModel`` interface (decode_loop.py), for CPU proofs of the loop,
the server and the GPQA runner. No torch, no device.

``ScriptedModel``: a row's next token is a pure function of the tokens the row holds (``next_token(history)``), so
what a request must receive can be computed without the loop (``expected``), whatever the other rows did in the
same passes. It also checks the contract on every call (rows, idle rows, positions that start at 0 after a reset and
grow by one) and fails loudly when the loop breaks it.

With ``prefill=True`` it also has the prefill entry of a device model with a prefill stack (PLAN.md 18):
``prefill(row, ids, start, end)`` writes ``ids[start:end]`` at positions ``[start, end)`` of one row in one call and
returns nothing. The row's history grows by those tokens, so the outputs stay the same pure function of the tokens the
row holds, however they came (prefill, steps, or both).

``ScriptedChatModel``: the same, with the reply written as text: the history is cut at the last assistant header of
the checkpoint's chat template, ``reply(prompt text)`` gives the whole reply as text, and the model plays it token
by token, then EOS. ``gpqa_reply`` answers a four-option question with a letter that is a hash of the question,
after a short "reasoning" and the template's think-end token, so a GPQA run against it has a known score.
"""

from __future__ import annotations

import hashlib
import time
from typing import Callable, Optional, Sequence


def hash_token(history: Sequence[int], vocab: int = 1000, eos_id: Optional[int] = None, eos_after: int = 0) -> int:
    """A token in [0, vocab) from a digest of the history. With ``eos_after`` > 0: EOS once the history is that
    long (a reply that ends by itself)."""
    if eos_id is not None and eos_after and len(history) >= eos_after:
        return eos_id
    digest = hashlib.blake2b(b",".join(str(t).encode() for t in history), digest_size=8).digest()
    return int.from_bytes(digest, "big") % vocab


class ScriptedModel:
    def __init__(
        self,
        rows: int = 8,
        max_positions: int = 16384,
        next_token: Optional[Callable[[Sequence[int]], int]] = None,
        pass_s: float = 0.0,
        on_step: Optional[Callable[[int], None]] = None,
        record: bool = False,
        close_marker: Optional[str] = None,
        close_s: float = 0.0,
        load_s: float = 0.0,
        rewind: bool = False,
        vocab: int = 1000,
        mesh_device=None,
        prefill: bool = False,
        prefill_chunk: int = 4096,
        prefill_grid: int = 4096,
        prefill_s: float = 0.0,
        on_prefill: Optional[Callable[[int], None]] = None,
    ):
        # the extended interface (PLAN.md 13): logits on request, a rewinding reset, a mesh handed in by the caller
        # a prefilling model rewinds (the loop cuts a reused row back to the grid before its prefill passes)
        self.supports_logits, self.supports_rewind = True, bool(rewind or prefill)
        self.supports_prefill = bool(prefill)
        self.prefill_chunk, self.prefill_grid = int(prefill_chunk), int(prefill_grid)
        assert self.prefill_grid >= 1 and self.prefill_chunk >= 1, (prefill_chunk, prefill_grid)
        self.prefill_s = float(prefill_s)  # sleep per prefill pass (``pass_s``: per step)
        self.on_prefill = on_prefill  # called with the prefill pass number when a prefill pass starts
        self.prefill_passes, self.prefill_tokens = 0, 0
        self.vocab, self.mesh = int(vocab), mesh_device
        self.rewinds = 0
        if load_s:  # a model that takes a while to build (a device model loads for minutes)
            time.sleep(float(load_s))
        self.close_marker, self.close_s, self.closed = close_marker, float(close_s), 0
        self.rows, self.max_positions = int(rows), int(max_positions)
        self.next_token = next_token or hash_token
        self.pass_s = float(pass_s)
        self.on_step = on_step  # called with the pass number when a pass starts (tests block in it)
        self.history = [None] * self.rows  # per row: the tokens it holds; None before its first reset
        self.passes = 0
        self.resets = [0] * self.rows
        self.calls = [] if record else None  # (tokens, positions) of every pass
        # every call in order: ("reset", row, keep), ("step", index into ``calls``), ("prefill", row, start, end)
        self.events = [] if record else None
        self.max_active = 0

    @classmethod
    def on_mesh(cls, mesh_device, **kw):
        """The model on a mesh the caller opened (what a device model's constructor takes first)."""
        return cls(mesh_device=mesh_device, **kw)

    def reset_row(self, row: int, keep: int = 0) -> None:
        """keep = 0: the row starts empty. keep = k > 0 (``supports_rewind``): the row keeps its first k positions
        and its next position is k."""
        assert 0 <= row < self.rows, row
        if self.events is not None:
            self.events.append(("reset", row, int(keep)))
        if keep:
            assert self.supports_rewind, "this model cannot rewind a row"
            h = self.history[row]
            assert h is not None and 0 < keep <= len(h), f"row {row} holds {h and len(h)} tokens, keep {keep}"
            del h[keep:]
            self.rewinds += 1
            return
        self.history[row] = []
        self.resets[row] += 1

    def _logits(self, out):
        """[rows, vocab] fp32 whose argmax is each active row's token; the runner-up, 1 below, is the next id."""
        import torch

        logits = torch.zeros(self.rows, self.vocab)
        for r, t in enumerate(out):
            if t is not None:
                logits[r, (t + 1) % self.vocab] = 9.0
                logits[r, t] = 10.0
        return logits

    def step(self, tokens, positions, want_logits: bool = False):
        """One pass. Returns the ids; with ``want_logits`` (ids, logits [rows, vocab] fp32 on the host)."""
        out = self._step(tokens, positions)
        return (out, self._logits(out)) if want_logits else out

    def _step(self, tokens, positions) -> list:
        assert len(tokens) == self.rows and len(positions) == self.rows, (len(tokens), len(positions), self.rows)
        if self.on_step is not None:
            self.on_step(self.passes)
        if self.calls is not None:
            self.events.append(("step", len(self.calls)))
            self.calls.append((tuple(tokens), tuple(positions)))
        out = [None] * self.rows
        active = 0
        for r, (token, position) in enumerate(zip(tokens, positions)):
            assert (token is None) == (position is None), f"row {r}: token {token!r} with position {position!r}"
            if token is None:
                continue
            h = self.history[r]
            assert h is not None, f"row {r} is stepped before its first reset"
            assert position == len(h), f"row {r}: position {position}, the row holds {len(h)} tokens"
            assert position < self.max_positions, f"row {r}: position {position} >= max_positions {self.max_positions}"
            h.append(int(token))
            out[r] = int(self.next_token(h))
            active += 1
        assert active, "a pass without an active row"
        self.max_active = max(self.max_active, active)
        self.passes += 1
        if self.pass_s:
            time.sleep(self.pass_s)
        return out

    def prefill(self, row: int, ids: Sequence[int], start: int, end: int) -> None:
        """ONE prefill pass: tokens ``ids[start:end]`` of row ``row`` at positions ``[start, end)``. No output.
        The contract, checked: ``start`` on the grid, at most ``prefill_chunk`` tokens, the row holds exactly
        ``ids[:start]`` (its next position is ``start``: a row that holds more must be cut back first), positions
        below ``max_positions``. Afterwards the row holds ``ids[:end]`` and its next position is ``end``."""
        assert self.supports_prefill, "this model has no prefill"
        assert 0 <= row < self.rows, row
        start, end = int(start), int(end)
        if self.on_prefill is not None:
            self.on_prefill(self.prefill_passes)
        if self.events is not None:
            self.events.append(("prefill", row, start, end))
        assert start >= 0 and start % self.prefill_grid == 0, f"row {row}: start {start} is not on the grid of {self.prefill_grid}"  # fmt: skip
        assert 0 < end - start <= self.prefill_chunk, f"row {row}: [{start}, {end}) is not 1 .. {self.prefill_chunk} tokens"  # fmt: skip
        assert end <= len(ids), f"row {row}: end {end} beyond the {len(ids)} tokens given"
        assert end <= self.max_positions, f"row {row}: position {end - 1} >= max_positions {self.max_positions}"
        h = self.history[row]
        assert h is not None, f"row {row} is prefilled before its first reset"
        assert len(h) == start, f"row {row}: prefill starts at {start}, the row holds {len(h)} tokens"
        assert h == list(ids[:start]), f"row {row} does not hold ids[:{start}]"
        h.extend(int(t) for t in ids[start:end])
        self.prefill_passes += 1
        self.prefill_tokens += end - start
        if self.prefill_s:
            time.sleep(self.prefill_s)

    def close(self) -> None:
        """What a device model does when the server ends: here, a line in ``close_marker`` saying who closed it."""
        import os
        import threading

        assert self.closed == 0, "closed twice"
        if self.close_s:
            time.sleep(self.close_s)
        self.closed += 1
        if self.close_marker:
            with open(self.close_marker, "a") as f:
                f.write(f"closed pid={os.getpid()} thread={threading.current_thread().name} passes={self.passes}\n")

    def expected(self, prompt: Sequence[int], max_new: int, stop_ids: Sequence[int] = ()) -> tuple:
        """(tokens a request with this prompt must be handed, finish reason): the row's own function, alone."""
        h, out = [int(t) for t in prompt], []
        while True:
            token = int(self.next_token(h))
            if token in stop_ids:
                return out, "stop"
            out.append(token)
            if len(out) >= max_new:
                return out, "length"
            h.append(token)


class ScriptedChatModel(ScriptedModel):
    """Replies written as text, through the checkpoint's tokenizer (see the module doc)."""

    def __init__(
        self,
        model_dir: Optional[str] = None,
        reply: Optional[Callable[[str], str]] = None,
        rows: int = 8,
        max_positions: int = 16384,
        pass_s: float = 0.0,
        **kw,
    ):
        import json
        import os
        from pathlib import Path

        from tokenizers import Tokenizer

        d = Path(model_dir or os.environ.get("HY4_HF_MODEL", "/mnt/data/zni/models/Hy4-preview"))
        self.tokenizer = Tokenizer.from_file(str(d / "tokenizer.json"))
        cfg = json.loads((d / "tokenizer_config.json").read_text())
        self.eos_id = self.tokenizer.token_to_id(cfg["eos_token"])
        # the assistant header of the template: <bos>assistant<middle>, taken from a rendering, not written here
        from models.experimental.hy4_preview.fused.serve.prompt import compile_template

        template = compile_template((d / "chat_template.jinja").read_text())
        rendered = template.render(messages=[{"role": "user", "content": "x"}], add_generation_prompt=True)
        header = rendered[rendered.rindex(cfg["bos_token"]) :]
        ids = self.tokenizer.encode(header, add_special_tokens=False).ids
        middle = self.tokenizer.token_to_id("<｜hy_middle:opensource｜>")
        self.header = ids[: ids.index(middle) + 1]  # <bos> assistant <middle>
        assert (
            self.tokenizer.decode(self.header, skip_special_tokens=False)
            == cfg["bos_token"] + "assistant<｜hy_middle:opensource｜>"
        )
        self.reply = reply or gpqa_reply
        self._replies = {}  # prompt ids -> reply ids
        kw.setdefault("vocab", self.tokenizer.get_vocab_size())
        super().__init__(rows=rows, max_positions=max_positions, next_token=self._next, pass_s=pass_s, **kw)

    def _next(self, history: Sequence[int]) -> int:
        n, k = len(history), len(self.header)
        start = None
        for i in range(n - k, -1, -1):
            if history[i : i + k] == self.header:
                start = i + k
                break
        if start is None:  # no assistant turn (a raw completion): a hash, never EOS
            return hash_token(history)
        # the prompt ends where the template's generation prompt ends: after the think tokens that follow the header
        think = {self.tokenizer.token_to_id("<think:opensource>"), self.tokenizer.token_to_id("</think:opensource>")}
        end = start
        while end < n and end - start < 2 and history[end] in think:
            end += 1
        key = tuple(history[:end])
        ids = self._replies.get(key)
        if ids is None:
            text = self.reply(self.tokenizer.decode(list(key), skip_special_tokens=False))
            ids = self.tokenizer.encode(text, add_special_tokens=False).ids
            if len(self._replies) > 4096:
                self._replies.clear()
            self._replies[key] = ids
        done = n - end
        return ids[done] if done < len(ids) else self.eos_id


GPQA_LETTERS = "ABCD"


def gpqa_letter(prompt_text: str) -> str:
    """The letter the scripted model answers a rendered prompt with: a hash of the last user turn."""
    turn = prompt_text.rsplit("user<｜hy_middle:opensource｜>", 1)[-1].split("<｜hy_end:opensource｜>", 1)[0]
    return GPQA_LETTERS[hashlib.sha256(turn.encode("utf-8")).digest()[0] % 4]


def gpqa_reply(prompt_text: str) -> str:
    letter = gpqa_letter(prompt_text)
    answer = f"The scripted model picks an option by a hash of the question.\n\nAnswer: {letter}"
    if prompt_text.endswith("</think:opensource>"):  # no_think: the reply is the answer alone
        return answer
    return f"Scripted reasoning: nothing is computed here, option {letter} is a hash.</think:opensource>{answer}"
