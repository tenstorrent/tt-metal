# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A stand-in for ``fused/model/prefill_decode_model.py`` ``PrefillDecodeModel(pool_frames=)`` (the workbench + pool
form) that holds no device: for proofs of ``generator_vllm_engine.py`` under the real vLLM and plugin.

Every frame of the pool and of the workbench holds the TOKEN that was written at each of its positions (-1: never
written), by the same six operations as the device model's: ``copy_in`` / ``copy_out`` / ``copy_pool`` copy whole
frames, ``prefill_bench`` writes a pass's tokens into the workbench, ``decode`` appends each live row's token to the
frame its table maps the position to. A row's next token is a pure function of the tokens its table's frames hold
below its position plus the token it runs (``pool_token``), so what a request must receive can be computed from its
prompt alone (``expected``), and any bookkeeping error of the caller (a frame of another conversation in a table, a
workbench that does not hold the prefix, a frame read before it was copied out, a table not written again after a
frame was added) changes the tokens or trips one of the checks here, which are the device model's contract:

    prefill_bench    start on the grid, at most a chunk, and the workbench holds exactly ids[:start] below start
    set_tables       a frame is in one row's table only, unless the rows carry the same list
    decode           a row at most once; its frames cover the position; every position below it was written
"""

from __future__ import annotations

import hashlib
import time
from types import SimpleNamespace

import numpy as np

FRAME = 8192
DFLY_BLOCK = 7  # the DFly2 drafter's widest block (fused/mtp/plan.py MAX_WIDTH for DFly2: 1 + 6 drafts)
TOPK = 2048  # positions the MTP layer attends to (its fill reads the newest that many from a block's start on)
LOW, SPAN = 1000, 99000  # outputs are ordinary text tokens: ids in [LOW, LOW + SPAN)


def pool_token(history) -> int:
    """The next token after ``history`` (every token of the conversation so far, the one just run included)."""
    digest = hashlib.blake2b(np.asarray(history, dtype=np.int32).tobytes(), digest_size=8).digest()
    return LOW + int.from_bytes(digest, "big") % SPAN


def expected(prompt, count: int) -> list:
    """The ``count`` tokens a greedy request with this prompt must receive."""
    history, out = [int(t) for t in prompt], []
    for _ in range(count):
        out.append(pool_token(history))
        history.append(out[-1])
    return out


class ScriptedPoolModel:
    rows = 8
    prefill_chunk = 4096
    prefill_grid = 4096
    pooled = True
    _opened = False  # (as a device model built on a mesh someone else opened)

    def __init__(self, mesh_device=None, max_positions=65536, pool_frames=64, vocab=120832, pass_s=0.0, prefill_s=0.0, keep_logits=False, draft_steps=None, draft_miss=5, chain_whole=True, prefill_grid=None, drafts_on_device=False, role="both", **ignored):  # fmt: skip
        self.mesh = mesh_device
        self.role = str(role)
        assert self.role in ("both", "prefill", "decode"), f"role {role!r}"
        if (
            prefill_grid is not None
        ):  # (a pass may start on a finer grid than the chunk: PrefillDecodeModel(prefill_grid=))
            assert self.prefill_chunk % int(prefill_grid) == 0, prefill_grid
            self.prefill_grid = int(prefill_grid)
        # the draft form: blocks of up to 2 + draft_steps rows; a draft is wrong once in ``draft_miss`` positions
        self.max_block = 1 if draft_steps is None else 2 + int(draft_steps)
        self.draft_miss = int(draft_miss)
        # the DFly2 form (drafts_on_device: what PrefillDecodeModel(dfly=True, drafter=) is to BoardEngine): the PASS
        # makes a block's drafts (Block.drafts is empty, rows[j >= 1] are DRAFT rows), blocks of up to DFLY_BLOCK rows,
        # the walk's interface (decode_blocks(blocks, ahead=), in_flight, drop_flight; nothing is queued ahead here).
        # BoardEngine sees ``dm.drafter`` and asserts R3 (Block.src) with its own Validity; a draft is wrong once in
        # ``draft_miss`` positions, as in the MTP form.
        assert not (drafts_on_device and draft_steps is not None), "drafts_on_device or draft_steps, not both"
        self.dfly = bool(drafts_on_device)
        self.walk = self.dfly
        self.in_flight = False
        if self.dfly:
            self.max_block = DFLY_BLOCK
        self.forced_blocks = 0
        # the chain: False (the device's range form: every live row runs the draft steps) any anchor hands on what the
        # block wanted; True (the form before): only a block accepted WHOLE hands on more than one draft
        self.chain_whole = bool(chain_whole)
        self.block_stats = {"blocks": 0, "rows": 0, "committed": 0}
        self.max_positions = -(-int(max_positions) // FRAME) * FRAME
        self.bench_frames = 0 if self.role == "decode" else self.max_positions // FRAME
        self.pool_frames = int(pool_frames)
        self.vocab = int(vocab)
        self.pass_s, self.prefill_s = float(pass_s), float(prefill_s)
        self.pool = [np.full(FRAME, -1, dtype=np.int32) for _ in range(self.pool_frames)]
        self.bench = (
            None
            if self.role == "decode"
            else [np.full(FRAME, -1, dtype=np.int32) for _ in range(self.bench_frames)]
        )
        # the MTP layer's entries (a model with drafts): per pool frame the token a DECODE pass ran at each position
        # (every pass of such a model runs the layer on its live rows; the prefill stack does not, and a copy between
        # the workbench and the pool leaves the layer's slot as it is). An entry is the conversation's where it
        # equals the pool's token; decode_blocks checks the range a block's ``start`` names.
        self.mtp = [np.full(FRAME, -1, dtype=np.int32) for _ in range(self.pool_frames)]
        self.ranges_checked = 0
        self.tables = [[] for _ in range(self.rows)]
        self.dm = None if self.role == "prefill" else SimpleNamespace(supports_logits=bool(keep_logits))
        if self.dm is not None and self.dfly:
            self.dm.drafter = SimpleNamespace(d_in=True, per_pass=True)
            self.dm.walk_stats = lambda: {"passes": self.calls["decode"], "mismatches": 0, "fallbacks": 0}
            self.dm.stamp = {"form": "dfly2 (scripted_pool stand-in)"}
        self.calls = {"copy_in": 0, "copy_out": 0, "copy_pool": 0, "prefill": 0, "tables": 0, "decode": 0}
        self.closed = 0
        self.ignored = dict(ignored)

    @classmethod
    def on_mesh(cls, mesh_device, **kw):
        return cls(mesh_device=mesh_device, **kw)

    # ---- the three copies ------------------------------------------------------------------------------------------
    def copy_in(self, pairs) -> None:
        if self.role == "decode":
            raise RuntimeError("ScriptedPoolModel(role='decode') has no workbench")
        self.calls["copy_in"] += 1
        for pool, bench in pairs:
            self.bench[int(bench)] = self.pool[int(pool)].copy()

    def copy_out(self, pairs) -> None:
        if self.role == "decode":
            raise RuntimeError("ScriptedPoolModel(role='decode') has no workbench")
        self.calls["copy_out"] += 1
        for bench, pool in pairs:
            self.pool[int(pool)] = self.bench[int(bench)].copy()

    def copy_pool(self, pairs) -> None:
        if self.role == "decode":
            raise RuntimeError("ScriptedPoolModel(role='decode') has no copy programs")
        self.calls["copy_pool"] += 1
        sources = [(self.pool[int(a)].copy(), self.mtp[int(a)].copy()) for a, _ in pairs]
        for (_, b), (frame, entries) in zip(pairs, sources):
            self.pool[int(b)], self.mtp[int(b)] = frame, entries

    # ---- prefill ---------------------------------------------------------------------------------------------------
    def prefill_bench(self, ids, start: int, end: int) -> None:
        if self.role == "decode":
            raise RuntimeError("ScriptedPoolModel(role='decode') has no prefill stack")
        start, end = int(start), int(end)
        assert start % self.prefill_grid == 0 and 0 < end - start <= self.prefill_chunk, (start, end)
        assert end <= len(ids) and end <= self.bench_frames * FRAME, (end, len(ids), self.bench_frames)
        ids = np.asarray(ids[:end], dtype=np.int32)
        for j in range(-(-start // FRAME)):
            lo, hi = j * FRAME, min((j + 1) * FRAME, start)
            assert (
                self.bench[j][: hi - lo] == ids[lo:hi]
            ).all(), f"the workbench does not hold ids[{lo}:{hi}] of the conversation a pass from {start} continues"
        for position in range(start, end):
            self.bench[position // FRAME][position % FRAME] = ids[position]
        self.calls["prefill"] += 1
        if self.prefill_s:
            time.sleep(self.prefill_s)

    # ---- decode ----------------------------------------------------------------------------------------------------
    def set_tables(self, frames) -> None:
        if self.role == "prefill":
            raise RuntimeError("ScriptedPoolModel(role='prefill') has no decode model")
        assert len(frames) == self.rows, len(frames)
        ids = [[int(f) for f in (row or [])] for row in frames]
        owner = {}
        for row in ids:
            for f in row:
                assert (
                    owner.setdefault(f, row) == row
                ), "a frame is in the tables of two rows of different conversations"
            assert len(set(row)) == len(row), "a frame twice in a row's table"
            assert all(0 <= f < self.pool_frames for f in row), (row, self.pool_frames)
            assert len(row) <= self.max_positions // FRAME, (len(row), self.max_positions // FRAME)
        self.tables = ids
        self.calls["tables"] += 1

    def decode(self, steps, want_logits: bool = False):
        if self.role == "prefill":
            raise RuntimeError("ScriptedPoolModel(role='prefill') has no decode model")
        import torch

        seen, out = set(), []
        logits = torch.zeros(self.rows, self.vocab) if want_logits else None
        assert steps, "a pass without a live row"
        for row, token, position in steps:
            row, token, position = int(row), int(token), int(position)
            assert row not in seen, f"row {row} twice in one pass"
            seen.add(row)
            table = self.tables[row]
            assert 0 <= position < self.max_positions and position // FRAME < len(
                table
            ), f"row {row}: position {position}, its table maps {len(table)} frames"
            history = np.concatenate([self.pool[f] for f in table[: position // FRAME + 1]])[:position]
            assert (
                history >= 0
            ).all(), f"row {row}: position {int(np.argmax(history < 0))} below {position} was never written on frames {table}"
            self.pool[table[position // FRAME]][position % FRAME] = token
            self.mtp[table[position // FRAME]][position % FRAME] = token
            nxt = pool_token(np.append(history, np.int32(token)))
            out.append(nxt)
            if want_logits:
                logits[row, nxt] = 10.0
                logits[row, LOW + (nxt - LOW + 1) % SPAN] = 9.0
        self.calls["decode"] += 1
        if self.pass_s:
            time.sleep(self.pass_s)
        return (out, logits) if want_logits else out

    def drop_flight(self) -> int:
        return 0  # (nothing is ever queued ahead here)

    def _dfly_blocks(self, blocks) -> list:
        """decode_blocks in the DFly2 form: a block of n rows runs its token at P and n - 1 drafts the pass makes
        (the model's own token, made wrong once in ``draft_miss`` positions) at P + 1 .. P + n - 1, every row written
        right or wrong as the device does; accepted: the leading drafts equal to the model's tokens. A prompt-forced
        block (Block.forced) runs the prompt's tokens instead: accepted n - 1, tokens forced[j] while there is one, else
        the model's (fused/model/walk.py forced_result). Returns [(accepted, tokens, ())]."""
        seen, out = set(), []
        assert blocks, "a pass without a block"
        for b in blocks:
            rows = [int(r) for r in b.rows]
            n, forced = len(rows), [int(t) for t in getattr(b, "forced", ()) or ()]
            assert not tuple(b.drafts), f"rows {rows}: the pass makes the drafts (Block.drafts is empty)"
            assert n <= self.max_block, (rows, self.max_block)
            assert not (set(rows) & seen) and len(set(rows)) == len(rows), f"rows {rows} twice in one pass"
            assert not forced or len(forced) >= n - 1, (rows, forced)
            seen |= set(rows)
            table = self.tables[rows[0]]
            assert all(self.tables[r] == table for r in rows), f"the rows {rows} of a block carry different frame lists"
            P = int(b.position)
            assert (P + n - 1) // FRAME < len(table), (P, n, len(table))
            history = np.concatenate([self.pool[f] for f in table[: (P + n - 1) // FRAME + 1]])[:P]
            assert (history >= 0).all(), f"rows {rows}: a position below {P} was never written on frames {table}"
            history = [int(t) for t in history]
            if forced:
                inputs = [int(b.token)] + forced[: n - 1]
            else:  # (the pass's drafts: the model's own chain, a draft made wrong once in draft_miss positions)
                inputs, ahead = [int(b.token)], history + [int(b.token)]
                for _ in range(n - 1):
                    right = pool_token(ahead)
                    guess = right if right % self.draft_miss else LOW + (right - LOW + 1) % SPAN
                    inputs.append(guess)
                    ahead.append(guess)
            for j, token in enumerate(inputs):  # every row runs and writes; the accepted prefix is what counts
                position = P + j
                self.pool[table[position // FRAME]][position % FRAME] = token
                self.mtp[table[position // FRAME]][position % FRAME] = token
            tokens, accepted = [], 0
            for j, token in enumerate(inputs):
                history.append(token)
                model = pool_token(history)
                if forced:
                    tokens.append(forced[j] if j < len(forced) else model)
                    if j < n - 1:
                        accepted += 1
                        continue
                    break
                tokens.append(model)
                if j < n - 1 and inputs[j + 1] == model:
                    accepted += 1
                else:
                    break
            out.append((accepted, tuple(tokens), ()))
            self.block_stats["blocks"] += 1
            self.block_stats["rows"] += n
            self.block_stats["committed"] += accepted + 1
            self.forced_blocks += bool(forced)
        self.calls["decode"] += 1
        if self.pass_s:
            time.sleep(self.pass_s)
        return out

    def decode_blocks(self, blocks, ahead=False) -> list:
        """One pass of verify blocks (serve/engine.py Block): row j of a block runs the block's token (j = 0) or its
        draft j at position P + j and WRITES it there, right or wrong, as the device does; the leading drafts that
        equal the model's own tokens are accepted. Returns [(accepted, tokens, drafts)]: the drafts behind the last
        committed token are this stand-in's guesses (the model's own token, except where it is made wrong), as many
        as the block wanted (``chain_whole``: only one behind a block that was not accepted whole)."""
        assert self.max_block > 1, "a model without drafts"
        if self.dfly:
            return self._dfly_blocks(blocks)
        seen, out = set(), []
        assert blocks, "a pass without a block"
        for b in blocks:
            rows, drafts = [int(r) for r in b.rows], [int(t) for t in b.drafts]
            assert len(rows) == 1 + len(drafts) <= self.max_block, (rows, drafts, self.max_block)
            assert not (set(rows) & seen) and len(set(rows)) == len(rows), f"rows {rows} twice in one pass"
            seen |= set(rows)
            table = self.tables[rows[0]]
            assert all(self.tables[r] == table for r in rows), f"the rows {rows} of a block carry different frame lists"
            P, k = int(b.position), len(drafts)
            assert int(b.start) <= P + 1 and (P + k) // FRAME < len(table), (b.start, P, k, len(table))
            history = np.concatenate([self.pool[f] for f in table[: (P + k) // FRAME + 1]])[:P]
            assert (history >= 0).all(), f"rows {rows}: a position below {P} was never written on frames {table}"
            # the fill's range: the layer's entries of [max(start, P + 1 - TOPK), P - 1] must be this conversation's
            # (decode passes ran them): a start below the request's first decode position reads another's entries
            lo = max(int(b.start), P + 1 - TOPK, 0)
            if lo < P:
                entries = np.concatenate([self.mtp[f] for f in table[: (P - 1) // FRAME + 1]])[lo:P]
                wrong = np.flatnonzero(entries != history[lo:P])
                assert not len(wrong), (
                    f"rows {rows}: start {int(b.start)}, position {P}: the MTP layer has no entry of this conversation "
                    f"at position {lo + int(wrong[0])} ({len(wrong)} of {P - lo} in the fill's range)"
                )
                self.ranges_checked += 1
            history = [int(t) for t in history]
            inputs = [int(b.token)] + drafts
            tokens, accepted = [], 0
            for j, token in enumerate(inputs):  # every row runs and writes; the accepted prefix is what counts
                position = P + j
                self.pool[table[position // FRAME]][position % FRAME] = token
                self.mtp[table[position // FRAME]][position % FRAME] = token
            for j, token in enumerate(inputs):
                history.append(token)
                tokens.append(pool_token(history))
                if j < k and drafts[j] == tokens[-1]:
                    accepted += 1
                else:
                    break
            n = min(int(b.want), self.max_block - 1)
            if self.chain_whole and accepted < k:
                n = min(n, 1)
            made, ahead = [], history + [tokens[-1]]
            for _ in range(n):
                right = pool_token(ahead)
                guess = right if right % self.draft_miss else LOW + (right - LOW + 1) % SPAN
                made.append(guess)
                ahead.append(guess)
            out.append((accepted, tuple(tokens), tuple(made)))
            self.block_stats["blocks"] += 1
            self.block_stats["rows"] += len(rows)
            self.block_stats["committed"] += accepted + 1
        self.calls["decode"] += 1
        if self.pass_s:
            time.sleep(self.pass_s)
        return out

    def close(self) -> None:
        assert self.closed == 0, "closed twice"
        self.closed += 1
