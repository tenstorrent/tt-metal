# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Every number of the serving loop in one place: the emulated engine's latencies, the store's size, the policy.

A JSON file with any subset of the fields overrides the defaults (``ServeConfig.load``); the server writes the
configuration it ran with next to its results. Sources of the defaults: PLAN.md section 3.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace


@dataclass(frozen=True)
class ServeConfig:
    # ---- the device ----------------------------------------------------------------------------------------------
    rows: int = 8  # decode rows per pass
    chunk: int = 4096  # tokens of a prefill pass; a prefill starts on this grid (the stripe period)
    kv_tokens: float = 6e6  # the pool of the KV store, tokens (frames of 8192)
    max_context: int = 1048576  # prompt + output a request may have (a decode row's table: 128 frames)

    # ---- emulated latencies, seconds -----------------------------------------------------------------------------
    # A traced prefill pass: fixed + per real token in the pass + per token of context before the pass.
    prefill_pass_s: float = 0.4295120039221853
    prefill_per_token_s: float = 2.9795943533562176e-05
    prefill_per_context_token_s: float = 2.1051760900738702e-07
    # A decode pass, whatever the number of active rows.
    decode_pass_s: float = 0.043
    # Store copies (host-bound launches on 32 chips): fixed + per frame. Fitted to the store's replay log: copy-in
    # 2.3 ms at 10 frames per request, copy-out 2.9 ms at 3.2 frames, 0.085 ms per frame (untraced 12 -> 64 frames).
    copy_in_s: float = 0.00145
    copy_out_s: float = 0.00263
    copy_per_frame_s: float = 0.000085
    table_write_s: float = 0.0036  # the two L1 frame tables, per change of binding or mapping
    time_scale: float = 1.0  # every emulated latency is multiplied by this (0: tests)
    # An operation that the loop starts within this long of the previous one's end counts as started AT that end
    # (the host's work between two passes overlaps the device's, as with a queued launch); 0: it starts when called.
    absorb_loop_s: float = 0.0

    # ---- the scheduler -------------------------------------------------------------------------------------------
    policy: str = "prefill_first"  # prefill_first | decode_first | ratio | fill_rows
    policy_k: int = 12  # ratio / fill_rows: decode passes between two prefill passes while rows are active
    max_wait_s: float = 2.0  # decode_first: a request waits at most this long for its prefill to start
    queue: str = "fifo"  # order of the prefill queue: fifo | srpt (fewest remaining passes first)
    row_quantum: int = 0  # passes between two rounds of row hand-overs (0: a row is kept to the end)
    first_burst: int = 0  # > 0: a request gets this many tokens as soon as it is prefilled, then rows go to the
    #                       OLDEST requests until they end (no round robin); hand-overs every row_quantum passes
    short_first: int = 0  # with first_burst: a request with at most this many tokens left to generate goes before
    #                       the long ones (shortest first); 0: off. The length is known: max_tokens with ignore_eos
    trim: bool = True  # give back the frames of the generated tokens when a request ends

    # ---- host ----------------------------------------------------------------------------------------------------
    host_workers: int = 4  # threads for JSON / template / tokenising
    incremental_tokenize: bool = True
    prompt_cache_entries: int = 256  # conversations whose text and ids the host keeps
    emulated_eos: bool = False  # the emulated decode never ends a request by itself

    def scaled(self, seconds: float) -> float:
        return seconds * self.time_scale

    def prefill_cost(self, start: int, end: int) -> float:
        return self.prefill_pass_s + self.prefill_per_token_s * (end - start) + self.prefill_per_context_token_s * start

    def copy_cost(self, frames: int, out: bool) -> float:
        return (self.copy_out_s if out else self.copy_in_s) + self.copy_per_frame_s * frames

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @classmethod
    def load(cls, path: str | None = None, **overrides) -> "ServeConfig":
        cfg = cls()
        names = {f.name for f in fields(cls)}
        if path:
            data = json.loads(open(path).read())
            unknown = set(data) - names
            assert not unknown, f"unknown configuration fields {sorted(unknown)}"
            cfg = replace(cfg, **data)
        overrides = {k: v for k, v in overrides.items() if v is not None}
        assert not set(overrides) - names, f"unknown configuration fields {sorted(set(overrides) - names)}"
        return replace(cfg, **overrides)
