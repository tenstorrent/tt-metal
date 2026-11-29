# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Every number of the serving loop in one place: the emulated engine's latencies, the store's size, the policy.

A JSON file with any subset of the fields overrides the defaults (``ServeConfig.load``); the server writes the
configuration it ran with next to its results. Sources of the defaults: PLAN.md section 3.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace


# ---- a decode pass as a function of its live rows (pass_rows=True), from the measured halves ---------------------
# The MLP half, us a MoE layer (goal50/mlp/NOTES.md, the lead's figures of 2026-11-26): the 8-row program at 4 / 7 / 8
# live rows, the 16-row program at 8 / 10 / 12 / 16.
MLP_US = {8: {4: 153.0, 7: 173.0, 8: 192.0}, 16: {8: 227.0, 10: 254.0, 12: 264.0, 16: 288.0}}
MOE_LAYERS, LAYERS = 77, 78
# The attention half, us a layer, 8-row program: what is left of the 78-layer step of 8 rows (34.80 ms on the device)
# after the MLP half and the head: (34,800 - 77 x 192 - 1,100) / 78. ASSUMED not to change with the live rows (it has
# no row mask). The 16-row program: + 12 us a layer (the site stage, layer_attn PLAN: "the site stage at 16 rows costs
# 12 us more") and, ASSUMED from the one measurement there is (16 rows in one P2 202.6 us against 124.0 for 8: x 1.63),
# + 63 % of the half spread evenly over the rows above 8.
ATTN_US = 242.0
ATTN16_SITE_US = 12.0
ATTN16_FULL = 1.63
# The pass in the loop the costs are calibrated on: 39.54 ms at 3.55 rows a pass on the 8-row program (the board run
# g50_ax2, serve/RESULTS.md 11.1). ``decode_pass_s`` is the pass AT THAT POINT; every other row count and the 16-row
# program follow by the measured differences, and a faster pass scales the whole function.
CAL_PASS_S, CAL_ROWS = 0.03954, 3.55
# Accepted drafts of a block of depth 3, anchors with 0 / 1 / 2 / 3 accepted (goal50/mtp/ACCEPTANCE.md section 3)
ACCEPT_HIST = {
    "agentx": (78, 71, 74, 283),  # texts A + L (AgentX-style): A_1 / A_2 / A_3 = 0.85 / 1.55 / 2.11
    "all": (130, 139, 145, 598),  # all four texts: 0.87 / 1.61 / 2.20
    "L": (63, 54, 50, 86),  # the reasoning-heavy text: 0.75 / 1.29 / 1.63
    # the device's form behind a PREFILLED prompt: the MTP layer has entries from the first decode position on only
    # (the stack does not run it over the prompt). Host control on the four recordings, the chain every row runs
    # (goal50/draft/NOTES.md round three): 0.786 / 1.271 / 1.525 (0.86 / 1.58 / 2.14 with the prompt's entries)
    "prefilled": (214, 301, 231, 254),
    # AgentX on the board, round five (RESULTS.md 13.4; the chain of the block's last row): 0.82 / 1.41 / 1.82
    "board_r5": (181, 224, 186, 409),
}


def _interp(table: dict, x: float) -> float:
    """Piecewise linear through the measured points; below the first and above the last by the nearest slope."""
    keys = sorted(table)
    for a, b in zip(keys, keys[1:]):
        if x <= b or b == keys[-1]:
            return table[a] + (table[b] - table[a]) * (x - a) / (b - a)
    return table[keys[0]]


def layer_us(rows: float, program: int) -> float:
    """us of the device a layer's two halves take with ``rows`` live rows on the 8-row or the 16-row program."""
    mlp = _interp(MLP_US[program], max(rows, 1.0))
    attn = ATTN_US
    if program == 16:
        attn += ATTN16_SITE_US + ATTN_US * (ATTN16_FULL - 1.0) * max(rows - 8.0, 0.0) / 8.0
    return attn + mlp * MOE_LAYERS / LAYERS


def accept_ge(name: str) -> tuple:
    """(P(at least 1 draft accepted), P(at least 2), P(at least 3)): the marginal commits of a block's 2nd, 3rd and
    4th row."""
    h = ACCEPT_HIST[name]
    n = sum(h)
    return tuple(sum(h[d:]) / n for d in (1, 2, 3))


@dataclass(frozen=True)
class ServeConfig:
    # ---- the device ----------------------------------------------------------------------------------------------
    rows: int = 8  # decode rows per pass
    chunk: int = 4096  # the most tokens of a prefill pass (the stripe period)
    # A prefill pass starts at a multiple of this (0: of ``chunk``). The emulated engine's; the device's engine says its
    # own (BoardEngine.grid = PrefillDecodeModel(prefill_grid=)), and the scheduler takes the engine's.
    grid: int = 0
    kv_tokens: float = 6e6  # the pool of the KV store, tokens (frames of 8192)
    max_context: int = 1048576  # prompt + output a request may have (a decode row's table: 128 frames)

    # ---- emulated latencies, seconds -----------------------------------------------------------------------------
    # A traced prefill pass: fixed + per real token in the pass + per token of context before the pass.
    prefill_pass_s: float = 0.4295120039221853
    prefill_per_token_s: float = 2.9795943533562176e-05
    prefill_per_context_token_s: float = 2.1051760900738702e-07
    # A decode pass, whatever the number of active rows (pass_rows False), or the pass at CAL_ROWS live rows of the
    # 8-row program (pass_rows True: decode_cost follows the live rows and the program by the measured halves).
    decode_pass_s: float = 0.043
    pass_rows: bool = False
    # Verify blocks (fused/mtp): a conversation may hold up to block_max rows of a pass (1: none), the rows behind its
    # first one carry drafts; the accepted drafts of a block are drawn from ACCEPT_HIST[accept]. The draft tail (the
    # fill and two draft steps on every live row, in the pass's trace) costs draft_pass_s; on the device it is in
    # EVERY pass of a model built with drafts (draft_always: no row and no block pays for it; False: only a pass in
    # which a block wants drafts). 2.4 ms is an estimate from the draft notes' pieces (the fill 1.2 ms, a step 0.4
    # to 0.6); a pass measured on a model with drafts already holds it (then 0).
    block_max: int = 1
    # The rows of a pass (policy.deal_rows): "short": a row is worth 1 / the request's output limit (the fewest
    # tokens first; the limit is the length where the client asks for exact lengths, as AgentX does with
    # ignore_eos; equal limits make it the equal rule); "young": 1 / (block_young + the tokens it has so far), which
    # needs no knowledge of the length; "equal": equal blocks first. Dealt where the binding changes (dealing again
    # every 8 or 32 passes gave nothing in the simulator). The real client at 8 users, 16 rows, blocks up to 4:
    # short 43.1 / 44.5 per user avg / p50, young 39.9 / 40.6, equal 31.5 / 28.6 (RESULTS.md 12.4).
    # "rate" (policy.deal_rows_rate): a conversation takes a further row only while the row's expected tokens per
    # millisecond it adds to the pass beat the tokens per millisecond the conversation's block has without it (with a
    # pass that costs the same whatever its rows: every row that has a draft).
    block_rule: str = "short"
    block_young: int = 128
    draft_pass_s: float = 0.0024
    draft_always: bool = True
    accept: str = "prefilled"
    accept_seed: int = 1
    # The chain. False (the device's form since round six: every live row runs the draft steps): any anchor hands
    # on what the next block can use. True (round five's): only a block accepted WHOLE hands on more than one draft.
    chain_whole: bool = False
    # what a pass costs more when a block wants more than one draft (round five: a host-written selection table a
    # step, 9.3 ms; 0 with the range form: a third and a fourth row cost what rows cost, decode_cost)
    step_pass_s: float = 0.0
    # the simulator, a chain of more than three drafts (accept_hist with more than four entries): what every draft
    # step beyond the tail's two adds to a pass whose widest block has more than four rows
    step_extra_s: float = 0.0
    # the histogram itself (blocks of depth 3 with 0 / 1 / 2 / 3 drafts accepted) in place of ACCEPT_HIST[accept]
    accept_hist: tuple = ()
    # the simulator: answers of more than accept_long_tokens tokens draw their accepted drafts from
    # accept_hist_long instead (0: one histogram for every answer)
    accept_long_tokens: int = 0
    accept_hist_long: tuple = ()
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

    # A pass that follows its rows in use (the form the decode pass is being given): pass_host_s + pass_a_s +
    # pass_b_s x rows in use. pass_a_s = 0: off (decode_pass_s / pass_rows as above). pass_host_s: what the loop
    # adds to the device's pass (the host's writes before it and reads behind it).
    pass_a_s: float = 0.0
    pass_b_s: float = 0.0
    pass_host_s: float = 0.0
    # A shorter prefill pass for a small delta: a request whose NEW prompt tokens (to the token, not to the grid) are
    # at most prefill_short_tokens is prefilled from its exact position in ONE pass of prefill_short_s (0 tokens:
    # off). The simulator's form of a prefill pass sized to its delta.
    prefill_short_tokens: int = 0
    prefill_short_s: float = 0.0

    # ---- the scheduler -------------------------------------------------------------------------------------------
    policy: str = "prefill_first"  # prefill_first | decode_first | ratio | fill_rows
    policy_k: int = 12  # ratio / fill_rows: decode passes between two prefill passes while rows are active
    max_wait_s: float = 2.0  # decode_first: a request waits at most this long for its prefill to start
    prefill_cap: int = 8  # at most this many prefill passes in a row while anything can decode (0: no cap)
    queue: str = "fifo"  # order of the prefill queue: fifo | srpt (fewest remaining passes first) | sjf (the least
    #                      work left to the last token: passes and answer; policy.pick_prefill)
    row_quantum: int = 0  # passes between two rounds of row hand-overs (0: a row is kept to the end)
    first_burst: int = 0  # > 0: a request gets this many tokens as soon as it is prefilled, then rows go to the
    #                       OLDEST requests until they end (no round robin); hand-overs every row_quantum passes
    short_first: int = 0  # with first_burst: a request with at most this many tokens left to generate goes before
    #                       the long ones (shortest first); 0: off. The length is known: max_tokens with ignore_eos
    trim: bool = True  # give back the frames of the generated tokens when a request ends
    # Rows for the SHORT answers when the pass is crowded (policy.park_rows; verify blocks only). An answer of at most
    # park_short tokens makes 2.7 .. 2.9 tokens a pass with block rows and 1.0 .. 1.5 on a single row, and it is on a
    # single row when 6 or more other requests decode, because every request in decode keeps a row of the pass. With
    # park_rows = K > 0: while an answer of at most park_short tokens decodes, at most K requests have a row; the
    # longest answers beyond K that have had their first token wait without one ("parked": bound, their cache and
    # their place kept, no row of the pass, no token) until the short answers have ended. park_max_s: a request is
    # without a row for at most this long at a time and then keeps a row for at least as long (0: no limit).
    # 0: off (today's passes). POST /admin/model?park_rows=K[&park_short=S][&park_max_s=X] changes it while serving.
    park_rows: int = 0
    park_short: int = 256
    park_max_s: float = 2.0

    # ---- host ----------------------------------------------------------------------------------------------------
    host_workers: int = 4  # threads for JSON / template / tokenising
    # A chat completion's thinking in the message's ``reasoning`` (and ``reasoning_content``) and the answer alone in
    # ``content`` (vLLM's hy_v4 parser's form; streaming: reasoning deltas, then content deltas); usage gets
    # completion_tokens_details.reasoning_tokens. Off: one ``content`` string with the think-end marker's text in it,
    # as the AgentX runs of record were served. POST /admin/model?reasoning_split=0|1; a request's own
    # "reasoning_split": true / false goes before the server's.
    reasoning_split: bool = False
    incremental_tokenize: bool = True
    prompt_cache_entries: int = 256  # conversations whose text and ids the host keeps
    emulated_eos: bool = False  # the emulated decode never ends a request by itself

    def scaled(self, seconds: float) -> float:
        return seconds * self.time_scale

    def prefill_cost(self, start: int, end: int) -> float:
        return self.prefill_pass_s + self.prefill_per_token_s * (end - start) + self.prefill_per_context_token_s * start

    def hist(self) -> tuple:
        return tuple(self.accept_hist) or ACCEPT_HIST[self.accept]

    def decode_cost(self, live_rows: int) -> float:
        """Seconds of a decode pass with ``live_rows`` rows in use (drafts not included)."""
        if self.pass_a_s > 0:
            return self.pass_host_s + self.pass_a_s + self.pass_b_s * live_rows
        if not self.pass_rows:
            return self.decode_pass_s
        program = 16 if self.rows > 8 else 8
        fixed = CAL_PASS_S - LAYERS * layer_us(CAL_ROWS, 8) * 1e-6  # the ends, the host's writes, the loop
        return (fixed + LAYERS * layer_us(live_rows, program) * 1e-6) * self.decode_pass_s / CAL_PASS_S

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
