# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""WP9's board part on the Hy4 backbone (hy4_specs/hy4_backbone_decode_spec.md section 8, work package B9): the
arithmetic of the record and the prompt sets, without a device (fused/dfly2/tests/test_accept_board.py runs the
passes; tests/test_accept_host.py checks what is here).

* Feed and poison plans (8.2): the prompt's first N - 1 tokens as prompt-forced blocks of 7 rows from position 0;
  before every walk the positions N - 1 .. N - 2 + G overwritten by prompt-forced blocks of one fixed wrong token
  (G: the plain greedy text's length, ``text_length``).
* Metrics (8.3) of a list of accepted counts, one per drafted block: tau (mean of 1 + a), acceptance by draft
  position (reference/dfly2.py SpecResult.by_depth), E(w) = 1 + the sum of by_depth over j = 1 .. w - 1, and tokens a
  second a user from the pass-time table (i) (PASS_MS_PREVIEW_SERVING) against one token a pass at 1 x 1 and 8 x 1.
* The prompt sets S1 .. S4 (8.1), tokenised from the checkpoint's directory (fused/serve/prompt.py PromptEncoder),
  each source checked for the shape the spec gives it and S1 .. S3 for the digest of their ids as recorded
  (SPEC_DIGESTS); a source that is not as the spec says is not guessed at: the prompt is skipped with the reason
  (``Skipped``). S1 carries the P31 decode golden's greedy continuation at the job's depth (``p31_reference``).

Torch and the standard library at import time; the tokenizer (the plugin's) and the checkpoint are imported where
they are used. No ttnn.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch

FEED_WIDTH = 7  # rows of a prompt-forced block (spec 3.6.4; test_dfly_board.py test_block_of_forced_rows)
WIDTHS = (7, 6)  # the walks of 8.2, in order: verify blocks of up to 7 rows, then of up to 6
DEPTH = 6  # draft positions j = 1 .. 6 of 8.3
E_WIDTHS = (2, 4, 6, 7)  # E(w) of 8.3
POISON_BASE = 1000  # the poison token: the smallest id from here on that the plain greedy text does not hold

# Pass times (ms) for 8.3's table (i): whole passes measured in the serving form on the PREVIEW backbone, short
# contexts, branch head 0de1ab5e13b, log dfly_b16_L78. Source: hy4_specs/dfly2_device_spec.md 10.1, quoted by
# hy4_specs/hy4_backbone_decode_spec.md 8.3 (i). Table (ii) (composed on Hy4) needs the pass times of 8.2's traced
# model and is not here.
PASS_MS_PREVIEW_SERVING = {"1x1": 25.67, "8x1": 29.98, "1x6": 31.67, "1x7": 32.90, "4+4": 32.67, "2+2+2+2": 32.33}
# the layouts with drafts: a conversation's block width (4 + 4 and 2 + 2 + 2 + 2: blocks of 4 and of 2 rows)
LAYOUT_WIDTH = {"1x7": 7, "1x6": 6, "4+4": 4, "2+2+2+2": 2}
BASELINES = ("1x1", "8x1")  # one token a pass, no drafts
TAU_ALARM = 2.0  # 8.5.4: a set mean below this at width 6 on S1 .. S3 is investigated first
REFERENCE_TOKENS = 32  # S1's reference continuation: the P31 decode golden's greedy ids input_ids[31:63]


def break_even(pass_ms=PASS_MS_PREVIEW_SERVING) -> float:
    """Tokens a pass at which 1 x 6 equals no drafter (1 x 1): 31.67 / 25.67 = 1.23 (8.5.4)."""
    return pass_ms["1x6"] / pass_ms["1x1"]


# ---------------------------------------------------------------------------------------------------------------
# positions (8.2)
# ---------------------------------------------------------------------------------------------------------------
def forced_blocks(start: int, count: int, width: int = FEED_WIDTH) -> list:
    """[(position, rows)]: prompt-forced blocks of up to ``width`` rows covering positions start .. start + count - 1
    in order (the last block holds what is left)."""
    assert count >= 0 and width >= 1 and start >= 0, (start, count, width)
    return [(start + k, min(width, count - k)) for k in range(0, count, width)]


def feed_plan(n_prompt: int, width: int = FEED_WIDTH) -> list:
    """8.2 step 1: the prompt's first N - 1 tokens (positions 0 .. N - 2) as prompt-forced blocks; the last prompt
    token is the plain greedy text's first pass."""
    assert n_prompt >= 1, n_prompt
    return forced_blocks(0, n_prompt - 1, width)


def text_length(tokens: int, widths=WIDTHS) -> int:
    """G, the plain greedy text's length for a walk of ``tokens`` committed tokens: the walk stops at the first block
    behind which it holds at least ``tokens``, so it commits at most tokens - 1 + the widest block; with the text that
    long no block is cut to the text's end (every drafted block runs its full width)."""
    return int(tokens) + max(widths) - 1


def poison_plan(n_prompt: int, n_text: int, width: int = FEED_WIDTH) -> list:
    """8.2 step 2: the positions a walk can commit, N - 1 .. N - 2 + G (the last prompt token's and the text's), as
    prompt-forced blocks of the poison token. (The spec names N - 1 .. N - 1 + T; this covers every position a walk
    of ``text_length`` commits.)"""
    assert n_prompt >= 1 and n_text >= 1, (n_prompt, n_text)
    return forced_blocks(n_prompt - 1, n_text, width)


def poison_token(text, base: int = POISON_BASE, vocab: int | None = None) -> int:
    """The fixed wrong token: the smallest id >= ``base`` that is not in ``text`` (the prompt's last token and the
    plain greedy text: every row the poison writes is then a wrong one)."""
    seen = {int(t) for t in text}
    t = int(base)
    while t in seen:
        t += 1
    assert vocab is None or t < vocab, (t, vocab)
    return t


def compare_text(committed, text) -> tuple:
    """(equal, first difference (index, committed, text) or None): ``committed`` against the first len(committed)
    tokens of the plain greedy ``text``; a committed text longer than ``text`` is unequal."""
    committed, text = [int(t) for t in committed], [int(t) for t in text]
    for k, c in enumerate(committed):
        if k >= len(text):
            return False, (k, c, None)
        if c != text[k]:
            return False, (k, c, text[k])
    return True, None


# ---------------------------------------------------------------------------------------------------------------
# metrics (8.3)
# ---------------------------------------------------------------------------------------------------------------
def spec_result(accepted):
    """reference/dfly2.py SpecResult of drafted blocks' accepted counts (tokens, widths and passes are not used)."""
    from models.experimental.hy4_preview.reference import dfly2 as D

    return D.SpecResult(tokens=[], accepted=[int(a) for a in accepted], widths=[], passes=0)


def expected_tokens(by_depth, w: int) -> float:
    """E(w) = 1 + sum_{j=1}^{w-1} by_depth[j]: committed tokens a block of w rows (the drafts do not depend on the
    rows behind them, so a narrower block accepts min(a, w - 1))."""
    assert 1 <= w <= len(by_depth) + 1, (w, len(by_depth))
    return 1.0 + float(sum(by_depth[: w - 1]))


def metrics(accepted, width: int, depth: int = DEPTH, pass_ms=PASS_MS_PREVIEW_SERVING) -> dict:
    """8.3 of the drafted blocks of a walk at ``width`` (accepted counts, each <= width - 1): blocks, tau, by_depth
    (j = 1 .. min(depth, width - 1): a block of ``width`` rows has width - 1 drafts, so a width-6 walk has no figure
    at j = 6), E(w) for the widths of E_WIDTHS a block of ``width`` rows covers, tokens a second a user from
    ``pass_ms`` for the layouts whose block width those cover, and the baselines without drafts."""
    accepted = [int(a) for a in accepted]
    assert all(0 <= a <= width - 1 for a in accepted), (width, accepted)
    r = spec_result(accepted)
    by = r.by_depth(min(depth, width - 1))
    e = {w: expected_tokens(by, w) for w in E_WIDTHS if w <= width and w <= depth + 1}
    tps = {lay: 1e3 * e[w] / pass_ms[lay] for lay, w in LAYOUT_WIDTH.items() if w in e}
    return {
        "width": int(width),
        "blocks": len(accepted),
        "accepted": sum(accepted),
        "tau": r.tau,
        "by_depth": by,
        "E": e,
        "tokens_s": tps,
        "baseline_tokens_s": {lay: 1e3 / pass_ms[lay] for lay in BASELINES},
    }


def fmt_metrics(m: dict) -> str:
    """A log line's part of ``metrics``."""
    by = ", ".join(f"{v:.3f}" for v in m["by_depth"])
    e = ", ".join(f"E({w}) {v:.3f}" for w, v in m["E"].items())
    tps = ", ".join(f"{k} {v:.2f}" for k, v in m["tokens_s"].items())
    base = ", ".join(f"{k} {v:.2f}" for k, v in m["baseline_tokens_s"].items())
    return (
        f"{m['blocks']} drafted blocks, tau {m['tau']:.3f}; by depth j = 1 .. {len(m['by_depth'])} [{by}]; {e}; "
        f"tokens/s a user (table i) {tps} against no drafts {base}"
    )


def alarm(set_name: str, m: dict, pass_ms=PASS_MS_PREVIEW_SERVING) -> str | None:
    """8.5.4 (an alarm, not a pass mark): a set mean below 2.0 at width 6 on S1 .. S3; below the break-even the
    drafter loses to no drafter in this build."""
    if m["width"] != 6 or set_name not in ("S1", "S2", "S3") or not m["blocks"]:
        return None
    if m["tau"] < break_even(pass_ms):
        return (
            f"{set_name} tau {m['tau']:.3f} at width 6 is below the break-even {break_even(pass_ms):.2f}: the "
            "drafter loses to no drafter in this build"
        )
    if m["tau"] < TAU_ALARM:
        return f"{set_name} tau {m['tau']:.3f} at width 6 is below {TAU_ALARM}: investigate before building on it"
    return None


# ---------------------------------------------------------------------------------------------------------------
# prompt sets (8.1)
# ---------------------------------------------------------------------------------------------------------------
SET_NAMES = ("S1", "S2", "S3", "S4")
# (set, name, prompt tokens the spec gives, generated tokens T): 8.1's table
SPEC_PROMPTS = {
    "S1": (("P31", 31, 256),),
    "S2": (("C", 575, 256), ("E", 533, 256)),
    "S3": (("A", 1056, 256), ("L", 3618, 256), ("P3000", 3000, 128)),
}
S4_COUNT, S4_ABOVE, S4_AT_MOST, S4_TOKENS = 4, 1000, 8000, 512
# The prompts' digests (``digest``) as this host's sources gave them on 2026-12-09 (PromptEncoder of tencent/Hy4,
# revision d5189e504c89): a source file or a template that changed since is a prompt not as recorded, skipped with its
# reason. P31: the P31 goldens' name digest (spec 5.2); P3000: G6's (hy4_decode_L6_P3000_T6 .._4b034a5043cb).
SPEC_DIGESTS = {
    "P31": "2fa5f8fd8b14",
    "C": "b4b65c31f27c",
    "E": "cbc3bd2ef9dd",
    "A": "12526aee290c",
    "L": "f4edbfce09a7",
    "P3000": "4b034a5043cb",
}


def expected_count(sets) -> int:
    """The prompts 8.1 gives the named sets (S4: S4_COUNT bodies)."""
    return sum(S4_COUNT if s == "S4" else len(SPEC_PROMPTS[s]) for s in sets)


def default_dirs() -> dict:
    """The sources' locations (environment, defaults under generated/hy4_preview/): the goldens (G78a / G78d), the
    preview's MTP study (C, E, A, L), the recorded AgentX request bodies (S4), the text heapq P3000 is cut from
    (default: this Python's own heapq.py; its ids are checked against SPEC_DIGESTS and against a P3000 golden's name
    when one exists)."""
    import heapq

    return {
        "golden": os.environ.get(
            "HY4_DF9_GOLDEN_DIR", os.environ.get("HY4_GOLDEN_DIR", "generated/hy4_preview/golden_hy4")
        ),
        "mtp": os.environ.get("HY4_DF9_MTP_DIR", "generated/hy4_preview/mtp"),
        "bodies": os.environ.get("HY4_DF9_BODIES", "generated/hy4_preview/serve_runs/capture1/bodies"),
        "heapq": os.environ.get("HY4_DF9_HEAPQ", heapq.__file__),
    }


@dataclass
class Prompt:
    set: str
    name: str
    ids: list
    tokens: int  # T: the tokens a walk commits
    source: str
    notes: list = field(default_factory=list)
    # (S1: the P31 decode golden's greedy continuation at the job's depth, input_ids[31:63], and its file; else None)
    reference: list | None = None
    reference_source: str = ""

    @property
    def label(self) -> str:
        return f"{self.set}/{self.name}"


@dataclass
class Skipped:
    set: str
    name: str
    reason: str

    @property
    def label(self) -> str:
        return f"{self.set}/{self.name}"


class SourceError(ValueError):
    """A prompt's source is not as 8.1 says: the prompt is skipped with this reason."""


def digest(ids) -> str:
    """hf_harness's name digest of prompt ids: sha256 of the int64 bytes, 12 hex digits."""
    return hashlib.sha256(torch.as_tensor([int(t) for t in ids], dtype=torch.int64).numpy().tobytes()).hexdigest()[:12]


def _name_digest(path) -> str:
    m = re.search(r"_([0-9a-f]{12})\.pt$", str(path))
    return m.group(1) if m else ""


def _goldens(root, pattern) -> list:
    """Golden files matching ``pattern`` in ``root`` and ``root``/wp9 (G78d's directory, 5.2), newest last."""
    found = []
    for d in (Path(root), Path(root) / "wp9"):
        found += [Path(p) for p in glob.glob(str(d / pattern))]
    return sorted(found, key=lambda p: p.stat().st_mtime)


def _json(path) -> object:
    path = Path(path)
    if not path.is_file():
        raise SourceError(f"{path} does not exist")
    try:
        return json.loads(path.read_text())
    except ValueError as e:
        raise SourceError(f"{path} is not JSON: {e}")


def _messages(messages, where) -> list:
    """A chat's messages as the template takes them, checked: a non-empty list of {role, content: str}."""
    if not isinstance(messages, list) or not messages:
        raise SourceError(f"{where}: no list of chat messages")
    for m in messages:
        if not (isinstance(m, dict) and isinstance(m.get("role"), str) and isinstance(m.get("content"), str)):
            raise SourceError(f"{where}: a message is not {{role, content: text}}: {str(m)[:120]}")
    return messages


def _count(ids, want, where) -> list:
    ids = [int(t) for t in ids]
    if len(ids) != want:
        raise SourceError(f"{where}: {len(ids)} tokens, the spec says {want}")
    return ids


class Sources:
    """The prompts of 8.1 from their sources. ``encoder``: fused/serve/prompt.py PromptEncoder of the checkpoint's
    directory (made from ``model_dir`` when not given); ``bos``: the checkpoint's bos_token_id (heapq P3000);
    ``digests``: {name: the prompt's digest as recorded} (default SPEC_DIGESTS; a prompt of S1 .. S3 whose ids give
    another digest is skipped)."""

    def __init__(self, model_dir, dirs=None, encoder=None, bos=None, digests=None):
        self.model_dir = Path(model_dir)
        self.dirs = dict(default_dirs(), **(dirs or {}))
        self.digests = dict(SPEC_DIGESTS if digests is None else digests)
        if encoder is None:
            from models.experimental.hy4_preview.fused.serve import prompt as SP

            encoder = SP.PromptEncoder(str(self.model_dir), incremental=False)
        self.enc = encoder
        if bos is None:
            cfg = json.loads((self.model_dir / "config.json").read_text())
            bos = cfg.get("text_config", {}).get("bos_token_id", cfg.get("bos_token_id"))
        self.bos = None if bos is None else int(bos)

    def chat(self, messages) -> list:
        return [int(t) for t in self.enc.prepare({"messages": messages}).ids]

    # ---- S1: the P31 chat prompt of G78a / G78d
    def p31(self) -> tuple:
        root = self.dirs["golden"]
        found = _goldens(root, "hy4_decode_L78_P31_T*_bfloat16_*.pt")
        if not found:
            raise SourceError(f"no 78-layer P31 decode golden (G78a / G78d) in {root} or {root}/wp9")
        path = found[-1]
        g = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
        meta = g.get("meta", {}) if isinstance(g, dict) else {}
        family = (meta.get("model") or {}).get("family")
        if family != "hy4" or meta.get("prompt_len") != 31 or "input_ids" not in g:
            raise SourceError(f"{path}: meta family {family}, prompt_len {meta.get('prompt_len')} (want hy4, 31)")
        ids = [int(t) for t in g["input_ids"][:31]]
        del g
        if digest(ids) != _name_digest(path):
            raise SourceError(f"{path}: the prompt's digest {digest(ids)} is not the name's")
        # (the ids are tokenised in the checkpoint's directory: its tokenizer gives them back from their text)
        again = [int(t) for t in self.enc.encode_whole(self.enc.tokenizer.decode(ids, skip_special_tokens=False))]
        if again != ids:
            raise SourceError(f"{path}: the checkpoint's tokenizer does not give the golden's ids back from their text")
        return ids, f"{path.name} input_ids[:31]"

    def p31_reference(self, ids, layers: int) -> tuple:
        """(the greedy continuation input_ids[31:63] of the P31 decode golden of ``layers`` layers whose prompt is
        ``ids``, its file name), or (None, the reason): the reference a board run's plain greedy text of S1 is held
        against (the device is BF16: the equal prefix is reported; a first token that differs fails the job)."""
        root = self.dirs["golden"]
        found = _goldens(root, f"hy4_decode_L{int(layers)}_P31_T*_bfloat16_{digest(ids)}.pt")
        if not found:
            return None, f"no {layers}-layer P31 decode golden of this prompt in {root} or {root}/wp9"
        path = found[-1]
        g = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
        meta = g.get("meta", {}) if isinstance(g, dict) else {}
        family = (meta.get("model") or {}).get("family")
        got = [int(t) for t in g["input_ids"]] if "input_ids" in g else []
        del g
        if family != "hy4" or meta.get("num_layers") != int(layers) or got[:31] != [int(t) for t in ids]:
            return None, f"{path.name}: family {family}, num_layers {meta.get('num_layers')}, or another prompt"
        ref = got[31 : 31 + REFERENCE_TOKENS]
        if not ref:
            return None, f"{path.name}: no greedy ids behind the prompt"
        return ref, f"{path.name} input_ids[31:{31 + len(ref)}]"

    # ---- S2: C and E of the preview's MTP study (chat messages; the recordings' seq 0, rec_C.log / rec_E.log)
    def study_chat(self, name: str, want: int) -> tuple:
        file = {"C": "jobs_cd.json", "E": "jobs_e.json"}[name]
        path = Path(self.dirs["mtp"]) / file
        d = _json(path)
        if not isinstance(d, dict) or not isinstance(d.get("prompts"), list) or not d["prompts"]:
            raise SourceError(f"{path}: no 'prompts' list")
        p = d["prompts"][0]
        if not isinstance(p, dict) or "messages" not in p:
            raise SourceError(f"{path}: prompts[0] holds no chat messages")
        ids = _count(self.chat(_messages(p["messages"], f"{path} prompts[0]")), want, f"{path} prompts[0]")
        return ids, f"{file} prompts[0] (chat messages)"

    # ---- S3: A and L (token blocks: the study's three turns, gen_rec.py build_ids) and heapq P3000 (G78d)
    def study_blocks(self, name: str, want: int) -> tuple:
        file = {"A": "agentx_prompts.json", "L": "agentx_prompts_long.json"}[name]
        path = Path(self.dirs["mtp"]) / file
        d = _json(path)
        if not isinstance(d, dict) or not isinstance(d.get("prompts"), list) or not d["prompts"]:
            raise SourceError(f"{path}: no 'prompts' list")
        p = d["prompts"][0]
        blocks = p.get("text_blocks") if isinstance(p, dict) else None
        if not isinstance(blocks, list) or len(blocks) < 11 or not all(isinstance(b, str) for b in blocks):
            raise SourceError(f"{path}: prompts[0] has no list of at least 11 text blocks")
        # (the study's prompt: blocks 0 .. 7 a user turn, 8 .. 9 the assistant's, 10 .. the user's again)
        messages = [
            {"role": "user", "content": "".join(blocks[:8])},
            {"role": "assistant", "content": "".join(blocks[8:10])},
            {"role": "user", "content": "".join(blocks[10:])},
        ]
        ids = _count(self.chat(messages), want, f"{path} prompts[0]")
        return ids, f"{file} prompts[0] ({len(blocks)} text blocks as three turns)"

    def heapq(self, want: int = 3000) -> tuple:
        path = Path(self.dirs["heapq"])
        if not path.is_file():
            raise SourceError(f"{path} does not exist")
        if self.bos is None:
            raise SourceError("the checkpoint's config has no bos_token_id")
        # (hf_harness prompt_ids_from_text: BOS + the text's tokens, cut)
        ids = [self.bos] + [int(t) for t in self.enc.encode_whole(path.read_text())]
        if len(ids) < want:
            raise SourceError(f"{path}: {len(ids)} tokens, fewer than {want}")
        ids = ids[:want]
        names = _goldens(self.dirs["golden"], f"hy4_decode_L*_P{want}_T*_bfloat16_*.pt")
        if names and digest(ids) not in {_name_digest(p) for p in names}:
            known = sorted({_name_digest(p) for p in names})
            raise SourceError(f"{path}: the ids' digest {digest(ids)} is none of the P{want} goldens' {known}")
        pinned = self.digests.get(f"P{want}")
        if not names and pinned is None:
            # (the text is whichever heapq.py this Python ships: never taken unchecked)
            raise SourceError(f"{path}: no P{want} golden and no recorded digest to check the ids against")
        check = [f"digest {digest(ids)}"]
        if names:
            check.append(f"= {names[-1].name}")
        if pinned is not None:
            check.append(f"(recorded {pinned})")
        return ids, f"BOS + {path} cut to {want} ({' '.join(check)})"

    # ---- S4: four recorded AgentX bodies, the shortest above 1,000 and at most 8,000 prompt tokens
    def bodies(self) -> tuple:
        """([(name, ids, source)], [Skipped]): the S4_COUNT shortest bodies in (S4_ABOVE, S4_AT_MOST] tokens."""
        root = Path(self.dirs["bodies"])
        files = sorted(root.glob("*.json")) if root.is_dir() else []
        if not files:
            return [], [Skipped("S4", f"#{k + 1}", f"no request bodies in {root}") for k in range(S4_COUNT)]
        found, bad = [], []
        for f in files:
            try:
                body = _json(f)
                if not isinstance(body, dict):
                    raise SourceError(f"{f}: not a request body")
                _messages(body.get("messages"), str(f))
                ids = [int(t) for t in self.enc.prepare(body).ids]
            except (SourceError, ValueError, KeyError, TypeError, RuntimeError) as e:
                # (a body the template or the tokenizer refuses is one not read, as one that is not JSON)
                bad.append(str(e) if isinstance(e, SourceError) else f"{f}: {type(e).__name__}: {str(e)[:120]}")
                continue
            if S4_ABOVE < len(ids) <= S4_AT_MOST:
                found.append((len(ids), f.stem, ids))
        found.sort(key=lambda v: (v[0], v[1]))
        out = [(stem, ids, f"{root.name}/{stem}.json as recorded ({n} tokens)") for n, stem, ids in found[:S4_COUNT]]
        skipped = [
            Skipped("S4", f"#{k + 1}", f"{len(found)} bodies of {len(files)} in ({S4_ABOVE}, {S4_AT_MOST}] tokens")
            for k in range(len(out), S4_COUNT)
        ]
        if bad:
            skipped.append(Skipped("S4", "unread", f"{len(bad)} files not read: {bad[:2]}"))
        return out, skipped

    # ---- the sets
    def load(self, sets, tokens: int | None = None, ck=None, layers: int | None = None) -> tuple:
        """([Prompt], [Skipped]) of the named sets in order; ``tokens`` overrides every T; ``ck``: the checkpoint
        whose vision ids no prompt may hold (assert_text_only); a prompt with a recorded digest (``digests``) must
        give it; ``layers``: the job's depth, for S1's reference continuation (``p31_reference``)."""
        from models.experimental.hy4_preview.checkpoint import assert_text_only

        prompts, skipped = [], []
        for s in sets:
            if s not in SET_NAMES:
                raise ValueError(f"no prompt set {s} (sets {SET_NAMES})")
            if s == "S4":
                got, sk = self.bodies()
                items = [(name, (lambda ids=ids, src=src: (ids, src)), S4_TOKENS) for name, ids, src in got]
                skipped += sk
            else:
                items = []
                for name, want, T in SPEC_PROMPTS[s]:
                    if name == "P31":
                        fn = self.p31
                    elif name in ("C", "E"):
                        fn = lambda name=name, want=want: self.study_chat(name, want)
                    elif name in ("A", "L"):
                        fn = lambda name=name, want=want: self.study_blocks(name, want)
                    else:
                        fn = lambda want=want: self.heapq(want)
                    items.append((name, fn, T))
            for name, fn, T in items:
                try:
                    ids, src = fn()
                    assert_text_only(ids, ck)
                    want = self.digests.get(name) if s != "S4" else None
                    if want is not None and digest(ids) != want:
                        raise SourceError(f"{src}: the ids' digest {digest(ids)} is not the recorded {want}")
                except (SourceError, ValueError, OSError, KeyError, RuntimeError) as e:
                    skipped.append(Skipped(s, name, str(e)))
                    continue
                prompt = Prompt(s, name, ids, int(tokens) if tokens else T, src)
                if name == "P31" and layers is not None:
                    ref, why = self.p31_reference(ids, layers)
                    prompt.reference, prompt.reference_source = ref, why
                prompts.append(prompt)
        return prompts, skipped


# ---------------------------------------------------------------------------------------------------------------
# the record
# ---------------------------------------------------------------------------------------------------------------
def pooled(prompts_runs, width: int) -> list:
    """The accepted counts of every drafted block at ``width`` over a list of prompt records (8.3's per-set and
    overall figures: the blocks pooled)."""
    out = []
    for rec in prompts_runs:
        run = rec.get("runs", {}).get(str(width))
        if run:
            out += [b["a"] for b in run["blocks"] if not b.get("cut")]
    return out


def same_anchor_drafts(wide, narrow) -> tuple:
    """(blocks at a position both walks drafted from, of them those whose first drafts agree): the drafts of a block
    do not depend on the rows behind it (8.3: ``dfly_attn_causal``), so where the width-6 walk drafts from the
    same position as the width-7 one its drafts are the width-7 block's first ones. Cut blocks left out."""
    by = {int(b["position"]): list(b["drafts"]) for b in wide if not b.get("cut")}
    common = equal = 0
    for b in narrow:
        if b.get("cut") or int(b["position"]) not in by:
            continue
        common += 1
        d = list(b["drafts"])
        equal += by[int(b["position"])][: len(d)] == d
    return common, equal


def counter_delta(before: dict, after: dict) -> dict:
    """The walk driver's counters a run added (DecodeModel.walk_stats is cumulative)."""
    return {k: int(after[k]) - int(before.get(k, 0)) for k in after if isinstance(after[k], int)}


def write_record(path, record: dict) -> None:
    """The record as JSON, written whole (a temporary file renamed: a job stopped meanwhile leaves the last one)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=1))
    tmp.replace(path)
