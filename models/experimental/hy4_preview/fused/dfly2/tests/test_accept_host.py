# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks of WP9's record arithmetic and prompt sets (fused/dfly2/accept.py; hy4_specs/hy4_backbone_decode_spec.md
section 8, B9), which fused/dfly2/tests/test_accept_board.py uses:

* the feed and poison plans: prompt-forced blocks of 7 rows that cover exactly the positions 8.2 names, in order; the
  text's length that keeps every drafted block of a walk whole; the poison token is in no row it overwrites;
* the metrics of a scripted list of accepted counts: SpecResult.by_depth, tau, E(w), tokens a second a user from the
  pass-time table (i) against no drafts, the break-even and the 8.5.4 alarm;
* the drafts of the two walks at a common position, the pooled blocks, the driver's counters of a run;
* the prompt sources on synthetic files (a source not as 8.1 says is skipped with its reason, never guessed at: its
  shape, its length, its recorded digest; the turns of A and L; the newest P31 golden; S1's reference continuation)
  and, when the checkpoint and the files are on this host, S1 .. S3 from the real sources at 8.1's token counts and
  recorded digests.

    pytest models/experimental/hy4_preview/fused/dfly2/tests/test_accept_host.py
"""

import json
import os
from types import SimpleNamespace

import pytest
import torch

from models.experimental.hy4_preview.fused.dfly2 import accept as A
from models.experimental.hy4_preview.reference import dfly2 as D


# ---------------------------------------------------------------------------------------------- positions
def covered(plan) -> list:
    return [p + j for p, rows in plan for j in range(rows)]


@pytest.mark.parametrize("n_prompt", [1, 2, 8, 9, 31, 575, 3000, 3618])
def test_feed_plan(n_prompt):
    plan = A.feed_plan(n_prompt)
    assert covered(plan) == list(range(n_prompt - 1))  # positions 0 .. N - 2, each once, in order
    assert all(1 <= rows <= 7 for _, rows in plan) and all(rows == 7 for _, rows in plan[:-1])
    assert len(plan) == -(-(n_prompt - 1) // 7)


@pytest.mark.parametrize("n_prompt, tokens", [(31, 256), (575, 256), (3000, 128), (2, 1), (16, 8)])
def test_poison_plan(n_prompt, tokens):
    G = A.text_length(tokens)
    assert G == tokens + 6
    plan = A.poison_plan(n_prompt, G)
    # (N - 1 .. N - 2 + G: the last prompt token's position and every position a walk of G commits; a superset of the
    # spec's N - 1 .. N - 1 + T)
    assert covered(plan) == list(range(n_prompt - 1, n_prompt - 1 + G))
    assert set(range(n_prompt - 1, n_prompt + tokens)) <= set(covered(plan))
    assert all(rows == 7 for _, rows in plan[:-1]) and 1 <= plan[-1][1] <= 7


def test_text_length_keeps_blocks_whole():
    """A walk that stops at the first block behind which it holds >= T tokens never reaches the text's end: every
    block it starts before that has its full width (walk_from: rows = min(width, start + G - P))."""
    for T in (1, 7, 8, 128, 256):
        G = A.text_length(T)
        for width in A.WIDTHS:
            for committed in range(T):  # (a block starts while fewer than T tokens are committed)
                assert min(width, G - committed) == width
            assert T - 1 + width <= G  # (the most a walk commits)


def test_poison_token():
    assert A.poison_token([5, 6, 7]) == A.POISON_BASE
    assert A.poison_token([1000, 1001, 1003, 7]) == 1002
    assert A.poison_token(range(1000, 1010), base=1000) == 1010
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
        A.poison_token(range(1000, 1010), vocab=1005)


def test_compare_text():
    assert A.compare_text([1, 2, 3], [1, 2, 3, 4]) == (True, None)
    assert A.compare_text([1, 9, 3], [1, 2, 3]) == (False, (1, 9, 2))
    assert A.compare_text([1, 2, 3], [1, 2]) == (False, (2, 3, None))
    assert A.compare_text([], [1]) == (True, None)


# ---------------------------------------------------------------------------------------------- metrics
ACCEPTED = [0, 6, 3, 1, 6, 2]  # six drafted blocks of width 7


def test_metrics_width7():
    m = A.metrics(ACCEPTED, 7)
    want_by = [5 / 6, 4 / 6, 3 / 6, 2 / 6, 2 / 6, 2 / 6]  # a >= j, j = 1 .. 6
    assert m["by_depth"] == pytest.approx(want_by)
    ref = D.SpecResult(tokens=[], accepted=ACCEPTED, widths=[], passes=0)
    assert m["by_depth"] == ref.by_depth(6) and m["tau"] == ref.tau
    assert m["tau"] == pytest.approx((1 + 7 + 4 + 2 + 7 + 3) / 6) == pytest.approx(4.0)
    assert m["blocks"] == 6 and m["accepted"] == 18 and m["width"] == 7
    assert sorted(m["E"]) == [2, 4, 6, 7]
    assert m["E"][2] == pytest.approx(1 + 5 / 6)
    assert m["E"][4] == pytest.approx(1 + (5 + 4 + 3) / 6)
    assert m["E"][6] == pytest.approx(1 + 16 / 6)
    assert m["E"][7] == pytest.approx(m["tau"])  # (E at the walk's own width is its tau)
    # E(w) = the mean of 1 + min(a, w - 1): a narrower block accepts what this one did, up to its drafts
    for w in (2, 4, 6, 7):
        assert m["E"][w] == pytest.approx(sum(1 + min(a, w - 1) for a in ACCEPTED) / len(ACCEPTED))
    ms = A.PASS_MS_PREVIEW_SERVING
    assert m["tokens_s"] == pytest.approx(
        {
            "1x7": 1e3 * 4.0 / 32.90,
            "1x6": 1e3 * (1 + 16 / 6) / 31.67,
            "4+4": 1e3 * 3.0 / 32.67,
            "2+2+2+2": 1e3 * (1 + 5 / 6) / 32.33,
        }
    )
    assert m["baseline_tokens_s"] == pytest.approx({"1x1": 1e3 / ms["1x1"], "8x1": 1e3 / ms["8x1"]})
    assert m["baseline_tokens_s"]["1x1"] == pytest.approx(38.956, abs=1e-3)


def test_metrics_width6_and_empty():
    m = A.metrics([min(a, 5) for a in ACCEPTED], 6)
    assert sorted(m["E"]) == [2, 4, 6] and sorted(m["tokens_s"]) == ["1x6", "2+2+2+2", "4+4"]
    # (a block of 6 rows has 5 drafts: no figure at j = 6)
    assert m["by_depth"] == pytest.approx([5 / 6, 4 / 6, 3 / 6, 2 / 6, 2 / 6]) and m["E"][6] == pytest.approx(m["tau"])
    assert "j = 1 .. 5" in A.fmt_metrics(m)
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
        A.metrics([6], 6)  # (a block of 6 rows has 5 drafts)
    e = A.metrics([], 7)
    assert e["blocks"] == 0 and e["tau"] == 0.0 and e["by_depth"] == [0.0] * 6 and e["E"][7] == 1.0
    assert "tau" in A.fmt_metrics(m)


def test_break_even_and_alarm():
    assert A.break_even() == pytest.approx(31.67 / 25.67) and round(A.break_even(), 2) == 1.23
    m = lambda accepted, width=6: A.metrics(accepted, width)
    assert A.alarm("S1", m([5, 5])) is None  # tau 6
    assert "below 2.0" in A.alarm("S2", m([1, 0, 1]))  # tau 1.67
    assert "below 2.0" in A.alarm("S3", m([0, 0, 0, 1]))  # tau 1.25 > 1.23: below 2.0, not below the break-even
    assert "break-even" not in A.alarm("S3", m([0, 0, 0, 1]))
    assert "break-even" in A.alarm("S3", m([0, 0, 0, 0, 0, 1]))  # tau 1.17
    assert A.alarm("S4", m([0])) is None and A.alarm("S1", m([0], 7)) is None and A.alarm("S1", m([])) is None


# ---------------------------------------------------------------------------------------------- the record
def block(position, a, drafts, cut=False):
    return {"position": position, "a": a, "drafts": drafts, "cut": cut, "width": len(drafts) + 1}


def test_same_anchor_drafts():
    wide = [block(30, 2, [1, 2, 3, 4, 5, 6]), block(33, 0, [7, 8, 9, 10, 11, 12]), block(40, 6, [0] * 6, cut=True)]
    narrow = [block(30, 2, [1, 2, 3, 4, 5]), block(33, 0, [7, 8, 0, 10, 11]), block(36, 1, [1] * 5), block(40, 0, [0])]
    assert A.same_anchor_drafts(wide, narrow) == (2, 1)


def test_pooled_and_counters():
    recs = [
        {
            "set": "S1",
            "runs": {"7": {"blocks": [block(1, 3, [0] * 6), block(5, 0, [], cut=True)]}, "6": {"blocks": []}},
        },
        {"set": "S2", "runs": {"7": {"blocks": [block(1, 6, [0] * 6)]}, "6": {"blocks": [block(1, 5, [0] * 5)]}}},
    ]
    assert A.pooled(recs, 7) == [3, 6] and A.pooled(recs, 6) == [5]
    before = {"host": 3, "device": 10, "mismatch": 0, "fallback": 0, "dropped": 1}
    after = {"host": 5, "device": 40, "mismatch": 0, "fallback": 1, "dropped": 2, "faults": 0}
    assert A.counter_delta(before, after) == {
        "host": 2,
        "device": 30,
        "mismatch": 0,
        "fallback": 1,
        "dropped": 1,
        "faults": 0,
    }


def test_write_record(tmp_path):
    path = tmp_path / "wp9" / "job.json"
    A.write_record(path, {"a": [1, 2]})
    A.write_record(path, {"a": [1, 2, 3]})
    assert json.loads(path.read_text()) == {"a": [1, 2, 3]} and not list(path.parent.glob("*.tmp"))


# ---------------------------------------------------------------------------------------------- the sources
ROLE = {"user": 1, "assistant": 2}  # FakeEncoder's id of a message's role marker


class FakeEncoder:
    """A tokenizer of one id a character (PromptEncoder's interface as Sources uses it); a chat's message is its role
    marker (ROLE, 3 for another role) and its characters, so the turns are seen."""

    def __init__(self):
        self.tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=False: "".join(chr(i) for i in ids))

    def encode_whole(self, text):
        return [ord(c) for c in text]

    def prepare(self, body):
        return SimpleNamespace(
            ids=[t for m in body["messages"] for t in [ROLE.get(m["role"], 3)] + self.encode_whole(m["content"])]
        )


def fake_sources(tmp_path, digests=None, **dirs):
    """Sources on synthetic files; ``digests``: the recorded digests (none by default: the synthetic prompts have
    their own)."""
    d = {"golden": str(tmp_path / "golden"), "mtp": str(tmp_path / "mtp"), "bodies": str(tmp_path / "bodies")}
    d["heapq"] = str(tmp_path / "heapq.py")
    d.update(dirs)
    for k in ("golden", "mtp", "bodies"):
        os.makedirs(d[k], exist_ok=True)
    return A.Sources(tmp_path, dirs=d, encoder=FakeEncoder(), bos=7, digests=digests or {})


def heapq_ids(char="h", want=3000):
    """The ids Sources.heapq makes of a synthetic heapq.py of one character: BOS (7) + the characters, cut."""
    return [7] + [ord(char)] * (want - 1)


def p31_golden(root, ids, layers=78, mtime=None, name_digest=None, family="hy4", text=32):
    """A synthetic P31 decode golden: prompt ``ids`` (31) and ``text`` greedy ids behind it (100, 101, ..)."""
    path = root / f"hy4_decode_L{layers}_P31_T{text}_bfloat16_{name_digest or A.digest(ids)}.pt"
    meta = {"model": {"family": family}, "prompt_len": 31, "num_layers": layers}
    torch.save({"meta": meta, "input_ids": torch.tensor(list(ids) + list(range(100, 100 + text)))}, str(path))
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def write(path, obj):
    path.write_text(json.dumps(obj))


def test_sources_as_the_spec_says(tmp_path):
    src = fake_sources(tmp_path, digests={"P3000": A.digest(heapq_ids())})
    mtp = tmp_path / "mtp"
    write(mtp / "jobs_cd.json", {"prompts": [{"kind": "x", "messages": [{"role": "user", "content": "c" * 574}]}]})
    write(mtp / "jobs_e.json", {"prompts": [{"kind": "x", "messages": [{"role": "user", "content": "e" * 532}]}]})
    # (1,053 characters and 3 role markers: three turns, blocks 0 .. 7 the user's, 8 .. 9 the assistant's, 10 .. the
    # user's)
    blocks = ["a" * 50] * 8 + ["b" * 28] * 2 + ["c" * 100] * 5 + ["c" * 97]
    write(mtp / "agentx_prompts.json", {"prompts": [{"blocks": [], "text_blocks": blocks}]})
    (tmp_path / "heapq.py").write_text("h" * 3500)
    prompts, skipped = src.load(["S2", "S3"], ck=SimpleNamespace(vision_token_ids=()))
    got = {p.label: (len(p.ids), p.tokens) for p in prompts}
    assert got == {"S2/C": (575, 256), "S2/E": (533, 256), "S3/A": (1056, 256), "S3/P3000": (3000, 128)}
    a = [p for p in prompts if p.name == "A"][0]
    assert a.ids == [1] + [ord("a")] * 400 + [2] + [ord("b")] * 56 + [1] + [ord("c")] * 597
    assert [p.ids for p in prompts if p.name == "P3000"] == [heapq_ids()]  # (BOS in front of the text)
    assert [s.label for s in skipped] == ["S3/L"] and "does not exist" in skipped[0].reason
    prompts, _ = src.load(["S2"], tokens=12, ck=SimpleNamespace(vision_token_ids=()))
    assert {p.tokens for p in prompts} == {12}
    assert A.expected_count(["S1", "S2", "S3"]) == 6 and A.expected_count(["S4"]) == 4


def test_sources_not_as_the_spec_says(tmp_path):
    """A source of another shape or length is skipped with its reason, never guessed at."""
    src = fake_sources(tmp_path)
    mtp = tmp_path / "mtp"
    write(mtp / "jobs_cd.json", {"prompts": [{"blocks": [[1, 2]]}]})  # (prompts[0] holds no chat messages)
    write(mtp / "jobs_e.json", {"prompts": [{"messages": [{"role": "user", "content": "e" * 531}]}]})  # (532 tokens)
    write(mtp / "agentx_prompts.json", {"prompts": [{"text_blocks": ["x"] * 5}]})  # (fewer than 11 blocks)
    (mtp / "agentx_prompts_long.json").write_text("not json")
    (tmp_path / "heapq.py").write_text("h" * 100)  # (fewer than 3,000 tokens)
    prompts, skipped = src.load(["S1", "S2", "S3"], ck=SimpleNamespace(vision_token_ids=()))
    assert prompts == []
    why = {s.label: s.reason for s in skipped}
    assert sorted(why) == ["S1/P31", "S2/C", "S2/E", "S3/A", "S3/L", "S3/P3000"]
    assert (
        "G78a" in why["S1/P31"] and "no chat messages" in why["S2/C"] and "532 tokens, the spec says 533" in why["S2/E"]
    )
    assert "11 text blocks" in why["S3/A"] and "not JSON" in why["S3/L"] and "fewer than 3000" in why["S3/P3000"]


def test_sources_text_only(tmp_path):
    src = fake_sources(tmp_path)
    write(tmp_path / "mtp" / "jobs_e.json", {"prompts": [{"messages": [{"role": "user", "content": "e" * 532}]}]})
    ck = SimpleNamespace(vision_token_ids=(ord("e"),), name="tencent/Hy4")
    prompts, skipped = src.load(["S2"], ck=ck)
    assert prompts == [] and {s.label for s in skipped} == {"S2/C", "S2/E"} and "vision token" in skipped[1].reason


def test_sources_heapq_digest(tmp_path):
    """heapq P3000's ids against a P3000 golden's name digest when one exists (G6 / G78b / G78d) and against the
    recorded digest; with neither the text is not taken."""
    src = fake_sources(tmp_path)
    (tmp_path / "heapq.py").write_text("h" * 3500)
    with pytest.raises(A.SourceError, match="no recorded digest"):  # allow-pytest.raises: the source check
        src.heapq(3000)
    ids = heapq_ids()
    (tmp_path / "golden" / f"hy4_decode_L6_P3000_T6_bfloat16_{A.digest(ids)}.pt").write_bytes(b"")
    assert src.heapq(3000)[0] == ids
    (tmp_path / "heapq.py").write_text("g" * 3500)
    with pytest.raises(A.SourceError, match="none of the P3000 goldens"):  # allow-pytest.raises: the source check
        src.heapq(3000)
    # (the recorded digest alone: another text is skipped by load, the recorded one taken)
    os.remove(tmp_path / "golden" / f"hy4_decode_L6_P3000_T6_bfloat16_{A.digest(ids)}.pt")
    src = fake_sources(tmp_path, digests={"P3000": A.digest(ids)})
    prompts, skipped = src.load(["S3"], ck=SimpleNamespace(vision_token_ids=()))
    assert "P3000" not in [p.name for p in prompts]
    assert "is not the recorded " + A.digest(ids) in {s.name: s.reason for s in skipped}["P3000"]
    (tmp_path / "heapq.py").write_text("h" * 3500)
    prompts, _ = src.load(["S3"], ck=SimpleNamespace(vision_token_ids=()))
    assert [p.ids for p in prompts if p.name == "P3000"] == [ids]


def test_sources_recorded_digest(tmp_path):
    """A prompt whose ids are not the recorded ones (a source file or the template changed) is skipped."""
    mtp = tmp_path / "mtp"
    os.makedirs(mtp, exist_ok=True)
    write(mtp / "jobs_e.json", {"prompts": [{"messages": [{"role": "user", "content": "e" * 532}]}]})
    want = A.digest([1] + [ord("e")] * 532)
    prompts, _ = fake_sources(tmp_path, digests={"E": want}).load(["S2"], ck=SimpleNamespace(vision_token_ids=()))
    assert [p.name for p in prompts] == ["E"]
    write(mtp / "jobs_e.json", {"prompts": [{"messages": [{"role": "system", "content": "e" * 532}]}]})
    prompts, skipped = fake_sources(tmp_path, digests={"E": want}).load(["S2"], ck=SimpleNamespace(vision_token_ids=()))
    assert prompts == [] and "is not the recorded" in {s.name: s.reason for s in skipped}["E"]


def test_sources_p31_newest_and_reference(tmp_path):
    """S1: the newest 78-layer P31 golden's prompt; the reference continuation from the golden of the job's depth."""
    src = fake_sources(tmp_path)
    golden = tmp_path / "golden"
    old, new = [65 + k for k in range(31)], [97 + (k % 26) for k in range(31)]
    p31_golden(golden, old, mtime=1_000_000)
    p31_golden(golden, new, mtime=2_000_000)
    p31_golden(golden, new, layers=6, mtime=1_500_000)
    prompts, skipped = src.load(["S1"], ck=SimpleNamespace(vision_token_ids=()), layers=6)
    assert skipped == [] and [p.ids for p in prompts] == [new]
    assert prompts[0].reference == list(range(100, 132)) and "_L6_P31_T32_" in prompts[0].reference_source
    prompts, _ = src.load(["S1"], ck=SimpleNamespace(vision_token_ids=()), layers=12)
    assert prompts[0].reference is None and "no 12-layer P31 decode golden" in prompts[0].reference_source
    prompts, _ = src.load(["S1"], ck=SimpleNamespace(vision_token_ids=()))
    assert prompts[0].reference is None
    # (a name whose digest is not its prompt's: skipped)
    p31_golden(golden, old, mtime=3_000_000, name_digest="0" * 12)
    prompts, skipped = src.load(["S1"], ck=SimpleNamespace(vision_token_ids=()))
    assert prompts == [] and "is not the name's" in skipped[0].reason


def test_sources_s4(tmp_path):
    src = fake_sources(tmp_path)
    lengths = {"00001": 500, "00002": 1001, "00003": 9000, "00004": 1500, "00005": 1200, "00006": 8000, "00007": 1000}
    for stem, n in lengths.items():  # (n tokens: the role marker and n - 1 characters)
        write(
            tmp_path / "bodies" / f"{stem}.json",
            {"messages": [{"role": "user", "content": "x" * (n - 1)}], "model": "m"},
        )
    prompts, skipped = src.load(["S4"], ck=SimpleNamespace(vision_token_ids=()))
    # (the four shortest above 1,000 and at most 8,000 tokens, as recorded)
    assert [(p.name, len(p.ids), p.tokens) for p in prompts] == [
        ("00002", 1001, 512),
        ("00005", 1200, 512),
        ("00004", 1500, 512),
        ("00006", 8000, 512),
    ]
    assert skipped == []
    os.remove(tmp_path / "bodies" / "00006.json")
    prompts, skipped = src.load(["S4"], ck=SimpleNamespace(vision_token_ids=()))
    assert len(prompts) == 3 and [s.label for s in skipped] == ["S4/#4"]
    # (a body the template refuses is one not read, not the job's end)
    write(tmp_path / "bodies" / "00008.json", {"messages": [{"role": "user", "content": "x" * 1100}], "model": "m"})
    enc = src.enc

    class Refusing(FakeEncoder):
        def prepare(self, body):
            if len(body["messages"][0]["content"]) == 1100:
                raise ValueError("the template refuses it")
            return enc.prepare(body)

    src.enc = Refusing()
    prompts, skipped = src.load(["S4"], ck=SimpleNamespace(vision_token_ids=()))
    assert len(prompts) == 3 and [s.label for s in skipped] == ["S4/#4", "S4/unread"]
    assert "the template refuses it" in skipped[1].reason


# ---------------------------------------------------------------------------------------------- the real sources
def real_sources():
    """Sources of this host's Hy4 checkpoint (HY4_HF_MODEL, family hy4) with its PromptEncoder, or a skip."""
    root = os.environ.get("HY4_HF_MODEL")
    if not root or not os.path.isfile(os.path.join(root, "tokenizer.json")):
        pytest.skip("HY4_HF_MODEL: the Hy4 checkpoint's directory (HY4_FAMILY=hy4)")
    from models.experimental.hy4_preview.checkpoint import checkpoint

    ck = checkpoint(root)
    if ck.family != "hy4":
        pytest.skip(f"the checkpoint is {ck.name}, not tencent/Hy4")
    try:
        src = A.Sources(root)
    except ImportError as e:
        pytest.skip(f"the plugin's PromptEncoder: {e}")
    missing = [d for k, d in src.dirs.items() if not os.path.exists(d)]
    if missing:
        pytest.skip(f"the sources of 8.1 are not on this host: {missing}")
    return src, ck


def test_real_sources_s1_s3():
    """S1 .. S3 from this host's files, tokenised in the Hy4 directory: none skipped, 8.1's token counts."""
    src, ck = real_sources()
    prompts, skipped = src.load(["S1", "S2", "S3"], ck=ck)
    assert not skipped, [(s.label, s.reason) for s in skipped]
    got = {p.label: (len(p.ids), p.tokens) for p in prompts}
    assert got == {
        "S1/P31": (31, 256),
        "S2/C": (575, 256),
        "S2/E": (533, 256),
        "S3/A": (1056, 256),
        "S3/L": (3618, 256),
        "S3/P3000": (3000, 128),
    }, got
    # (the prompts as recorded: the turns of A and L, the newest P31 golden, the template; pinned here too)
    assert {p.name: A.digest(p.ids) for p in prompts} == {
        "P31": "2fa5f8fd8b14",
        "C": "b4b65c31f27c",
        "E": "cbc3bd2ef9dd",
        "A": "12526aee290c",
        "L": "f4edbfce09a7",
        "P3000": "4b034a5043cb",
    }
    assert A.SPEC_DIGESTS == {p.name: A.digest(p.ids) for p in prompts}
    for layers in (6, 78):  # (S1's reference continuation: the P31 decode goldens of 6 and of 78 layers)
        (p31,) = src.load(["S1"], ck=ck, layers=layers)[0]
        assert p31.reference is not None and len(p31.reference) == A.REFERENCE_TOKENS, p31.reference_source
