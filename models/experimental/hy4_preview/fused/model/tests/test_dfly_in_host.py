# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The two IN programs of a DFly2 pass WITH a draft section (spec hy4_specs/dfly2_device_spec.md 3.6, WP6), host
only: no ttnn, nothing on a device.

    form 3 (D-in)          fused/model/walk.py dfly_in_walk; kernels/dfly_in.hpp walk3 (embed_hub.cpp HY4_IN_WALK == 3)
    form 4 (verify's IN)   dfly_in_feed; feed4 (HY4_IN_WALK == 4)

  test_forms_against_form_2       on random pages: form 4 after form 3 feeds what form 2 (dfly_walk + dfly_fed) feeds,
        with the same positions, sources and forced page behind; the broadcast's table ids (the mask id on DRAFT
        rows), its sources and starts; the BLOCK page is the broadcast's src | start
  test_recorded_passes            the emulated loop of test_walk_dfly_host.py (device passes, host-written passes with
        DRAFT rows behind layout changes, prompt-forced blocks, rows beyond last, fallbacks) with forms 3 and 4 in
        place of form 2: the same committed text; every pass's pages recorded, and on each the starts are the
        block's first row's position and a first row has start == position
  test_kernel_header              kernels/dfly_in.hpp compiled on the host (host_dfly_in.cpp) == the two functions
        (and form 5's prev5 == walk.py dfly_prev, WP7) on the recorded and the random pages, word for word (ids outside the table, both forced bits, broken
        wiring words, sticky pages, idle rows, NONE sources)
  test_embed_hub_text_unchanged   embed_hub.cpp preprocessed with HY4_IN_WALK off, == 1 and == 2 is the text of the
        commit before WP6 (the preview's form and the DFly2 form without a draft section compile what they compiled)
  test_embed_hub_text_unchanged_by_form_5   (WP7) off and forms 1 .. 4 preprocess to the board-proven WP6 commit's text

Lines start with HY4_DF6.
"""

import os
import random
import re
import subprocess
from pathlib import Path

import pytest

from models.experimental.hy4_preview.fused.model import walk as W
from models.experimental.hy4_preview.fused.model.tests import test_walk_dfly_host as T

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parent / "kernels"
VOCAB = 120832
MASK = W.MASK_ID
BASE = os.environ.get("HY4_DF6_BASE", "b3b467fd81b")  # the commit before WP6 (round 2 of DFly2)


def form2(page, ids, forced, source, drafts, vocab=VOCAB):
    """What form 2 leaves: (fed 16 words, sources 16 words, forced page behind)."""
    tokens, positions, kinds, src = W.dfly_walk(page, ids, forced, source)
    fed = W.dfly_fed(tokens, kinds, drafts, vocab=vocab)
    return fed + list(positions), [int(v) for v in src] + [W.NONE] * 8, W.dfly_forced_after(forced)


def split(page, ids, forced, source, drafts, vocab=VOCAB):
    """Forms 3 then 4: (broadcast, fed after 3, sources, clear, fed after 4, forced page behind)."""
    bcast, fed3, src16, clear = W.dfly_in_walk(page, ids, forced, source, vocab, MASK)
    fed4 = W.dfly_in_feed(fed3, drafts, vocab)
    behind = [0] * len(forced) if clear else list(forced)
    return bcast, fed3, src16, clear, fed4, behind


def check_case(page, ids, forced, source, drafts, vocab=VOCAB):
    """The split forms against form 2 and the broadcast's rules on one case."""
    bcast, fed3, src16, clear, fed4, behind = split(page, ids, forced, source, drafts, vocab)
    want_fed, want_src, want_forced = form2(page, ids, forced, source, drafts, vocab)
    assert fed4 == want_fed, (fed4, want_fed)
    assert src16 == want_src and behind == want_forced
    tokens, positions, kinds, src = W.dfly_walk(page, ids, forced, source)
    for r in range(8):
        assert bcast[8 + r] == positions[r] and bcast[16 + r] == src[r] == src16[r]
        if kinds[r] == W.KIND_DRAFT:
            assert bcast[r] == MASK and fed3[r] == W.DRAFT
        elif kinds[r] == W.KIND_TOKEN:
            assert bcast[r] == fed3[r] == (tokens[r] if tokens[r] < vocab else 0)
        else:
            assert bcast[r] == fed3[r] == 0 and bcast[24 + r] == W.IDLE
        if positions[r] < W.IDLE_FROM:
            assert bcast[24 + r] == (positions[r] - ((page[16 + r] >> 8) & 0xFF)) & 0xFFFFFFFF
    assert W.block_page(bcast) == bcast[16:32]
    return bcast, fed3, src16, clear, fed4


# ---------------------------------------------------------------------------------------------------------------
def random_case(rng):
    """A random walk page and its companions: live and idle rows, valid and broken wiring, host rows of both kinds,
    ids inside and outside the table, sticky and not."""
    page = [0] * 32
    for r in range(8):
        page[r] = rng.choice([rng.randrange(VOCAB), rng.randrange(1 << 31), W.DRAFT, 0])
        page[8 + r] = rng.choice([rng.randrange(1 << 20), rng.randrange(1 << 27, 1 << 32), W.IDLE, 5])
        first = rng.randrange(8)
        width = rng.choice([0, 1, 2, 3, 7, 8, rng.randrange(256)])
        index = rng.choice([0, 1, rng.randrange(8), rng.randrange(256)])
        page[16 + r] = rng.choice([W.wiring_word(first, index, width), 0, rng.randrange(1 << 32)])
        page[24 + r] = rng.choice([W.IDLE_FROM - 1, page[8 + r] + rng.randrange(10), rng.randrange(1 << 20)])
    ids = [rng.choice([page[r], rng.randrange(VOCAB), rng.randrange(1 << 32), VOCAB]) for r in range(8)] + [0] * 8
    forced = [0] * 16
    for r in range(8):
        forced[r] = rng.choice(
            [0, 0, W.FORCED | rng.randrange(VOCAB), W.FORCED | rng.randrange(W.DRAFT), W.DRAFT, W.FORCED | W.DRAFT | 7]
        )
    forced[W.STICKY] = rng.choice([0, 0, 1])
    source = [rng.choice([W.NONE, rng.randrange(8), rng.randrange(1 << 32)]) for _ in range(8)] + [W.NONE] * 8
    drafts = [rng.choice([rng.randrange(VOCAB), VOCAB, rng.randrange(1 << 32), 0]) for _ in range(8)] + [0] * 8
    return page, ids, forced, source, drafts


RANDOM = 4000


def test_forms_against_form_2():
    rng = random.Random(61)  # bearer:disable python_lang_weak_random
    draft_rows = host_rows = 0
    for _ in range(RANDOM):
        case = random_case(rng)
        bcast, *_ = check_case(*case)
        draft_rows += sum(v == MASK for v in bcast[:8])
        host_rows += sum(bool(v >> 30) for v in case[2][:8])
    assert draft_rows > 100 and host_rows > 1000, (draft_rows, host_rows)
    print(f"HY4_DF6 forms 3 + 4 == form 2 on {RANDOM} random pages ({draft_rows} DRAFT rows, {host_rows} host rows)")


# ---------------------------------------------------------------------------------------------------------------
class SplitChips(T.DflyChips):
    """The emulated chips with forms 3 and 4 in place of form 2: every pass's pages go through dfly_in_walk and
    dfly_in_feed first (compared with form 2 on the spot) and are recorded; the pass then runs as before."""

    def __init__(self):
        super().__init__()
        self.cases, self.firsts = [], 0

    def _run(self):
        case = (list(self.page), list(self.read.ids), list(self.forced), list(self.source), list(self.drafts))
        bcast, fed3, src16, clear, fed4 = check_case(*case)
        positions = bcast[8:16]
        for r in range(8):
            if positions[r] >= W.IDLE_FROM:
                continue
            first = self.page[16 + r] & 0xFF
            assert bcast[24 + r] == positions[first], (r, first, bcast)  # (start: the block's first row's position)
            self.firsts += bcast[24 + r] == positions[r]
        self.cases.append(case)
        return super()._run()


def recorded():
    """Every pass of three emulated loops with forms 3 and 4: [(page, ids, forced, source, drafts)]."""
    runs = [
        (
            [90, 70, 9],
            [(3, (3, 3, 2)), (2, (2, 2, 2)), (3, (1, 1, 1)), (4, (4, 3, 1)), (40, (6, 1, 1))],
            T.MIXED,
            {},
            {},
        ),
        ([50, 3, 20], [(1, (4, 2, 2)), (60, (5, 2, 1))], T.MIXED, {0: 11}, {}),
        ([120, 100], [(6, (4, 4)), (6, (7, 1)), (60, (3, 5))], T.ORACLE, {}, {2: "last", 9: "last"}),
    ]
    cases, stats = [], []
    for wants, schedule, right, prompt, faults in runs:
        chips = SplitChips()
        wd, chips = T.serve(wants, schedule, right, prompt=prompt or None, faults=faults or None, chips=chips)
        cases += chips.cases
        stats.append((dict(wd.c), chips.firsts))
    return cases, stats


def test_recorded_passes():
    cases, stats = recorded()
    assert len(cases) > 100 and all(c["device"] > 0 for c, _ in stats), stats
    assert stats[0][0]["host"] >= 5 and stats[2][0]["fallback"] >= 1, stats
    print(f"HY4_DF6 forms 3 + 4 in the emulated loop: {len(cases)} passes, the text unchanged; {stats}")


# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def host_dfly_in(tmp_path_factory):
    exe = tmp_path_factory.mktemp("host_dfly_in") / "host_dfly_in"
    # (SAST: the command is this test's own (a helper it built); no outside input reaches it)
    # bearer:disable python_lang_os_command_injection
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-Wall", "-Werror", "-o", str(exe), str(HERE / "host_dfly_in.cpp")], check=True
    )
    return exe


def test_kernel_header(host_dfly_in):
    rng = random.Random(62)  # bearer:disable python_lang_weak_random
    cases = recorded()[0] + [random_case(rng) for _ in range(RANDOM)]
    lines, want = [], []
    for page, ids, forced, source, drafts in cases:
        bcast, fed3, src16, clear = W.dfly_in_walk(page, ids, forced, source, VOCAB, MASK)
        fed4 = W.dfly_in_feed(fed3, drafts, VOCAB)
        words = [3, VOCAB, MASK] + list(ids[:8]) + list(forced[:9]) + list(source[:8]) + list(page[:32])
        lines.append(" ".join(str(int(v) & 0xFFFFFFFF) for v in words))
        want.append([int(clear)] + bcast + fed3 + src16)
        lines.append(" ".join(str(int(v) & 0xFFFFFFFF) for v in [4, VOCAB] + list(fed3) + list(drafts[:8])))
        want.append(fed4)
        # (form 5, WP7: a correction step's prev ids on the same FED page)
        lines.append(" ".join(str(int(v) & 0xFFFFFFFF) for v in [5, VOCAB] + list(fed3) + list(drafts[:8])))
        want.append(W.dfly_prev(fed3, drafts, VOCAB))
    # bearer:disable python_lang_os_command_injection
    out = subprocess.run([str(host_dfly_in)], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True)
    got = [[int(v) for v in line.split()] for line in out.stdout.strip().split("\n")]
    assert len(got) == len(want)
    bad = [k for k, (g, w) in enumerate(zip(got, want)) if g != [int(v) & 0xFFFFFFFF for v in w]]
    assert not bad, [(lines[k], got[k], want[k]) for k in bad[:2]]
    print(f"HY4_DF6 kernels/dfly_in.hpp == walk.py on {len(cases)} cases (forms 3 and 4 each), word for word")


# ---------------------------------------------------------------------------------------------------------------
INCLUDE = re.compile(r"^\s*#\s*include\b.*$", re.M)


def preprocessed(text, defines):
    """The kernel's text as the compiler sees it (#include lines dropped: their headers are not this file's)."""
    args = ["cpp", "-P", "-E", "-undef", "-"] + [f"-D{k}={v}" for k, v in defines.items()]
    # bearer:disable python_lang_os_command_injection
    return subprocess.run(args, input=INCLUDE.sub("", text), capture_output=True, text=True, check=True).stdout


def committed(path: Path, base=None):
    base = BASE if base is None else base
    try:
        root = subprocess.run(
            ["git", "-C", str(path.parent), "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True
        ).stdout.strip()
        rel = path.resolve().relative_to(root)
        return subprocess.run(
            ["git", "-C", root, "show", f"{base}:{rel}"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


@pytest.mark.parametrize("walk", [None, 1, 2])
def test_embed_hub_text_unchanged(walk):
    path = KERNELS / "embed_hub.cpp"
    head = committed(path)
    if head is None:
        pytest.skip("no git checkout to compare with")
    defines = {} if walk is None else {"HY4_IN_WALK": walk, "HY4_IN_WALK_ARGS": 21}
    now = preprocessed(path.read_text(), defines)
    assert now == preprocessed(head, defines)
    for form in (3, 4):  # (the new forms are new text)
        assert preprocessed(path.read_text(), {"HY4_IN_WALK": form, "HY4_IN_WALK_ARGS": 21}) != now


BASE_WP6 = os.environ.get("HY4_DF7_BASE", "65cf6aab083")  # the board-proven WP6 (forms 3 and 4), before WP7's form 5


@pytest.mark.parametrize("walk", [None, 1, 2, 3, 4])
def test_embed_hub_text_unchanged_by_form_5(walk):
    """WP7 adds form 5 (a correction step's prev gather): every form before it preprocesses to the text of the
    board-proven WP6 commit, forms 3 and 4 included."""
    path = KERNELS / "embed_hub.cpp"
    head = committed(path, BASE_WP6)
    if head is None:
        pytest.skip("no git checkout to compare with")
    defines = {} if walk is None else {"HY4_IN_WALK": walk, "HY4_IN_WALK_ARGS": 21}
    now = preprocessed(path.read_text(), defines)
    assert now == preprocessed(head, defines)
    assert preprocessed(path.read_text(), {"HY4_IN_WALK": 5, "HY4_IN_WALK_ARGS": 21}) != now
