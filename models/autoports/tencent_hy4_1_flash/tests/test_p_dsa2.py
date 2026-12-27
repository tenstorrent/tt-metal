"""Prefill's sparse attention, stage 2, alone on all chips: the chosen groups of every token, from golden queries and keys.

  python -m models.autoports.tencent_hy4_1_flash.tests.test_p_dsa2 layer T start end text [clocks] [every=N] [all] [scale=F] [ties[=..]] [again=N]         (tools/djob.sh)
Every case prints the lowest and the highest score left in L1 (the last portion's, all tokens and chips) and those of the host's arithmetic
(all portions, the tokens that it looks at), and fails if one in L1 is at -96 or below or is not a number: such a score would rank highest.
ties[=keys|one|run]: equal scores, with a text like mixed4k+40960 (+0 is fine), no noise where keys come again. keys (default): each key again every
1024 groups, on the same chip and in the same place of a tile. one: one key for all groups. run: from group 300 on, 3 of 4 groups have one key (a
golden one that many tokens have at their cut), the others are different ones. Of equal scores the lower groups count. Rules:
  - every token has 511 groups over all chips, or all in front of it if there are fewer; a chip's own list holds 511 or all of its own
  - of a key's groups a list may hold the first ones only, in every chip's own list and over the chips; the scores left in L1 are the same
    bits where the keys are
  - keys: a list is the exact choice by the device's score bits, equal ones by the lower group, and all keys cut through have the same bits
    (two different keys can have equal scores: p_dsaends2). Bits that are not left in L1 come from bits=FILE, saved by a run with `whole`;
    without it a list that cuts through two or more keys fails as "cannot be judged"
  - one, run: all but one key's groups have to be complete or absent
  - there are cuts through equal scores, over the chips and (from 8192 tokens on) of a chip; with one and run also through more than 511
  - nothing is written outside: a pattern behind every list of a chip's best and in its places from 511 on, what lies around the chosen
    groups' lists and in their places from 511 on, and the lists of tokens behind the end are the same after as before
again=N: then N further runs over other garbage each time, in L1 (all but the counters) and in the lists' DRAM, all passes behind each other
without a stop: every token's list on every chip must be the same as in the first run. The checksum of the chosen groups compares commits.
scale: a case of its own, with a rule of its own, written down before its first run on boards; nothing of the cases without it changes.
The heads' weights times F for even tokens and times -F for odd ones, so that scores leave -32 .. 32, the range of the choice's intervals (real scores
lie in -9.7 .. 13.6 on the goldens), and the first and the last interval of `cut` in p_d2.hpp get what lies outside. The exit code hangs on
  - scores below -32 and scores from 32 on, each more than 0; none at -96 or below (the choice compares the bits of score + 96)
  - cuts below -32 and cuts from 32 on, of the chips' own and of those over the chips, each more than 0
  - the chosen set: exactly the choice by the device's own scores, equal ones by the lower group
  - every score's distance from the one computed in the same formats: at most `limit`, the bound from the arithmetic below; it grows with
    the weights by itself, no factor is put on it. And another group than by those scores only as near to the cut as that bound
Only shown: the distances from fp64 and from the fp32 choice. The formats alone miss 0.1 there (up to 1.4 at F = 9): they say nothing of
the choice. All of a chip's scores have to be in one portion: up to 12288 tokens. Case: 5 512 1024 1536 mixed4k+10240 scale=9
all: the choice over the chips looks at all entries, without the lists' bounds (what these save; the same sets).
save=FILE: with ties, what test_p_ties_bits.py reads. whole: only for the kernels before item A: portions so large that all scores stay in L1.
clocks: where every processor's time goes (P_CNT in p_d2.hpp). every=N: behind far contexts only each N-th token's choice is held
against the host's (a probe of the time, whose host side would take minutes; the result says so).
Checks: the chosen set against an exact choice from the device's own scores (equal scores: lower group), which must be the same;
the scores against fp64 on the golden inputs; how many groups differ from the golden's choice.
A text like mixed4k+32768 moves the tokens that far on: the groups in front are the golden's keys again and again with noise, and
the choice is held against fp32 math on the host. Scores differ by up to 0.1 (the check below), so only groups that near to the cut
may be chosen differently."""
import zlib
import sys, threading
import numpy as np

from models.autoports.tencent_hy4_1_flash.tests.test_p_dsa import print, stalled


def bfp8(x):
    """fp64 values of x in bfp8, 16 neighbours of the last axis share an exponent"""
    v = x.astype(np.float64).reshape(*x.shape[:-1], -1, 16)
    e = np.floor(np.log2(np.maximum(np.abs(v).max(-1, keepdims=True), 1e-30)))
    return (np.sign(v) * np.clip(np.rint(np.abs(v) * 2.0 ** (6 - e)), 0, 127) * 2.0 ** (e - 6)).reshape(x.shape)


# What lies between a score computed in the device's formats without other error, and the device's: roundings, whose sizes are known.
# (tt-isa-documentation, MatrixUnitArithmetic.md) A matmul adds 8 products at a time, each rounded to nearest to 2^-10 of the lane's
# largest one's exponent; that one is exact, the other 7 are off by at most half a step, in the square by at most 1/8 step^2 (one bit
# dropped: 0 or 1/2). Phases after the first are smaller by 2^-5 and more. DEST and the sums in L1 are fp32.
STEP2 = 7 / 8 * 2.0**-20 * 1.001
SIGMAS = 6  # 2e-9 per score, 1e-3 for the 4e5 scores of a run: a limit from the arithmetic, set before the first run that printed it


def lanes(a, b):
    """variance of the sum over the last axis of a * b (broadcast) as the matmul makes it"""
    import torch

    ex = lambda x: torch.where(x == 0, -500, torch.frexp(x)[1] - 1).float()
    e = (ex(a) + ex(b)).unflatten(-1, (-1, 8)).amax(-1)
    return STEP2 * torch.exp2(2 * e).sum(-1)


def queries(layer, qn, start):
    """[n, 16, 128]: index queries as the device's formats have them (bf16 inputs, bfp8 weights, bf16 result), and the variance of what
    the device's own may be off by"""
    import torch
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
    from models.autoports.tencent_hy4_1_flash.tt.decode.program import bf16

    near = lambda x: torch.from_numpy((bf16(x.float().numpy()).astype(np.uint32) << 16).view(np.float32).astype(np.float64))
    w = Checkpoint().raw(f"model.layers.{layer}.self_attn.compressed_indexer.query_projection.weight").float().numpy()
    x, w = near(torch.from_numpy(qn)), torch.from_numpy(bfp8(w.T))
    q = (x @ w).reshape(-1, 16, 128)
    v = torch.cat([lanes(y[:, None].float(), w.T[None].float()) for y in x.split(8)]).double().reshape(q.shape)
    a = (start + torch.arange(len(q), dtype=torch.float64))[:, None, None] * 1e7 ** (-torch.arange(0, 64, 2, dtype=torch.float64) / 64)
    C, S = a.cos(), a.sin()
    for t, f in ((q, lambda e, o: (e * C - o * S, o * C + e * S)), (v, lambda e, o: (e * C**2 + o * S**2, o * C**2 + e * S**2))):
        t[..., 64::2], t[..., 65::2] = f(t[..., 64::2].clone(), t[..., 65::2].clone())
    # both are rounded to bf16 after that: an error d turns into a whole step u with probability d / u; never more than d^2 + u^2 / 4
    u = torch.exp2(torch.frexp(q)[1].double() - 8)
    return near(q), v + torch.minimum(0.8 * v.sqrt() * u, u**2 / 4)


def limit(q, vq, k, w):
    """scores [g] of one query [16, 128] and keys [g, 128] in bfp8 in the device's formats, and how far the device's may be off"""
    import torch

    dot = q @ k.T
    v = lanes(q[:, None].float(), k[None].float()).double() + vq @ (k**2).T
    on = dot > -5 * v.sqrt()
    y = dot.clamp(min=0) * w[:, None]
    # the head's weight enters a matmul with 10 mantissa bits, + 96 costs half a step of 2^-17 (from 128 on, scores from 32 on: 2^-16, ..)
    half = 2.0**-18 * torch.exp2(torch.floor(torch.log2((y.sum(0) + 96).clamp(min=64) / 64)))
    return y.sum(0), SIGMAS * ((w[:, None] ** 2 * v * on).sum(0)).sqrt() + 2.0**-10 * y.abs().sum(0) + half


def spent(w, cores, perq, team):
    """w [4 chips, 110, 4 x 32 words]: the processors' clocks: us of the mean and of the slowest core, and the cycles per score"""
    names = (("NCRISC", {0: "inputs and weights", 1: "keys", 2: "nothing to do", 6: "looking", 7: "cuts of a full store", 8: "telling", 9: "last cuts"}),
             ("BRISC", {0: "start and queries", 2: "nothing to do", 3: "sending scores", 6: "looking", 7: "cuts of a full store", 8: "telling", 9: "last cuts"}),
             ("unpack", {0: "queries", 1: "waiting for keys", 2: "scoring with the wait for room"}), ("pack", {3: "waiting for room"}))  # fmt: skip
    w = w.reshape(4, 110, 4, 32)[:, :cores].reshape(-1, 4, 32)
    for r, (name, what) in enumerate(names):
        v, all_ = w[:, r], (w[:, r, 31] - w[:, r, 30]) % 2**32
        last = int(all_.argmax())
        print(f"RES {name}: {all_.mean() / 1350:.0f} mean, {all_[last] / 1350:.0f} slowest; " + ", ".join(f"{k} {v[:, i].mean() / 1350:.0f} | {v[last, i] / 1350:.0f}" for i, k in what.items()))
        if r < 2:
            on = v[:, 20] > 0
            a, c = v[on, 6].sum() / v[on, 20].sum(), v[on][:, [7, 9]].sum() / max(v[on, 21].sum(), 1)
            print(f"RES   per processor {v[on, 20].mean():.0f} scores looked at ({a:.1f} cycles each), {v[on, 23].mean():.0f} kept to the end, {v[on, 21].mean():.0f} in {v[on, 22].mean():.1f} cuts ({c:.1f} cycles each)")
    # the ways that only long prompts take: each has to have been taken in a run that is long enough for it
    n = w[:, :2, 20:28].sum((0, 1))
    print("RES paths taken:", {k: int(n[i - 20]) for i, k in PATHS.items()})
    return {k: int(n[i - 20]) for i, k in PATHS.items()}


PATHS = {24: "store full before the end", 25: "place of a portion used again", 26: "last portion not full", 27: "last portion without a tile of this core's"}


def chosen(w, cores):
    """the same for the choice over the chips: w [4 chips, 110, 2 x 32 words]"""
    v = w.reshape(4, 110, 2, 32)[:, :cores].reshape(-1, 32)
    v = v[v[:, 22] > 0]
    if not len(v):
        return
    what, all_ = {0: "start", 1: "looking once", 2: "cut", 3: "equal ones", 4: "own groups", 5: "to DRAM"}, (v[:, 31] - v[:, 30]) % 2**32
    last, n, c = int(all_.argmax()), v[:, 22].sum(), v.sum(0) / 1.0
    print(f"RES choice over the chips, per processor: {all_.mean() / 1350:.1f} mean, {all_[last] / 1350:.1f} slowest; " + ", ".join(f"{k} {v[:, i].mean() / 1350:.1f} | {v[last, i] / 1350:.1f}" for i, k in what.items()))
    print(f"RES   per query {c[20] / n:.0f} entries ({c[1] / c[20]:.1f} cycles each), {c[21] / n:.0f} not below the bound, most {(v[:, 21] / v[:, 22]).max():.0f} ({c[2] / c[21]:.1f} cycles each); queries per processor {v[:, 22].mean():.1f}, most {v[:, 22].max()}")


GUARD = 0x5AD0C0DE


def outside(before, after, defs, perq):
    """what the program of the choice wrote outside of its lists and its scratch; L1 of all cores [4, 110, words]"""
    same = before == after
    same[:, :, :1024] = True  # flags, stamps
    same[:, :, defs["P_SORT"] // 4 : defs["P_EX"] // 4] = True
    for k in range(perq):  # count and 511 groups: 256 words and a half
        at = (defs["P_LIST"] + k * 1088) // 4
        same[:, :, at : at + 256] = True
        same[:, :, at + 256] = (before[:, :, at + 256] ^ after[:, :, at + 256]) < 0x10000
    c, i, at = np.nonzero(~same)
    print(f"RES words that the choice wrote outside of its lists: {len(at)}", [(int(x), int(y), hex(int(z) * 4)) for x, y, z in list(zip(c, i, at))[:4]])
    return ["written outside of the lists"] * bool(len(at))


def main(layer, T, start, end, text, clocks=False, every=1, all_entries=False, scale=1.0, ties=None, again=0, save=None, whole=False, bits=None):
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh, noc
    from models.autoports.tencent_hy4_1_flash.tt.decode.program import bf16, key_pages
    from models.autoports.tencent_hy4_1_flash.tt.prefill import device as D, dsa, dsa2
    from models.autoports.tencent_hy4_1_flash.tt.weights import image as I

    torch.set_num_threads(8)
    text, _, shift = text.partition("+")
    assert ties in (None, "keys", "one", "run")
    src, shift = (start, end), int(shift or 0)
    start, end = start + shift, end + shift
    assert start % 256 == 0 and 0 < end - start <= T
    g, n, R, rng = Golden(text), end - start, min(T // 32, 16), np.random.default_rng(0)
    moved = bool(shift or ties)  # the keys are not the golden's own
    assert T <= 512 or ties and not clocks  # further passes: only the lists are looked at
    gold = lambda k, a=src[0], b=src[1]: g.stage(layer, k)[a:b].float().numpy()
    team, perq = dsa2.shape(R)
    if whole:  # the kernels before item A with a portion that holds all scores, so that they are all in L1 at the end
        import inspect

        src_, tiles_ = inspect.getsource(dsa2.l1_map), ((end - 1) // 4 // 4 + 32) // 32
        assert src_.count("max(80 // team, 1)") == 1, "only for the kernels before item A"
        exec(src_.replace("max(80 // team, 1)", str(-(-tiles_ // team))), dsa2.__dict__)
    defs, size = dsa2.l1_map(R)
    size += 4096
    frame = size - 4096  # the shuffle's counters
    if clocks:
        defs["P_CNT"], size = size, size + 4096
    if all_entries:
        defs["P_ALL"] = 1
    scored, nb, layers, sub, slot = (end - 1) // 4 > 511, -(-end // 256), 2, 1, 3
    blocks = max(24, (nb + 8) // 8 * 8)
    table = np.zeros((16, 4096), np.uint16)
    table[slot, :nb] = 1 + rng.permutation(blocks - 1)[:nb]
    k = np.zeros((nb * 64, 128), np.float32)
    if moved:
        full = gold("index_group_keys", 0, 1024)
        full = np.tile(full, (-(-(end // 4) // len(full)), 1))[: end // 4]
        full = full + rng.standard_normal(full.shape, np.float32) * full.std() * (0 if ties in ("keys", "one") else 0.3)
        same_key = np.arange(len(full)) % 1024  # groups with the same number here have the same key
        if ties == "one":
            full[:], same_key[:] = full[0], 0
        if ties == "run":
            run = np.arange(len(full))
            run = (run >= 300) & ((run // 4 + run % 4) % 4 != 0)  # every chip has its share
            few, cand = slice(0, n, max(n // 32, 1)), gold("index_group_keys", 0, 1024)
            fq_, hw_ = queries(layer, gold("q_a_norm"), start)[0][few], torch.from_numpy(gold("index_head_w")[few].astype(np.float64))
            z = lambda x: torch.einsum("qh,qhg->qg", hw_, (fq_ @ torch.from_numpy(bfp8(x)).T).clamp(min=0))
            others, mine = z(full[~run]), z(cand)
            above = others.shape[1] - torch.searchsorted(others.sort(1).values, mine, right=True)
            full[run] = cand[int((above < 128).sum(0).argmax())]  # fewer than 128 others above it: all cuts lie in the run
            same_key = np.where(run, 0, 1 + np.arange(len(full)))
        same_key = np.append(same_key, same_key.max() + 1)  # a last group that is not complete
    else:
        full = gold("index_group_keys", 0, end // 4)
    k[: len(full)] = full
    keys = np.full((4, layers * blocks, 544), 0x7F7F7F7F, np.uint32)  # places that are not the slot's: large values
    for c in range(4):
        keys[c, sub * blocks + table[slot, :nb].astype(int)] = np.ascontiguousarray(key_pages(k.reshape(nb, 16, 4, 128)[:, :, c])).view(np.uint32)
    pad = lambda a, w: np.concatenate([np.concatenate([a, np.zeros((T - n, a.shape[1]), np.float32)]), np.zeros((T, w - a.shape[1]), np.float32)], 1)
    qn, hw = gold("q_a_norm"), gold("index_head_w")
    if scale != 1:
        hw = hw * np.float32(scale) * np.where(np.arange(n) % 2, -1, 1).astype(np.float32)[:, None]
    with mesh("FABRIC_1D_RING") as m:
        xy = {q: noc(m, q) for q in D.GRID}
        tab = dsa2.exchange(R, defs, [xy[q] for q in D.GRID])
        pages = tab.shape[2] // 4096
        assert pages == 1
        mem = np.zeros((4, 110, size // 4), np.uint32)
        if ties:
            mem[:, :, defs["P_EX"] // 4 : frame // 4] = GUARD
        mem[:, :, 0x200 // 4 :][:, :, :110] = [xy[c][0] | xy[c][1] << 16 for c in D.GRID]
        st = D.Stage(m, size)
        same = lambda a, page: D.dram(m, np.repeat(np.ascontiguousarray(a).reshape(1, -1, page // a.itemsize), 4, 0), page)
        t = dict(qa=same(bf16(dsa.tiles(pad(qn, 1024))), 2048), hw=same(dsa.tiles(pad(hw, 32)), 4096), wq=same(dsa2.weights(I.Source(), layer), dsa2.WPAGE), rope=same(dsa.ropes(start, T)[0], 8192),
                 sel=same(np.full((T, dsa2.LISTPAGE // 4), GUARD if ties else 0, np.uint32), dsa2.LISTPAGE), chunk=same(dsa.chunk_page(start, end, slot), 4096))  # fmt: skip
        pool = [None, D.dram(m, keys, dsa2.KEYPAGE), None, same(table, dsa.PTPAGE)]
        st.write(mem)
        tt = D.dram(m, tab, 16384)
        ts, mids, fails = [*t.values(), pool[1], pool[3]], [], []
        shuffle = D.shuffle_program(st, tt, pages, frame, defs["P_SHUF"])
        for row0 in range(0, T // 32, 16):
            a, b = dsa2.programs(st, 0, defs, t, pool, (0, blocks // 8 * dsa2.KEYPAGE), sub, row0)
            ttnn.generic_op([*ts, st.l1], a)
            mids.append(st.read())  # the scores: the shuffle's scratch lies over them
            ttnn.generic_op([tt, st.l1], shuffle)
            before = st.read() if ties else None
            ttnn.generic_op([*ts, st.l1], b)
            if ties:
                fails += outside(before, st.read(), defs, perq)
        mid = mids[0]
        ttnn.synchronize_device(m)
        got = st.read()
        chosen_ = lambda: np.stack([ttnn.to_torch(x).numpy().reshape(T, -1) for x in ttnn.get_device_tensors(t["sel"])]).astype(np.int64).astype(np.uint32)
        sel = chosen_()

        def known(v):
            """the counts and what they cover; nobody reads what lies behind"""
            ids, m_ = np.ascontiguousarray(v[:, :n]).view(np.uint16).copy(), v[:, :n, 0].astype(np.int64)
            ids[np.arange(ids.shape[2])[None, None] >= 2 + m_[..., None]] = 0
            return ids

        if again:
            from models.autoports.tencent_hy4_1_flash.tests.p_fresh import garbage, put

            junk, off = np.random.default_rng(2), []
            for _ in range(again):
                l1 = st.read()
                l1[:, :, 1024 : frame // 4] = garbage(junk, l1[:, :, 1024 : frame // 4].shape)
                st.fill(l1)
                put(m, t["sel"], garbage(junk, (4, T, dsa2.LISTPAGE // 4)))
                for row0 in range(0, T // 32, 16):
                    a, b = dsa2.programs(st, 0, defs, t, pool, (0, blocks // 8 * dsa2.KEYPAGE), sub, row0)
                    for io, prog in (([*ts, st.l1], a), ([tt, st.l1], shuffle), ([*ts, st.l1], b)):
                        ttnn.generic_op(io, prog)
                ttnn.synchronize_device(m)
                off.append(int((known(chosen_()) != known(sel)).any(2).sum()))
            print(f"RES {again} further runs over other garbage: lists (token and chip) that differ from the first run's: {off}")
            fails += ["other lists over garbage"] * bool(any(off))
    own = np.arange(start, end) // 4
    G = (end + 3) // 4
    pick = np.zeros((n, G + 4), bool)
    fails += ["list of a token behind the end written"] * bool(ties and (sel[:, n:] != GUARD).any())
    for c in range(4):
        for q in range(n):
            m_, ids = int(sel[c, q, 0]), np.ascontiguousarray(sel[c, q, 1:]).view(np.uint16)
            if m_ > 511 or (np.diff(ids[:m_].astype(int)) <= 0).any() or (m_ and ids[m_ - 1] * 4 + c >= own[q]):
                fails.append(f"list of chip {c} token {q}")
                continue
            pick[q, ids[:m_].astype(int) * 4 + c] = True
    pick = pick[:, :G]
    print("RES groups chosen per token: min", pick.sum(1).min(), "max", pick.sum(1).max(), "as many as there are or 511:", bool((pick.sum(1) == np.minimum(own, 511)).all()))
    fails += ["count"] * bool((pick.sum(1) != np.minimum(own, 511)).any())
    print(f"RES checksum of the chosen groups, to compare commits: {zlib.crc32(np.packbits(pick).tobytes()):08x}")
    # what a selecting core holds for token q of chip c: its scores of the last portion [first local group, scores], its page of the exchange
    port = defs["PD_PI"] * team * 32

    def held(q, c):
        core, k_, last = q % 512 // 32 * team + q % 32 // perq, q % 32 % perq, int(start) + q // 32 * 32 + 31
        g0 = ((last // 4 + 3 - c) // 4 - 1) // port * port
        at = defs["P_SCIN"] // 4 + k_ * port + (g0 // port & 1) * perq * port * ("PD_KEEP" in defs)  # if portions take turns in two places
        return g0, mids[q // 512][c, core, at : at + max((int(own[q]) + 3 - c) // 4 - g0, 0)], mids[q // 512][c, core, (defs["P_EX"] + (c * perq + k_) * 3136) // 4 :][:784]

    if save:  # what test_p_ties_bits.py needs: score bits left in L1, every chip's own list with its bits, the lists over the chips, the keys' numbers
        assert T <= 512 and ties in ("keys", "one", "run") and start >= 2048
        most = (int(own[-1]) + 3) // 4
        left_, lists_, first = np.zeros((4, n, most), np.uint32), np.zeros((4, n, 1 + 512 + 256), np.uint32), np.zeros((4, n), np.int64)
        for c in range(4):
            for q in range(n):
                g0, sc, v = held(q, c)
                left_[c, q, g0 : g0 + len(sc)], first[c, q], lists_[c, q] = sc, g0, np.append(v[0], v[4:772])
        np.savez_compressed(save, bits=left_, first=first, lists=lists_, sel=sel[:, :n], own=own, same_key=same_key[:G], start=start)
        print(f"RES saved {save}; portion of {port} groups a chip, scores of all groups left in L1: {bool((first == 0).all())}")
    has_scores = [q for q in range(n) if start + q // 32 * 32 + 31 >= 2048]
    if has_scores:
        v = [x for q in has_scores for c in range(4) for x in [held(q, c)[1]] if len(x)]
        low, high = min(int(x.min()) for x in v), max(int(x.max()) for x in v)
        odd_ = sum(int(((x == 0) | (x >= 0x7F800000)).sum()) for x in v)
        value = lambda b_: float(np.array([b_], np.uint32).view(np.float32)[0]) - 96
        print(f"RES scores in L1 (last portion, {sum(map(len, v))}): lowest {value(low):.2f}, highest {value(high):.2f}; at -96 or below, or not a number: {odd_}")
        fails += ["scores at -96 or below, or not a number"] * bool(odd_)
    if ties:
        assert scale == 1

        def rank(key):
            """how many groups of the same key are in front of each"""
            order = np.argsort(key, kind="stable")
            there = np.bincount(key)
            out = np.zeros(len(key), np.int64)
            out[order] = np.arange(len(key)) - np.repeat(np.cumsum(there) - there, there)
            return out

        ranks = {None: rank(same_key[:G])}  # over all chips, and among the chip's own
        for c in range(4):
            ranks[c] = np.zeros(G, np.int64)
            ranks[c][c::4] = rank(same_key[c:G:4])
        there, upto = {c: np.zeros(int(same_key.max()) + 1, np.int64) for c in ranks}, dict.fromkeys(ranks, 0)

        def copies(ids, own_, chip=None):
            """groups ids of those in front of own_ (of one chip; own_ never falls) -> (are they the first of each key's groups, keys that are
            cut through, how many groups the largest of these has)"""
            new = np.arange(upto[chip], own_)
            np.add.at(there[chip], same_key[new if chip is None else new[new % 4 == chip]], 1)
            upto[chip] = own_
            u, at, n_ = np.unique(same_key[ids], return_inverse=True, return_counts=True)
            last_ = np.zeros(len(u), np.int64)
            np.maximum.at(last_, at, ranks[chip][ids])
            all_ = there[chip][u]
            return bool((last_ + 1 == n_).all()), int((n_ < all_).sum()), int(all_[n_ < all_].max(initial=0))

        bad_, at_chip, at_all, long_chip, long_all, differ = [], 0, 0, 0, 0, 0
        judged, two, whole_, kbs = [0, 0], 0, np.load(bits)["bits"] if bits else None, {}

        def held_to(q, c, ids, all_, through):
            """a list of the groups all_ against the exact choice by the device's score bits (keys); with one and run one key at most is cut through"""
            nonlocal two
            if ties != "keys" or q not in kbs:
                return "more than one key cut through" if through > 1 else None
            wrong, cut_, ok = bits_.rule(ids, all_, same_key, *kbs[q])
            two, judged[ok] = two + (cut_ > 1), judged[ok] + 1
            return wrong

        if ties == "keys":
            from models.autoports.tencent_hy4_1_flash.tests import test_p_ties_bits as bits_

            for q in has_scores:
                seen, all_seen = [], []
                for c in range(4):
                    (g0, sc, v), mine = held(q, c), (int(own[q]) + 3 - c) // 4
                    m_ = min(int(v[0]), 511)
                    loc = np.ascontiguousarray(v[516:772]).view(np.uint16)[:m_].astype(np.int64)
                    if (loc >= mine).any():
                        continue  # a violation of its own below
                    seen += [(same_key[np.arange(g0, g0 + len(sc)) * 4 + c], sc), (same_key[loc * 4 + c], v[4 : 4 + m_])]
                    all_seen += [(same_key[np.arange(mine) * 4 + c], whole_[c, q, :mine])] if bits else []
                kb, odd_ = bits_.key_bits(seen, int(same_key.max()) + 1)
                bad_ += [(q, "one key, other bits")] * odd_
                kbs[q] = kb, bits_.key_bits(all_seen, len(kb))[0] if bits else None
        for q in range(n):
            ids = np.flatnonzero(pick[q, : own[q]])
            ok_, through, many = copies(ids, int(own[q]))
            at_all, long_all = at_all + (through >= 1), long_all + (many > 511)
            wrong_ = held_to(q, None, ids, np.arange(own[q]), through)
            bad_ += [(q, "all chips", through, len(ids), wrong_)] * (not ok_ or wrong_ is not None or len(ids) != min(int(own[q]), 511))
        for q in has_scores:
            for c in range(4):
                g0, sc, v = held(q, c)
                m_, mine = int(v[0]), (int(own[q]) + 3 - c) // 4
                half = np.ascontiguousarray(v[516:772]).view(np.uint16)
                ids = half[: min(m_, 511)].astype(np.int64) * 4 + c
                if m_ != min(mine, 511) or (np.diff(ids) <= 0).any() or (len(ids) and ids[-1] >= own[q]):
                    bad_.append((q, c, "list", m_))
                    continue
                if (v[4 + m_ : 516] != GUARD).any() or (half[m_:] != np.full(256, GUARD, np.uint32).view(np.uint16)[m_:]).any() or (v[772:] != GUARD).any():
                    bad_.append((q, c, "written behind the list"))
                ok_, through, many = copies(ids, int(own[q]), c)
                at_chip, long_chip = at_chip + (through >= 1), long_chip + (many > 511)
                wrong_ = held_to(q, c, ids, np.arange(c, own[q], 4), through)
                bad_ += [(q, c, through, wrong_)] * (not ok_ or wrong_ is not None)
                key = same_key[np.arange(g0, g0 + len(sc)) * 4 + c]
                o_ = np.argsort(key, kind="stable")
                differ += int(((np.diff(key[o_]) == 0) & (np.diff(sc[o_].astype(np.int64)) != 0)).sum())
        print(f"RES equal scores ({ties}): {at_chip} of {4 * len(has_scores)} chips' own cuts and {at_all} of {n} cuts over the chips go through equal scores, {long_chip} and {long_all} through more than 511; same key, other bits: {differ}; wrong count, not the lower groups, not the exact choice, keys of different scores cut through, cannot be judged, or written behind a list: {len(bad_)} {bad_[:4]}")
        if ties == "keys":
            print(f"RES lists held against the exact choice by the device's score bits: {judged[1]}; not, as bits are missing: {judged[0]}; cuts through two or more keys: {two}")
            fails += ["no list held against the exact choice"] * (not judged[1])
        fails += ["equal scores"] * bool(bad_) + ["scores of one key differ"] * bool(differ) + ["no tie at the cut over the chips"] * (not at_all)
        fails += ["no tie at a chip's cut"] * (not at_chip and start >= 8192)
        if ties != "keys":
            fails += ["never more than 511 equal over the chips"] * (not long_all and start >= 4096) + ["never more than 511 equal on a chip"] * (not long_chip and start >= 16384)
    if moved and ties != "one" and T <= 512:  # only the last portion of the scores is left in L1: the choice against the host's
        iq, a = torch.from_numpy(gold("index_q").reshape(n, 16, 128).copy()), shift * 1e7 ** (-torch.arange(0, 64, 2).double() / 64)
        C, Sn, e, o = a.cos().float(), a.sin().float(), iq[..., 64::2].clone(), iq[..., 65::2].clone()
        iq[..., 64::2], iq[..., 65::2] = e * C - o * Sn, o * C + e * Sn
        kt, near, wrong, diff, far = torch.from_numpy(k[:G]), 0, 0, [], 0.0
        (fq, vq), fk, fdiff, ffar, odd = queries(layer, qn, start), torch.from_numpy(bfp8(k[:G])), [], (0.0, 0.0), 0
        fq32, fk32, ends = fq.float(), fk.float(), [0.0, 0.0]
        for q in range(0, n, every):
            own_ = int(own[q])
            y = torch.einsum("h,hg->g", torch.from_numpy(hw[q].copy()), (iq[q] @ kt[:own_].T).relu())
            top = y.topk(min(511, own_))
            mine, cut = torch.from_numpy(pick[q, :own_].copy()), float(top.values[-1])
            best = torch.zeros(own_, dtype=torch.bool)
            best[top.indices] = True
            d = (y[mine != best] - cut).abs()
            diff.append(int((best & ~mine).sum()))
            far = max(far, float(d.max()) if len(d) else 0.0)
            wrong += int((d > 0.1).sum())
            near += int(((y - cut).abs() < 0.1).sum())
            # the same in the device's formats: another choice only as near to the cut as the roundings reach
            z = torch.einsum("h,hg->g", torch.from_numpy(hw[q].copy()), (fq32[q] @ fk32[:own_].T).relu())
            zt, ends = z.topk(min(511, own_)), [min(ends[0], float(z.min())), max(ends[1], float(z.max()))]
            fb = torch.zeros(own_, dtype=torch.bool)
            fb[zt.indices] = True
            fdiff.append(int((fb & ~mine).sum()))
            close = torch.nonzero(((z - zt.values[-1]).abs() < 0.05 * abs(scale)) | (mine != fb)).flatten()
            zs, lim = limit(fq[q], vq[q], fk[close], torch.from_numpy(hw[q].astype(np.float64)))
            off = (zs - float(zt.values[-1])).abs()[(mine != fb)[close]] / (lim[(mine != fb)[close]] + lim.max())
            odd += int((off > 1).sum())
            if len(off) and float(off.max()) > ffar[0]:
                ffar = float(off.max()), float((zs - float(zt.values[-1])).abs()[(mine != fb)[close]].max())
        print(f"RES {start} tokens before: {np.mean(diff):.2f} of 511 groups differ from the host's choice, at most {max(diff)}; the farthest of them is {far:.3f} from the cut (limit 0.1); groups within 0.1 of the cut: {near / len(diff):.0f} per token")
        print(f"RES against the host's choice in the device's formats: {np.mean(fdiff):.2f} of 511 groups differ, at most {max(fdiff)}; distance from the cut at most {ffar[0]:.2f} of the limit ({ffar[1]:.4f}); beyond the limit: {odd}")
        print(f"RES scores by the host in these formats (all portions, {len(diff)} tokens): lowest {ends[0]:.2f}, highest {ends[1]:.2f}")
        fails += ["choice in the same formats"] * bool(odd)
        fails += ["choice"] * bool(wrong and scale == 1)
    rows = [] if moved and scale == 1 else [r for r in range(R) if start + r * 32 < end and (start + r * 32 + 31) // 4 > 511]
    s = np.full((n, G if rows else 1), -1, np.int64)
    for r in rows:
        for c in range(4):
            tl = (((start + r * 32 + 31) // 4 + 3 - c >> 2) + 31) >> 5
            for q in range(32):
                assert tl <= defs["PD_PI"] * team, "more than one portion"
                if r * 32 + q < n:
                    o = defs["P_SCIN"] // 4 + q % perq * defs["PD_PI"] * team * 32
                    v = mid[c, r * team + q // perq, o : o + tl * 32]
                    ids = np.arange(tl * 32) * 4 + c
                    s[r * 32 + q, ids[ids < own[r * 32 + q]]] = v[ids < own[r * 32 + q]]
    if rows:
        q0 = rows[0] * 32
        iq, ik = (iq.numpy(), k[:G]) if moved else (gold("index_q").reshape(n, 16, 128), gold("index_group_keys", 0, G * 4)[:G])
        iq, ik, iw = iq.astype(np.float64), ik.astype(np.float64), hw.astype(np.float64)
        ref = np.einsum("qh,qhg->qg", iw, np.maximum(np.einsum("qhd,gd->qhg", iq, ik), 0))
        dev = np.where(s >= 0, np.maximum(s, 0).astype(np.uint32).view(np.float32), 0) - 96.0
        ok = s >= 0
        if scale != 1:
            below, above, low = int((dev[ok] < -32).sum()), int((dev[ok] >= 32).sum()), float(dev[ok].min())
            nth = lambda v: np.sort(v)[-511] if len(v) > 511 else 0.0  # the cut, where there is one
            at_all = np.array([nth(dev[q, : own[q]]) for q in range(n)])
            at_chip = np.array([nth(dev[q, c : own[q] : 4]) for q in range(n) for c in range(4)])
            print(f"RES scores times {scale:g}: {below} below -32, {above} from 32 on, of {ok.sum()}; lowest {low:.1f}, highest {dev[ok].max():.1f}; cuts below -32 and from 32 on: over the chips {(at_all < -32).sum()} and {(at_all >= 32).sum()} of {n}, chips' own {(at_chip < -32).sum()} and {(at_chip >= 32).sum()} of {4 * n}")
            fails += ["no score below -32"] * (not below) + ["no score from 32 on"] * (not above) + ["scores at -96 or below"] * (low <= -96)
            fails += [f"no cut {where}" for v in (at_all, at_chip) for where, there in (("below -32", v < -32), ("from 32 on", v >= 32)) if not there.any()]
        e = np.abs(dev - ref)[ok]
        print(f"RES scores: error mean {e.mean():.1e} max {e.max():.1e}, spread of the scores {ref[ok].std():.2f}; equal neighbours in rank: {sum(int((np.diff(np.sort(v[v >= 0])) == 0).sum()) for v in s[q0:])}")
        (fq, vq), fk = queries(layer, qn, start), torch.from_numpy(bfp8(ik))
        two = [limit(fq[q], vq[q], fk, torch.from_numpy(iw[q])) for q in range(n)]
        fmt, lim = (torch.stack(x).numpy() for x in zip(*two))
        d = np.abs(dev - fmt)
        print(f"RES the formats alone (host): score error max {np.abs(fmt - ref)[ok].max():.3f}, over 0.1: {int((np.abs(fmt - ref)[ok] > 0.1).sum())} (device {int((e > 0.1).sum())}) of {ok.sum()}")
        print(f"RES device against the same formats: mean {d[ok].mean():.1e} max {d[ok].max():.1e}; limit from the arithmetic {np.median(lim[ok]):.1e} median, {lim[ok].max():.1e} max; error / limit at most {(d / lim)[ok].max():.2f}")
        fails += ["scores in the same formats"] * bool((d / lim)[ok].max() > 1)
        # the choice by these scores: another group only as near to the cut as the roundings reach
        odd, fdiff = 0, []
        for q in range(q0, n):
            k_ = int(own[q])
            if k_ <= 511:
                continue
            o = np.lexsort((np.arange(k_), -fmt[q, :k_]))
            w, c_ = np.zeros(k_, bool), fmt[q, o[510]]
            w[o[:511]] = True
            x = np.flatnonzero(w != pick[q, :k_])
            fdiff.append(len(x) // 2)
            odd += int((np.abs(fmt[q, x] - c_) > lim[q, x] + lim[q, :k_][np.abs(fmt[q, :k_] - c_) < 0.05 * abs(scale)].max()).sum())
        print(f"RES choice against the host's in the same formats: {np.mean(fdiff):.2f} of 511 groups differ, at most {max(fdiff)}; farther from the cut than the limit: {odd}")
        fails += ["choice in the same formats"] * bool(odd)
        wrong, off = 0, []
        for q in range(q0, n):
            k_ = int(own[q])
            o = np.lexsort((np.arange(k_), -s[q, :k_]))[:511]
            w = np.zeros(G, bool)
            w[o] = True
            wrong += int((w != pick[q]).sum())
            if k_ > 511 and not moved:
                gs = g.stage(layer, "index_selected")[start + q].numpy()
                off.append(511 - int(pick[q, gs[gs >= 0]].sum()))
        off = off or [-1]  # no golden for a text moved on
        print(f"RES chosen sets that are not the exact choice from the device's scores: {wrong} groups; against the golden's choice {np.mean(off):.2f} of 511 differ, at most {max(off)} ({len(off)} tokens)")
        fails += ["choice"] * bool(wrong) + ["scores"] * bool(e.max() > 0.1 and scale == 1)  # known miss: the formats alone give up to 0.16 (PREFILL.md), see the line above
    if clocks:
        paths = spent(got[:, :, defs["P_CNT"] // 4 :][:, :, :128].astype(np.int64), len(range(0, n, 32)) * team, perq, team)
        port, far = defs["PD_PI"] * team * 32, start // 16
        need = [24] * (far > 8 * port) + [25] * (far > 2 * port) + [26, 27] * (far > port)
        fails += [f"path never taken: {PATHS[i]}" for i in need if not paths[PATHS[i]]]
        chosen(got[:, :, defs["P_CNT"] // 4 + 128 :][:, :, :64].astype(np.int64), len(range(0, n, 32)) * team)
    st_ = got[:, :, 0x140 // 4 : 0x200 // 4].astype(np.int64)
    on = np.zeros(110, bool)
    on[: len(range(0, n, 32)) * team] = True
    t0 = st_[:, on, 0].min(1)[:, None]
    us = lambda i: np.round((st_[:, on, i].max(1) - t0[:, 0]) / 1350, 1).tolist()
    if scored:
        print(f"RES us, last core of each chip: inputs here {us(2)}, first weights {us(32)}, all weights {us(3)}, queries made {us(33)}, all queries here {us(34)}, scores {us(35)}, scores at the selecting cores {us(16)}, best 511 of the chip {us(17)}, cut over the chips begins {us(18)}, lists in DRAM {us(19)}; L1 {size} bytes")
    if moved and every > 1:
        print(f"RES the choice was checked for each {every}th token only")
    print("RES", "FAIL" if fails else "PASS", fails[:8])
    sys.exit(bool(fails))


if __name__ == "__main__":
    a = sys.argv[1:]
    guard = threading.Timer(380, stalled)  # compiling is part of it
    guard.daemon = True
    guard.start()
    main(int(a[0]), int(a[1]), int(a[2]), int(a[3]), a[4], "clocks" in a, next((int(x[6:]) for x in a if x.startswith("every=")), 1), "all" in a, next((float(x[6:]) for x in a if x.startswith("scale=")), 1.0), next((x.partition("=")[2] or "keys" for x in a if x.partition("=")[0] == "ties"), None), next((int(x[6:]) for x in a if x.startswith("again=")), 0), next((x[5:] for x in a if x.startswith("save=")), None), "whole" in a, next((x[5:] for x in a if x.startswith("bits=")), None))
