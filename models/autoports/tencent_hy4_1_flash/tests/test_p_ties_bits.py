"""Equal scores in prefill's sparse attention, from the device's own score bits (host only). test_p_dsa2.py `ties .. save=FILE` writes the files:

  test_p_ties_bits.py WHOLE.npz NEW.npz [OLD.npz] [q:c ..]      q:c: token and chip (a = over all chips) of cuts to print
  test_p_ties_bits.py rule FILE.npz [WHOLE.npz] [plant]                     test_p_dsa2.py's rule on a saved run
WHOLE: a run that leaves the bits of all scores (kernels before item A, `whole`). NEW, OLD: the runs whose lists are judged. Rules, for every
token, every chip's own list and the choice over the chips:
  1 groups with one key have one and the same bits, and the bits in NEW and OLD, in L1 and in the lists, are WHOLE's
  2 a list is the exact choice: the 511 highest bits, of equal ones the lower groups, over all groups in front of the token
  3 of the keys that a list holds in part, all have the same bits. This is what test_p_dsa2.py's rule (one such key at most) means; two
    different keys can have equal scores
  4 planted, one at a time, at every cut: the last taken of the equal groups changed for the first one left (where equal ones are left),
    and the best taken one for the best one left. All have to be found by rule 2"""
import sys
import numpy as np


def exact(bits, ids):
    return np.sort(ids[np.lexsort((ids, -bits.astype(np.int64)))[:511]])


def judge(z, W):
    """-> violations of 1, 2, 3 and {(q, c): (groups taken, bits of all in front)}"""
    own, key, n = W["own"], W["same_key"], len(W["own"])
    bad, cuts, seen, mine = {1: [], 2: [], 3: []}, {}, [0, 0, 0, 0], {}  # mine: groups in front of a token whose bits this run has itself left
    for q in range(n):
        g, over, has = np.arange(own[q]), [], np.zeros(own[q], bool)
        b = np.zeros(own[q], np.uint32)
        for c in range(4):
            m = (int(own[q]) + 3 - c) // 4
            b[c::4] = W["bits"][c, q, :m]
            at, v = int(z["first"][c, q]), z["lists"][c, q]
            k, ids = int(v[0]), np.ascontiguousarray(v[513:]).view(np.uint16)
            loc = ids[:k].astype(np.int64)
            if (z["bits"][c, q, at:m] != b[c::4][at:]).any():
                bad[1].append((q, c, "bits in L1"))
            if k > 511 or (loc >= m).any() or (v[1 : 1 + k] != b[c::4][loc]).any():
                bad[1].append((q, c, "bits in the list"))
                continue
            seen[0], seen[1] = seen[0] + m - at, seen[1] + k
            has[c::4][at:], has[loc * 4 + c] = True, True
            cuts[q, c] = loc * 4 + c, b, g[c::4]
            over.append(np.ascontiguousarray(z["sel"][c, q, 1:]).view(np.uint16)[: int(z["sel"][c, q, 0])].astype(np.int64) * 4 + c)
        cuts[q, "a"] = np.sort(np.concatenate(over)), b, g
        for c in (0, 1, 2, 3, "a"):  # the groups that have the bits of a cut: all of them decide who is taken
            if (q, c) in cuts:
                have, _, ids = cuts[q, c]
                at_cut = ids[b[ids] == b[have].min()]
                seen[2], seen[3] = seen[2] + int(has[at_cut].sum()), seen[3] + int((~has[at_cut]).sum())
        mine[q] = has
        o = np.lexsort((b, key[: own[q]]))
        kk, bb = key[: own[q]][o], b[o]
        if ((np.diff(kk) == 0) & (np.diff(bb.astype(np.int64)) != 0)).any():
            bad[1].append((q, "one key, other bits"))
    two = 0
    for (q, c), (have, b, ids) in cuts.items():
        if not np.array_equal(have, exact(b[ids], ids)):
            bad[2].append((q, c))
        part = parts(have, ids, key)
        two += len(part) > 1
        if len({int(b[ids][key[ids] == k][0]) for k in part}) > 1:
            bad[3].append((q, c))
    return bad, cuts, two, seen, mine


def parts(have, ids, key):
    """the keys of which a list holds some groups and leaves some"""
    left = np.setdiff1d(ids, have)
    return np.intersect1d(key[have], key[left])


def key_bits(seen, count):
    """seen: (keys' numbers, bits) as they were read -> (bits by key, 0 where nothing was read; does a key have two values)"""
    kb, two = np.zeros(count, np.int64), False
    for k, b in seen:
        kb[k] = b
    return kb, any(bool((kb[k] != b).any()) for k, b in seen)


def rule(have, ids, key, kb, whole=None):
    """test_p_dsa2.py's rule for a list `have` of the groups ids, with bits by key: -> (what is wrong or None, keys cut through, judged). All keys cut
    through have one and the same bits, and the list is the exact choice. If bits are missing: they come from whole (bits by key of a run
    with all scores); without it a list with two or more keys cut through is a failure, as it cannot be judged, and one with fewer is not judged here"""
    part = parts(have, ids, key)
    if (kb[key[ids]] == 0).any() and whole is not None:
        assert (whole[kb > 0] == kb[kb > 0]).all(), "the run with all scores has other bits"
        kb = whole
    b = kb[key[ids]]
    if (b == 0).any():
        return "cannot be judged, bits missing" if len(part) > 1 else None, len(part), False
    if len(set(kb[part].tolist())) > 1:
        return "keys of different scores cut through", len(part), True
    return None if np.array_equal(have, exact(b, ids)) else "not the exact choice", len(part), True


def by_rule(files, plant):
    """the rule on saved files, as test_p_dsa2.py applies it: FILE [WHOLE]. plant: at every cut through two keys the last taken group of one is
    changed for the first one left of the other"""
    z, W = ({k: v[k] for k in v.files} if v else None for v in (np.load(files[0]), np.load(files[1]) if files[1:] else None))
    own, key, count, bad, two, judged = z["own"], z["same_key"], int(z["same_key"].max()) + 1, [], 0, [0, 0]
    for q in range(len(own)):
        seen, wh, lists = [], [], {}
        for c in range(4):
            m, at, v = (int(own[q]) + 3 - c) // 4, int(z["first"][c, q]), z["lists"][c, q]
            loc = np.ascontiguousarray(v[513:]).view(np.uint16)[: int(v[0])].astype(np.int64)
            seen += [(key[np.arange(at, m) * 4 + c], z["bits"][c, q, at:m]), (key[loc * 4 + c], v[1 : 1 + int(v[0])])]
            wh += [(key[np.arange(m) * 4 + c], W["bits"][c, q, :m])] if W else []
            lists[c] = loc * 4 + c, np.arange(c, own[q], 4)
        sel = [np.ascontiguousarray(z["sel"][c, q, 1:]).view(np.uint16)[: int(z["sel"][c, q, 0])].astype(np.int64) * 4 + c for c in range(4)]
        lists["a"] = np.sort(np.concatenate(sel)), np.arange(own[q])
        kb, odd = key_bits(seen, count)
        bad += [(q, "one key, other bits")] * odd
        for c, (have, ids) in lists.items():
            part = parts(have, ids, key)
            if plant and len(part) > 1:
                a, b = part[:2] if have[key[have] == part[0]][-1] else part[1::-1]
                left = np.setdiff1d(ids, have)
                have = np.sort(np.append(have[have != have[key[have] == a][-1]], left[key[left] == b][0]))
            wrong, n, ok = rule(have, ids, key, kb, key_bits(wh, count)[0] if W else None)
            two, judged[ok] = two + (len(part) > 1), judged[ok] + 1
            bad += [(q, c, wrong)] * (wrong is not None)
    print(f"RES rule of test_p_dsa2 on {files}{' with a planted group at every cut through two keys' if plant else ''}: lists held against the exact choice {judged[1]}, not {judged[0]}; cuts through two or more keys {two}; violations {len(bad)} {bad[:4]}")
    print("RES", "FAIL" if bad else "PASS")
    sys.exit(bool(bad))


def main(files, places):
    W = np.load(files[0])
    W = {k: W[k] for k in W.files}
    assert (W["first"] == 0).all(), "not all scores"
    key, runs, fails = W["same_key"], [], []
    print(f"RES {len(W['own'])} tokens behind {W['start']}, bits of {sum(int(o) for o in W['own'])} scores")
    for name, f in zip(("new", "old"), files[1:]):
        z = np.load(f)
        z = {k: z[k] for k in z.files}
        assert (z["own"] == W["own"]).all() and (z["same_key"] == key).all()
        bad, cuts, two, seen, mine = judge(z, W)
        runs.append((z, cuts))
        print(f"RES {name}: {len(cuts)} lists; compared with all scores' bits: {seen[0]} scores in L1, {seen[1]} in the chips' lists; violations: bits {len(bad[1])} {bad[1][:3]}, not the exact choice {len(bad[2])} {bad[2][:3]}, keys cut through with different bits {len(bad[3])} {bad[3][:3]}; lists with two or more keys cut through: {two}")
        print(f"RES {name}: groups with the bits of a cut, all lists together: {seen[2] + seen[3]}; of these {seen[2]} have their bits from this run itself and equal to the run with all scores, {seen[3]} only from that run")
        fails += [f"{name}: rule {k}" for k in bad if bad[k]] + [f"{name}: nothing compared"] * (not all(seen[:3]))
        for q, c in places or [k for k, (h, b, i) in cuts.items() if len(parts(h, i, key)) > 1]:
            have, b, ids = cuts[q, c]
            left, lines = np.setdiff1d(ids, have), []
            for k in parts(have, ids, key):
                t, l = have[key[have] == k], left[key[left] == k]
                lines.append(f"key {k}: taken {len(t)}, last {t[-1]} bits {b[t[-1]]:08x}, left {len(l)}, first {l[0]} bits {b[l[0]]:08x} (bits from this run itself: last {bool(mine[q][t[-1]])}, first {bool(mine[q][l[0]])})")
            print(f"RES   {name} token {q}, chip {c}: " + "; ".join(lines) + f"; lowest bits taken {b[have].min():08x}, highest left {b[left].max():08x}, groups with the cut's bits {(b[ids] == b[have].min()).sum()}")
    if len(runs) > 1:
        same = [bool(np.array_equal(runs[0][1][k][0], runs[1][1][k][0])) for k in runs[0][1]]
        print(f"RES old and new lists equal: {sum(same)} of {len(same)}")
        fails += ["old and new differ"] * (not all(same))
    found, planted = 0, 0
    for (q, c), (have, b, ids) in runs[0][1].items():
        left, cut = np.setdiff1d(ids, have), b[have].min()
        tied, next_ = have[b[have] == cut], left[b[left] == cut]
        swaps = [(tied[-1], next_[0])] if len(next_) else []
        swaps += [(have[b[have].argmax()], left[b[left].argmax()])] if len(left) else []
        for out, in_ in swaps:
            planted += 1
            found += not np.array_equal(np.sort(np.append(have[have != out], in_)), exact(b[ids], ids))
    print(f"RES planted wrong groups, one at a time, at every cut: {planted}, found {found}")
    fails += ["planted fault not found"] * (found != planted or not planted)
    print("RES", "FAIL" if fails else "PASS", fails)
    sys.exit(bool(fails))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "rule":  # rule FILE [WHOLE] [plant]
        by_rule([x for x in a if x.endswith(".npz")], "plant" in a)
    main([x for x in a if x.endswith(".npz")], [(int(x.split(":")[0]), x.split(":")[1] if x.endswith("a") else int(x.split(":")[1])) for x in a if not x.endswith(".npz")])
