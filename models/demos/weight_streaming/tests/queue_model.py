# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""A queue model of the stream's tables (schedule.make_tables), host only: one lane's chips driven exactly as the group
kernels read the tables, with random step costs and in-order fabric delays (schedule.replay checks the schedule's own
lock-step model; this checks what the kernels do with its tables). overlap(X, c): chip X starts expert c + 1's gate/up
once expert c's is done, and c's folds / downs (tail steps) progress only beside c + 1's gate/up steps (the compute is
one thread a core); c's slot frees after them - kernels/stream_compute.cpp's STREAM_OVERLAP."""

import random


def overlap_rule(T, g):
    """STREAM_OVERLAP's rule on group g's tables: overlap(X, c) when expert c + 1 of chip X's compute order sits in
    another weight slot than expert c."""
    N = T["tabs"].shape[0]
    order = [T["tabs"][X, g, 16 : 16 + T["E"]].tolist() for X in range(N)]
    return lambda X, c: (order[X][c] >> 16) != (order[X][c + 1] >> 16)


def table_replay(T, N, GU, P, seed=0, prob=0.5, delay=6, overlap=None, tail=2, g=0):
    """One lane on N chips driven by the tables exactly as the group kernels read them, with random step costs and
    in-order fabric delays. True if every chip computes every expert; asserts that a packet only lands in a slot whose
    current occupant is its expert and that own reads only start once their slot is free."""
    rng = random.Random(seed)
    E, K = T["E"], T["K"]
    tabs = [T["tabs"][X, g].tolist() for X in range(N)]
    pos_of = {T["meta"][(X, g)]["pos"]: X for X in range(N)}
    chip_next = lambda X, d: pos_of[(T["meta"][(X, g)]["pos"] + (1 if d == 0 else -1)) % N]
    ent = lambda X, s, k: tabs[X][tabs[X][1 + K + s] + 4 * k : tabs[X][1 + K + s] + 4 * k + 4]
    L = lambda X, s: tabs[X][1 + s]
    order = lambda X, n: tabs[X][16 + n]
    st = [
        dict(
            occ=[0] * K,
            sent=[[0, 0] for _ in range(K)],
            done=[False] * K,
            warr=[0] * K,
            cred=[0] * (2 * K),
            freew=[0] * K,
            w_n=0,
            w_dn=0,
            freed=0,
            comp=0,
            cstep=0,
            ok=[0] * K,
            obusy=None,
            olanded=0,
            pend=None,
            ptail=0,
        )
        for _ in range(N)
    ]
    flight = {(X, d): [] for X in range(N) for d in range(2)}  # in-order fabric queues: [ready step, fn]
    t = 0

    def land(Y, s2, k2, e):
        y = st[Y]
        assert y["occ"][s2] == k2 and ent(Y, s2, k2)[0] & 0xFFFF == e, f"chip {Y} slot {s2}: packet of {e} early"
        y["warr"][s2] += 1

    def setcred(Y, idx, v):
        st[Y]["cred"][idx] = max(st[Y]["cred"][idx], v)

    def go():
        return rng.random() < prob

    def step(X):
        u = st[X]
        moved = False
        # QO (BRISC): one chunk of the next own occupant
        if u["obusy"] is None and go():
            for s in range(K):
                while u["ok"][s] < L(X, s) and (ent(X, s, u["ok"][s])[0] >> 16) & 3 != 1:
                    u["ok"][s] += 1
                if u["ok"][s] < L(X, s) and u["freew"][s] >= u["ok"][s]:
                    assert u["occ"][s] == u["ok"][s], f"chip {X} slot {s}: own read into an occupied slot"
                    u["obusy"], u["olanded"] = s, 0
                    break
        if u["obusy"] is not None and go():
            s = u["obusy"]
            u["olanded"] += 1
            u["warr"][s] = P * u["ok"][s] + u["olanded"]
            if u["olanded"] == P:
                u["ok"][s] += 1
                u["obusy"] = None
            moved = True
        # QW
        cur = (
            lambda n: u["occ"][order(X, n) >> 16] < L(X, order(X, n) >> 16)
            and (ent(X, order(X, n) >> 16, u["occ"][order(X, n) >> 16])[0] & 0xFFFF) == order(X, n) & 0xFFFF
        )
        if u["w_n"] < E and cur(u["w_n"]) and go():
            s = order(X, u["w_n"]) >> 16
            if u["warr"][s] >= P * u["occ"][s] + GU and u["w_n"] - u["freed"] < K:
                u["w_n"] += 1
                moved = True
        if u["w_dn"] < u["w_n"] and cur(u["w_dn"]) and go():
            s = order(X, u["w_dn"]) >> 16
            if u["warr"][s] >= P * (u["occ"][s] + 1):
                u["w_dn"] += 1
                moved = True
        # compute: gate / up of entry comp once pushed, then its down once pushed
        c = u["comp"]

        def tail_step():  # (the draining expert's folds / downs, a step; its slot frees once done and its down pushed)
            p = u["pend"]
            if p is None:
                return False
            if u["ptail"] > 0:
                u["ptail"] -= 1
                return True
            if u["w_dn"] > p:
                u["done"][order(X, p) >> 16] = True
                u["freed"] += 1
                u["pend"] = None
                return True
            return False

        if go():
            if c >= E:
                moved |= tail_step()
            elif u["cstep"] == 0 and u["w_n"] > c:
                u["cstep"] = 1
                moved = True
            elif 0 < u["cstep"] < 4:
                u["cstep"] += 1
                tail_step()
                moved = True
            elif u["cstep"] == 4:
                if u["pend"] is not None:
                    moved |= tail_step()
                elif overlap is not None and c + 1 < E and overlap(X, c):
                    u["pend"], u["ptail"] = c, tail
                    u["comp"] += 1
                    u["cstep"] = 0
                    moved = True
                elif u["w_dn"] > c:
                    u["done"][order(X, c) >> 16] = True
                    u["freed"] += 1
                    u["comp"] += 1
                    u["cstep"] = 0
                    moved = True
        # QF
        for s in range(K):
            for d in range(2):
                if u["occ"][s] >= L(X, s) or not go():
                    continue
                w = ent(X, s, u["occ"][s])
                if not (w[0] >> 18) & (1 << d) or u["sent"][s][d] >= P:
                    continue
                k = u["sent"][s][d]
                if u["warr"][s] < P * u["occ"][s] + k + 1:
                    continue
                s2, k2 = w[1 + d] & 7, w[1 + d] >> 3
                if k == 0 and u["cred"][d * K + s2] < k2:
                    continue
                Y, e = chip_next(X, d), w[0] & 0xFFFF
                flight[(X, d)].append([t + rng.randint(1, delay), lambda Y=Y, s2=s2, k2=k2, e=e: land(Y, s2, k2, e)])
                u["sent"][s][d] += 1
                moved = True
        # QR
        for s in range(K):
            if u["occ"][s] >= L(X, s) or not u["done"][s]:
                continue
            w = ent(X, s, u["occ"][s])
            fwd = (w[0] >> 18) & 3
            if any((fwd >> d) & 1 and u["sent"][s][d] < P for d in range(2)):
                continue
            nk, nxt = (w[0] >> 20) & 3, u["occ"][s] + 1
            if nk == 1:
                u["freew"][s] = nxt
            elif nk >= 2:
                d = nk - 2
                Xp = chip_next(X, 1 - d)  # the chip it comes from (one hop back on direction d)
                assert chip_next(Xp, d) == X
                flight[(X, 1 - d)].append(
                    [t + rng.randint(1, delay), lambda Xp=Xp, i=d * K + s, v=nxt: setcred(Xp, i, v)]
                )
            u["occ"][s] = nxt
            u["sent"][s] = [0, 0]
            u["done"][s] = False
            moved = True
        return moved

    idle = 0
    while not all(st[X]["comp"] >= E and st[X]["pend"] is None for X in range(N)):
        moved = False
        for X in rng.sample(range(N), N):
            moved |= step(X)
        for q in flight.values():
            while q and q[0][0] <= t:
                q.pop(0)[1]()
                moved = True
        t += 1
        idle = 0 if moved or any(flight.values()) else idle + 1
        if idle > 2000:
            return False
    assert all(st[X]["occ"][s] == L(X, s) for X in range(N) for s in range(K))
    return True
