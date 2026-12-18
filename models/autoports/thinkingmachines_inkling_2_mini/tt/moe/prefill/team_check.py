# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Simulate token routing and output ownership on 108 workers from saved IDs."""

import argparse
from pathlib import Path

import torch


def span_check(slots):
    """Check the capacity guard and the rotated per-column W13 assignments."""
    end = len(slots)
    experts = len({e for e, _ in slots})
    cut = [0]
    total = end + 2 * experts
    cost = 0
    for i, (expert, _) in enumerate(slots):
        if len(cut) == 12:
            break
        cost += 1 + 2 * (i == 0 or expert != slots[i - 1][0])
        remaining = end - i - 1
        groups = 12 - len(cut)
        if remaining <= groups * 116 and (
            cost * 12 >= total * len(cut) or i + 1 - cut[-1] == 116 or remaining == groups
        ):
            cut.append(i + 1)
    cut.append(end)
    assert len(cut) == 13
    assert all(1 <= b - a <= 116 for a, b in zip(cut, cut[1:]))

    def workload(boundaries, rotate):
        reads = []
        work = []
        for column in range(9):
            mapped = []
            for a, b in zip(boundaries, boundaries[1:]):
                n = b - a
                offset = column * n // 9 if rotate else 0
                seq = list(range(a + offset, b)) + list(range(a, a + offset))
                assert len(seq) == n
                mapped.extend(seq)
                current = [slots[i][0] for i in seq]
                loads = sum(i == 0 or e != current[i - 1] for i, e in enumerate(current))
                assert loads <= len(set(current)) + int(rotate)
                reads.append(loads)
                work.append(n + 2 * loads)
            assert sorted(mapped) == list(range(end))
        return round(sum(reads) / 9, 2), max(work)

    flat = list(range(0, end + 1, end // 12))
    return dict(
        max_span=max(b - a for a, b in zip(cut, cut[1:])),
        base=workload(flat, False),
        rotated=workload(flat, True),
        balanced=workload(cut, False),
        both=workload(cut, True),
    )


def schedule(ids, contiguous=False, spans=False):
    rows = len(ids)
    assert 1 <= rows <= 2048 and ids.shape == (rows, 8)
    ranks = ids.sort(1).values
    assert ranks.min() >= 0 and ranks.max() < 128 and (ranks.diff(dim=1) > 0).all()
    block_count = (rows + 31) // 32
    part_start = [(block_count * p + 2) // 3 for p in range(3)]

    def owner(token):
        if contiguous:
            return int(token // 32 >= part_start[1]) + int(token // 32 >= part_start[2])
        return token // 32 % 3

    positions = [[] for _ in range(3 * 128)]
    for token, picks in enumerate(ids.tolist()):
        part = owner(token)
        for route, expert in enumerate(picks):
            positions[expert * 3 + part].append((token, route))

    slots, per_part = [], [[], [], []]
    for key, tokens in enumerate(positions):
        for offset in range(0, len(tokens), 16):
            per_part[key % 3].append(len(slots))
            slots.append((key // 3, tokens[offset : offset + 16]))
    span = (len(slots) + 11) // 12
    assert span <= 116 and all(len(part) <= 480 for part in per_part)
    slots.extend([(slots[-1][0], [])] * (span * 12 - len(slots)))
    extra = span_check(slots) if spans else {}
    stash = [[None] * span for _ in range(12)]
    loads = []
    for team in range(12):
        last = None
        reads = 0
        for b in range(team * span, (team + 1) * span):
            expert, _ = slots[b]
            reads += last != expert
            last = expert
            assert stash[b % 12][b // 12] is None
            stash[b % 12][b // 12] = slots[b]
        loads.append(reads)

    # D sends each weight pair once to all partitions using it. Check
    # the sender's destination table against each receiver's CB cursor.
    destinations = [0] * 128
    ordinal = [0] * 3
    for key, tokens in enumerate(positions):
        if tokens:
            part = key % 3
            destinations[key // 3] |= (128 + ordinal[part] % 8 * 18) << (part * 8)
            ordinal[part] += 1
    # Every owner writes one contiguous token run and one weight run
    # per nonempty expert. Both use identical source and destination offsets.
    owners = {}
    for b, (expert, items) in enumerate(slots):
        for j, (token, _) in enumerate(items):
            owners.setdefault((token // 32, expert), []).append(b * 16 + j)
    assert sum(map(len, owners.values())) == 8 * rows
    for run in owners.values():
        assert run == list(range(run[0], run[0] + len(run)))
    if spans:
        extra["sends"] = 2 * sum(k[0] != 0 for k in owners)
    result = [[] for _ in range(rows)]
    down, batches = 0, 0
    for part, work in enumerate(per_part):
        pending = None
        active = None
        cb = 0
        cursor = 0
        for g in range(0, len(work), 4):
            blocks = work[g : g + 4]
            j = 0
            while j < len(blocks):
                expert = slots[blocks[j]][0]
                n = 2 if j % 2 == 0 and j + 1 < len(blocks) and slots[blocks[j + 1]][0] == expert else 1
                if pending is not None:
                    assert pending == (expert, g + j, n)
                    pending = None
                if active is None:
                    active = expert
                    target = destinations[expert] >> (8 * part) & 255
                    assert target == 128 + cursor
                    cursor = (cursor + 18) % 144
                    down += 1
                assert active == expert
                assert cb + n * 2 <= 8
                cb = (cb + n * 2) % 8
                used = set()
                for block in blocks[j : j + n]:
                    e, items = stash[block % 12][block // 12]
                    assert e == expert
                    for token, route in items:
                        assert owner(token) == part and token not in used
                        local = token // 32 - part_start[part] if contiguous else token // 96
                        assert 0 <= local < (block_count + 2 - part) // 3
                        address = local * 2048 + token % 32 // 16 * 512 + token % 16 * 16 + part
                        assert address < 65536 and address & 3 == part
                        block = address // 2048
                        absolute = block + part_start[part] if contiguous else block * 3 + part
                        assert absolute * 32 + ((address >> 5) & 16) + ((address >> 4) & 15) == token
                        used.add(token)
                        result[token].append((expert, route))
                j += n
                batches += 1
                if g + j == len(work) or slots[work[g + j]][0] != active:
                    active = None
                else:
                    first = g + j
                    pair = first % 2 == 0 and first + 1 < len(work) and slots[work[first + 1]][0] == active
                    size = 2 if pair else 1
                    pending = (active, first, size)
                    ahead = {t for b in work[first : first + size] for t, _ in slots[b][1]}
                    assert not used.intersection(ahead)
        assert active is None and pending is None

    assert result == [sorted((expert, slot) for slot, expert in enumerate(row)) for row in ids.tolist()]
    pages = []
    blocks = block_count
    for worker in range(108):
        part = worker % 3
        local_pages = 2 * ((blocks + 2 - part) // 3)
        assert local_pages <= 44
        for i in range(local_pages):
            b = i // 2 + part_start[part] if contiguous else i // 2 * 3 + part
            pages.append(b * 72 + worker // 3 * 2 + i % 2)
    assert sorted(pages) == list(range(blocks * 72))

    unique = ids.unique().numel()
    assert unique <= sum(loads) <= unique + 11
    assert unique <= down <= 3 * unique
    assert down == sum(ordinal) and sum(bool(x) for x in destinations) == unique
    router = (rows + 15) // 16
    per_matrix = 2304 * 288 * 2
    traffic = (sum(loads) * 2 + down) * per_matrix
    traffic += router * (2304 * 128 * 2 + 4 * 4096)
    traffic += (rows + 16 * router + blocks * 32) * 9216 + 108 * 1024
    maximum = max(map(len, per_part))
    busiest = span * 144 + maximum * 18 + min(router, 2) * 288
    return dict(
        rows=rows,
        expert=unique,
        span=span,
        w13=sum(loads),
        w2=down,
        max_w2=maximum,
        batches=batches,
        math_us=round(busiest * 64 / 1350, 1),
        dram_us=round(traffic / 512e3, 1),
        shared_us=round((traffic - (down - unique) * per_matrix) / 512e3, 1),
        **extra,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--spans", action="store_true")
    parser.add_argument("--contiguous", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = Path(__file__).resolve().parents[3]
    src = model / (".local/moe_2048" if args.long else "reference/artifacts/micro_fp32")
    for n in (1, 17, 32, 33, 64, 97, 128, 512, 579, 1025, 2047, 2048):
        schedule(torch.arange(8).expand(n, 8), args.contiguous, args.spans)
        schedule(torch.arange(n * 8).reshape(n, 8) % 128, args.contiguous, args.spans)
    for visit in (0, 5) if args.long else range(48):
        ids = torch.load(src / f"layer_{visit:02d}.pt", weights_only=True)["router_ids"]
        for n in (128, 256, 512, 1024, 2048):
            print("visit", visit, schedule(ids[torch.arange(n) % len(ids)], args.contiguous, args.spans))


if __name__ == "__main__":
    main()
