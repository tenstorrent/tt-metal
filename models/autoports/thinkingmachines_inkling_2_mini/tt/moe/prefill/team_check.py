# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Simulate token routing and output ownership on 108 workers from saved IDs."""

import argparse
from pathlib import Path

import torch


def schedule(ids, contiguous=False):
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
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--contiguous", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = Path(__file__).resolve().parents[3]
    src = model / (".local/moe_2048" if args.long else "reference/artifacts/micro_fp32")
    for n in (1, 17, 32, 33, 64, 97, 128, 512, 579, 1025, 2047, 2048):
        schedule(torch.arange(8).expand(n, 8), args.contiguous)
        schedule(torch.arange(n * 8).reshape(n, 8) % 128, args.contiguous)
    for visit in (0, 5) if args.long else range(48):
        ids = torch.load(src / f"layer_{visit:02d}.pt", weights_only=True)["router_ids"]
        for n in (128, 256, 512, 1024, 2048):
            print("visit", visit, schedule(ids[torch.arange(n) % len(ids)], args.contiguous))


if __name__ == "__main__":
    main()
