# SPDX-License-Identifier: Apache-2.0


def assign(size, reserved, targets):
    """Use each free target itself, then a nearby relay for each busy target."""
    free = {(x, y) for x in range(size[0]) for y in range(size[1])} - set(reserved)
    if len(targets) > len(free) or len(set(targets)) != len(targets):
        raise ValueError("Need one unique producer and consumer per shard")
    spare = free - set(targets)
    for x, y in targets:
        if (x, y) in free:
            yield (x, y)
        else:
            p = min(spare, key=lambda a: (abs(a[0] - x) + abs(a[1] - y), a))
            spare.remove(p)
            yield p


def batch_streams(size, reserved, targets):
    """Split the forty stripes evenly between two NoCs on free GDP cores.

    A physical bank has two gate and three latent readers. Interleave the
    banks on each stream so that both first and second waves use all banks.
    """
    free = [(x, y) for y in range(size[1]) for x in range(size[0]) if (x, y) not in reserved]
    if len(free) < 10 or len(targets) != 40 or len(set(targets)) != 40:
        raise ValueError("Need ten spare producer cores and forty distinct destinations")
    count = min(len(free), 20)
    # Gate0, gate1, latent0, latent1, latent2 within each bank.
    permutation = [2 * b + s if s < 2 else 16 + 3 * b + s - 2 for s in range(5) for b in range(8)]
    return [(free[k], permutation[k :: 2 * count], permutation[count + k :: 2 * count]) for k in range(count)]


def column_streams(size, streams, targets):
    """Shorten horizontal relay paths while preserving the per-port bank mix."""
    placed = [(point, [], []) for point, *_ in streams]
    for port in (1, 2):
        remaining = {i for stream in streams for i in stream[port]}
        extra = len(remaining) - len(placed)
        assert 0 <= extra <= len(placed)

        def distance(pair):
            (point, *_), idx = pair
            x, y = point
            dx, dy = abs(targets[idx][0] - x), abs(targets[idx][1] - y)
            return min(dx, size[0] - dx), min(dy, size[1] - dy), point, idx

        # Only 'extra' movers may carry a second stripe. Thus all
        # movers keep one or two stripes and use the same scratch CBs.
        choices = [(worker, idx) for worker in placed for idx in remaining]
        for worker, idx in sorted(choices, key=distance):
            slots = worker[port]
            if idx not in remaining or len(slots) == 2 or (slots and not extra):
                continue
            extra -= int(bool(slots))
            slots.append(idx)
            remaining.remove(idx)
        assert not remaining and not extra
    return placed


def index_targets(workers, targets, cap):
    """Assign local prefixes where the DSA and expert worker sets overlap."""
    assert len(workers) == len(set(workers)) == 64
    assert len(targets) == len(set(targets)) == 40 and cap in (4, 5)
    available = set(workers)
    joined = []
    for b in range(8):
        # Two gate readers and three latent readers per DRAM bank.
        group = [2 * b, 2 * b + 1, 16 + 3 * b, 17 + 3 * b, 18 + 3 * b]
        joined.extend([i for i in group if targets[i] in available][:cap])
    return joined


def remaining_streams(size, reserved, targets, joined):
    """Give each remaining stripe one dedicated mover, local whenever possible."""
    assert len(targets) == len(set(targets)) == 40
    assert len(joined) == len(set(joined)) and all(0 <= i < 40 and targets[i] in reserved for i in joined)
    indices = [i for i in range(40) if i not in joined]
    workers = assign(size, reserved, [targets[i] for i in indices])
    return [
        (core, [i], []) if core == targets[i] else (core, [], [i]) for core, i in zip(workers, indices, strict=True)
    ]


def prior_roles(size, reserved, gates, latent):
    """Select disjoint shortcut workers for one single-token GDP program."""
    assert len(gates) == 16 and len(latent) == 24
    workers = list(assign(size, reserved, [*gates, *latent]))
    available = {(x, y) for y in range(size[1]) for x in range(size[0])} - set(reserved) - set(workers)
    if not available:
        raise ValueError("Need a free coordinator for the shortcut")
    leader = min(available, key=lambda p: (p[0] + abs(p[1] - 1), p))
    return leader, workers[:16], workers[16:]
