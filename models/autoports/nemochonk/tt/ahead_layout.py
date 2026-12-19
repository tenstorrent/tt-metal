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


def prior_roles(size, reserved, gates, latent):
    """Select disjoint shortcut workers for one single-token GDP program."""
    assert len(gates) == 16 and len(latent) == 24
    workers = list(assign(size, reserved, [*gates, *latent]))
    available = {(x, y) for y in range(size[1]) for x in range(size[0])} - set(reserved) - set(workers)
    if not available:
        raise ValueError("Need a free coordinator for the shortcut")
    leader = min(available, key=lambda p: (p[0] + abs(p[1] - 1), p))
    return leader, workers[:16], workers[16:]
