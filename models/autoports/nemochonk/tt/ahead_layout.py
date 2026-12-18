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
