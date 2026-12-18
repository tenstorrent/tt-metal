# SPDX-License-Identifier: Apache-2.0
"""Configure the six-shard 512-row windows on a BF16 million-token server."""

MODES = ("striped", "bins", "balanced", "ring", "handoff", "flow", "isolated", "peers", "peers_hand")


def peer_packets(destinations, peers):
    """The relay sends a ready word to every reader after the payload fence."""
    assert len(peers) == len(set(peers)) == 16
    targets = set()
    for lo, hi, count in destinations:
        block = {(x << 16) | y for x in range(lo >> 16, (hi >> 16) + 1) for y in range(lo & 65535, (hi & 65535) + 1)}
        assert len(block) == count and targets.isdisjoint(block)
        targets.update(block)
    assert targets == set(peers)
    return [(xy, xy, 1) for xy in peers]


def configure(stage, mode):
    if mode not in MODES:
        raise ValueError(f"Unknown long-context scan {mode}")
    assert stage.long_shards == 6 and stage.early_stream and stage.multicast_after == 32768
    assert stage.pilot_carry and stage.pilot_tail == 81920 and stage.sample_threshold == 4
    stage.striped_tail = True
    if mode == "striped":
        return
    stage.pilot_bins = True
    if mode == "balanced":
        stage.balance_tail = True
    if mode in ("ring", "handoff", "flow", "isolated", "peers", "peers_hand"):
        # The per-sender ring uses the table scratch that the detached
        # loader owns in the baseline. Select one transport per trace.
        stage.detach_at = 0
        stage.shared_tiles = True
        stage.aligned_loaders = True
        stage.key_masks = True
        stage.local_pilot = True
        stage.ring_pairs = 3
        stage.handoff_tail = mode in ("handoff", "flow", "isolated", "peers_hand")
        if mode in ("flow", "isolated", "peers", "peers_hand"):
            stage.isolated_loaders = mode == "isolated"
            stage.relay_ring = stage.peer_signals = mode in ("peers", "peers_hand")
            stage.flow_ring = stage.pair_stream = stage.window_stream = True
