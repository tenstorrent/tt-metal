# SPDX-License-Identifier: Apache-2.0
"""Configure the six-shard 512-row windows on a BF16 million-token server."""

MODES = ("striped", "bins", "balanced", "ring", "handoff", "flow", "isolated")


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
    if mode in ("ring", "handoff", "flow", "isolated"):
        # The per-sender ring uses the table scratch that the detached
        # loader owns in the baseline. Select one transport per trace.
        stage.detach_at = 0
        stage.shared_tiles = True
        stage.aligned_loaders = True
        stage.key_masks = True
        stage.local_pilot = True
        stage.ring_pairs = 3
        stage.handoff_tail = mode in ("handoff", "flow", "isolated")
        if mode in ("flow", "isolated"):
            stage.isolated_loaders = mode == "isolated"
            stage.flow_ring = stage.pair_stream = stage.window_stream = True
