# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Scores the finished game into /logs/verifier/reward.json. `reward` is what GRPO trains on.

Win +1, draw +0.2, loss -0.5, unfinished -1, minus 0.2 per illegal move, clamped to [-1, 1].
"""

import json
import os
import sys
from pathlib import Path

BASE = {"X_WINS": 1.0, "DRAW": 0.2, "O_WINS": -0.5, "IN_PROGRESS": -1.0}


def score(state):
    illegal = state["illegal_moves"]
    reward = max(-1.0, min(1.0, BASE[state["status"]] - 0.2 * illegal))
    return {
        "reward": reward,
        "win": float(state["status"] == "X_WINS"),
        "draw": float(state["status"] == "DRAW"),
        "loss": float(state["status"] == "O_WINS"),
        "incomplete": float(state["status"] == "IN_PROGRESS"),
        "illegal_moves": float(illegal),
        "agent_moves": float(sum(1 for move in state["moves"] if move[0] == "X")),
    }


def main():
    path = Path(os.environ.get("TTT_STATE_FILE", "/var/lib/ttt/state.json"))
    state = (
        json.loads(path.read_text()) if path.exists() else {"status": "IN_PROGRESS", "illegal_moves": 0, "moves": []}
    )
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "/logs/verifier/reward.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(score(state)))


if __name__ == "__main__":
    main()
