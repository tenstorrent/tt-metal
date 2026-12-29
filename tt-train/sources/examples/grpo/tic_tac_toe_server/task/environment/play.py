#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Tic-tac-toe as X: `python3 play.py <row> <col>`, or `python3 play.py board`.

The game is kept in $TTT_STATE_FILE, outside the model's folder. The opponent plays random moves, chosen by $TTT_SEED.
"""

import json
import os
import random
import sys
from pathlib import Path

LINES = [[(r, 0), (r, 1), (r, 2)] for r in range(3)] + [[(0, c), (1, c), (2, c)] for c in range(3)]
LINES += [[(0, 0), (1, 1), (2, 2)], [(0, 2), (1, 1), (2, 0)]]
MAX_ILLEGAL = 3


def get_status(board):
    for line in LINES:
        cells = {board[r][c] for r, c in line}
        if cells in ({"X"}, {"O"}):
            return f"{cells.pop()}_WINS"
    return "IN_PROGRESS" if any("." in row for row in board) else "DRAW"


def main():
    path = Path(os.environ["TTT_STATE_FILE"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        state = json.loads(path.read_text())
    else:
        state = {"board": [["."] * 3 for _ in range(3)], "status": "IN_PROGRESS", "moves": [], "illegal_moves": 0}
    board = state["board"]
    args = sys.argv[1:]

    def finish(message, code=0):
        path.write_text(json.dumps(state))
        print(message)
        print("\n".join(["  0 1 2", *(f"{r} " + " ".join(board[r]) for r in range(3)), f"Status: {state['status']}"]))
        sys.exit(code)

    def place(player, row, col):
        board[row][col] = player
        state["moves"].append([player, row, col])
        state["status"] = get_status(board)

    if args in (["board"], ["status"], ["show"]):
        finish("")
    if state["status"] != "IN_PROGRESS":
        finish(f"The game is over ({state['status']}). Stop playing.")
    if state["illegal_moves"] >= MAX_ILLEGAL:
        finish(f"Too many illegal moves ({state['illegal_moves']}). Game forfeited.", 1)
    try:
        row, col = (int(a) for a in args)
    except ValueError:
        row = col = -1
    if not (0 <= row <= 2 and 0 <= col <= 2) or board[row][col] != ".":
        state["illegal_moves"] += 1
        finish("ILLEGAL MOVE: use `python3 play.py <row> <col>` on an empty cell; rows and cols are 0, 1 or 2.", 1)

    place("X", row, col)
    if state["status"] != "IN_PROGRESS":
        finish(f"You played ({row}, {col}). Game over: {state['status']}.")
    rng = random.Random(int(os.environ["TTT_SEED"]) * 1009 + len(state["moves"]) * 37)
    o_row, o_col = rng.choice([(r, c) for r in range(3) for c in range(3) if board[r][c] == "."])
    place("O", o_row, o_col)
    tail = f"Game over: {state['status']}." if state["status"] != "IN_PROGRESS" else "Your turn."
    finish(f"You played ({row}, {col}). Opponent O played ({o_row}, {o_col}). {tail}")


if __name__ == "__main__":
    main()
