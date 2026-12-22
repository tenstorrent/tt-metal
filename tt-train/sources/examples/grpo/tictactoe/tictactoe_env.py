# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python 3x3 Tic-Tac-Toe environment and GRPO reward scorer.

Adapted from Nikola Drakulić's ``ndrakulic/ttt-rl-poc`` (``game/engine.py`` +
``game/scorer.py``) for single-turn move selection and full-game rollout
evaluation on Llama-3.1-8B-Instruct with zero external dependencies.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

EMPTY = "."
PLAYER_X = "X"
PLAYER_O = "O"

WIN_LINES: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)

SYSTEM_PROMPT = (
    "You are an expert Tic-Tac-Toe player playing as X on a 3x3 board. "
    "Rows are numbered 0, 1, 2 from top to bottom, and columns are numbered 0, 1, 2 from left to right. "
    "An empty cell is marked with '.'. X goes next. "
    "Your goal is to win immediately if a winning move exists, block O if O threatens to win on the next turn, "
    "or otherwise choose the strongest strategic empty square (center, corners, forks). "
    "Never play on an occupied square. "
    "Briefly state your reasoning in one short sentence, then output your chosen move inside "
    "<move>row,col</move> tags (for example: <move>1,1</move>)."
)

_MOVE_TAG_RE = re.compile(r"<move>\s*([0-2])\s*,\s*([0-2])\s*</move>", re.IGNORECASE)
_PAIR_RE = re.compile(r"\b([0-2])\s*,\s*([0-2])\b")


def check_winner(board: Sequence[str]) -> Optional[str]:
    for a, b, c in WIN_LINES:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a]
    return None


def legal_moves(board: Sequence[str]) -> List[int]:
    return [i for i, cell in enumerate(board) if cell == EMPTY]


def is_terminal(board: Sequence[str]) -> bool:
    return check_winner(board) is not None or not legal_moves(board)


def format_board(board: Sequence[str]) -> str:
    lines = ["    col 0 | col 1 | col 2", "   -------+-------+------"]
    for r in range(3):
        c0, c1, c2 = board[3 * r], board[3 * r + 1], board[3 * r + 2]
        lines.append(f"r{r}:   {c0}   |   {c1}   |   {c2}")
    return "\n".join(lines)


def _minimax(board: List[str], turn: str, cache: Dict[Tuple[str, str], int]) -> int:
    winner = check_winner(board)
    if winner == PLAYER_X:
        return 1
    if winner == PLAYER_O:
        return -1
    moves = legal_moves(board)
    if not moves:
        return 0
    key = ("".join(board), turn)
    cached = cache.get(key)
    if cached is not None:
        return cached
    if turn == PLAYER_X:
        best = -2
        for m in moves:
            board[m] = PLAYER_X
            val = _minimax(board, PLAYER_O, cache)
            board[m] = EMPTY
            if val > best:
                best = val
            if best == 1:
                break
    else:
        best = 2
        for m in moves:
            board[m] = PLAYER_O
            val = _minimax(board, PLAYER_X, cache)
            board[m] = EMPTY
            if val < best:
                best = val
            if best == -1:
                break
    cache[key] = best
    return best


def minimax_best_moves(board: Sequence[str], player: str) -> Tuple[int, List[int]]:
    """Return ``(best_value_for_X, list_of_optimal_cell_indices)`` for ``player``."""
    b = list(board)
    cache: Dict[Tuple[str, str], int] = {}
    moves = legal_moves(b)
    if not moves:
        return 0, []
    scored: List[Tuple[int, int]] = []
    next_turn = PLAYER_O if player == PLAYER_X else PLAYER_X
    for m in moves:
        b[m] = player
        val = _minimax(b, next_turn, cache)
        b[m] = EMPTY
        scored.append((val, m))
    best_val = max(v for v, _ in scored) if player == PLAYER_X else min(v for v, _ in scored)
    return best_val, [m for v, m in scored if v == best_val]


def parse_move(text: str) -> Optional[Tuple[int, int]]:
    """Parse ``(row, col)`` from ``<move>r,c</move>`` (fallback: last ``r,c`` pair)."""
    m = _MOVE_TAG_RE.search(text)
    if m is not None:
        return int(m.group(1)), int(m.group(2))
    pairs = _PAIR_RE.findall(text)
    if pairs:
        r, c = pairs[-1]
        return int(r), int(c)
    return None


@dataclass(frozen=True)
class TicTacToeExample:
    board: str  # 9-char string of '.', 'X', 'O'
    move_number: int
    optimal_moves: Tuple[int, ...]
    best_value: int


def generate_tictactoe_positions(num_examples: int, *, seed: int = 42) -> List[TicTacToeExample]:
    """Generate diverse non-terminal X-to-move 3x3 positions (opening + mid-game tactical)."""
    rng = random.Random(seed)
    seen: set[str] = set()
    examples: List[TicTacToeExample] = []

    # Always include clean tactical & opening positions first, then random reachable states.
    attempts = 0
    while len(examples) < num_examples and attempts < num_examples * 50:
        attempts += 1
        board = [EMPTY] * 9
        # Play k pairs of (X, O) moves (k in {0, 1, 2, 3}) so X is always to move.
        pairs = rng.choice([1, 1, 2, 2, 3, 0])
        ok = True
        for _ in range(pairs):
            xm = legal_moves(board)
            if not xm:
                ok = False
                break
            board[rng.choice(xm)] = PLAYER_X
            if is_terminal(board):
                ok = False
                break
            om = legal_moves(board)
            if not om:
                ok = False
                break
            board[rng.choice(om)] = PLAYER_O
            if is_terminal(board):
                ok = False
                break
        if not ok or is_terminal(board):
            continue
        key = "".join(board)
        if key in seen and len(seen) < 200:
            continue
        seen.add(key)
        best_val, opt = minimax_best_moves(board, PLAYER_X)
        examples.append(
            TicTacToeExample(
                board=key,
                move_number=2 * pairs + 1,
                optimal_moves=tuple(opt),
                best_value=best_val,
            )
        )
    if not examples:
        raise RuntimeError("Failed to generate any Tic-Tac-Toe positions")
    # Cycle deterministically if num_examples > unique reachable count.
    while len(examples) < num_examples:
        examples.append(examples[len(examples) % len(seen)])
    return examples[:num_examples]


def build_tictactoe_prompt(tokenizer, board_str: str, move_number: int) -> str:
    """Format a Tic-Tac-Toe board into a Llama-3.1 chat prompt (>= 128 tokens for P/D disagg)."""
    board = list(board_str)
    empty_coords = ", ".join(f"({i // 3},{i % 3})" for i in legal_moves(board))
    user_msg = (
        f"Move #{move_number} — it is X's turn.\n\n"
        f"Current 3x3 board:\n{format_board(board)}\n\n"
        f"Legal empty squares (row,col): {empty_coords}\n\n"
        "Analyze threats and winning lines for both X and O, then output your move as <move>row,col</move>."
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def score_tictactoe_completion(
    completion: str,
    board_str: str,
    *,
    opponent: str = "minimax",
    seed: int = 0,
) -> float:
    """Score one model completion for ``board_str`` in ``[-1.0, 1.0]``.

    Mirrors ``ttt-rl-poc``'s scorer semantics:
    * Unparseable move -> ``-1.0``
    * Illegal (occupied) move -> ``-0.8``
    * Legal move:
      * Immediate win -> ``+1.0``
      * Otherwise evaluate game-theoretic outcome (or random-playout against ``opponent``)
        plus a small ``+0.15`` format bonus for using explicit ``<move>r,c</move>`` tags
        and optimal-move shaping so GRPO gets clean within-group advantage signal.
    """
    parsed = parse_move(completion)
    if parsed is None:
        return -1.0
    r, c = parsed
    idx = 3 * r + c
    board = list(board_str)
    if idx < 0 or idx >= 9 or board[idx] != EMPTY:
        return -0.8

    has_tag = _MOVE_TAG_RE.search(completion) is not None
    fmt_bonus = 0.1 if has_tag else 0.0

    # Check immediate win
    board[idx] = PLAYER_X
    if check_winner(board) == PLAYER_X:
        return min(1.0, 0.9 + fmt_bonus)
    if not legal_moves(board):
        return 0.2 + fmt_bonus

    # Compare move value against minimax optimal move value on this board
    best_val, opt_moves = minimax_best_moves(list(board_str), PLAYER_X)
    if opponent == "minimax":
        cache: Dict[Tuple[str, str], int] = {}
        move_val = _minimax(board, PLAYER_O, cache)
        if idx in opt_moves:
            base = 0.85 if best_val > 0 else (0.55 if best_val == 0 else 0.2)
        elif move_val == 0:
            base = 0.15
        else:
            # Blundered a winning/drawing board into a forced loss
            base = -0.5
        return max(-1.0, min(1.0, base + fmt_bonus))

    # Random-opponent rollout from after X's move
    rng = random.Random(seed)
    turn = PLAYER_O
    while not is_terminal(board):
        mv = legal_moves(board)
        if turn == PLAYER_O:
            board[rng.choice(mv)] = PLAYER_O
            turn = PLAYER_X
        else:
            _, x_opt = minimax_best_moves(board, PLAYER_X)
            board[rng.choice(x_opt)] = PLAYER_X
            turn = PLAYER_O
    winner = check_winner(board)
    if winner == PLAYER_X:
        base = 0.9
    elif winner == PLAYER_O:
        base = -0.5
    else:
        base = 0.2
    return max(-1.0, min(1.0, base + fmt_bonus))


def tictactoe_reward(completions: Sequence[str], board: Sequence[str], **kwargs) -> List[float]:
    """GRPOTrainer reward function compatible with HuggingFace ``Dataset`` columns."""
    opponent = str(kwargs.get("opponent", "minimax"))
    return [
        score_tictactoe_completion(text, b, opponent=opponent, seed=idx)
        for idx, (text, b) in enumerate(zip(completions, board))
    ]
