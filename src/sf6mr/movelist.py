"""Move lists and numpad notation.

Move-list CSV columns: ``move_id, display_name, input_notation, startup_frames,
total_frames``. ``input_notation`` is numpad notation relative to the character
(5 = neutral, 6 = forward, 4 = back, 2 = down, 1 = down-back, 3 = down-forward,
7/8/9 = up-back/up/up-forward) followed by the button(s): ``5LP``, ``2HK``, ``6HK``.
``|`` separates alternative inputs for the same move (``6MP|4MP``) and ``+`` joins
buttons pressed together (``5LP+LK``).

Phase 4 maps presses read from the input display to moves (``resolve_move``);
Phase 6 will add the reverse mapping (move -> input on the timeline).
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

BUTTONS = ("lp", "mp", "hp", "lk", "mk", "hk")
COLUMNS = ["move_id", "display_name", "input_notation", "startup_frames", "total_frames"]

Input = tuple[int, frozenset]  # (numpad digit, buttons)

# Screen direction -> numpad digit for a character facing right; facing left mirrors 4<->6.
_FACING_RIGHT = {"neutral": 5, "up": 8, "down": 2, "left": 4, "right": 6,
                 "up_left": 7, "up_right": 9, "down_left": 1, "down_right": 3}
_MIRROR = {1: 3, 3: 1, 4: 6, 6: 4, 7: 9, 9: 7, 2: 2, 5: 5, 8: 8}


@dataclass(frozen=True)
class Move:
    move_id: str
    display_name: str
    inputs: tuple[Input, ...]
    startup_frames: int
    total_frames: int


def screen_to_numpad(direction: str, facing: int) -> int | None:
    """Screen direction (``inputdisplay.DIRECTIONS``) -> numpad digit relative to the
    character. ``facing`` +1 = facing right, -1 = left, 0 = unknown (then only
    5/8/2, which don't depend on facing, can be resolved; otherwise None)."""
    d = _FACING_RIGHT[direction]
    if d in (2, 5, 8):
        return d
    if facing == 1:
        return d
    if facing == -1:
        return _MIRROR[d]
    return None


def parse_notation(notation: str) -> tuple[Input, ...]:
    """``"6MP|4MP"`` -> ``((6, {mp}), (4, {mp}))``; ``"5LP+LK"`` -> ``((5, {lp, lk}),)``."""
    out = []
    for alt in notation.split("|"):
        m = re.fullmatch(r"\s*([1-9])\s*([A-Za-z+\s]+)", alt)
        if not m:
            raise ValueError(f"can't parse input {alt!r} (expected e.g. 5LP, 2HK, 6MP|4MP, 5LP+LK)")
        btns = frozenset(b.strip().lower() for b in m.group(2).split("+"))
        if not btns or btns - set(BUTTONS):
            raise ValueError(f"unknown button in {alt!r}; buttons are {', '.join(b.upper() for b in BUTTONS)}")
        out.append((int(m.group(1)), btns))
    return tuple(out)


def load_movelist(path: str | Path) -> list[Move]:
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"{path}: columns must be {COLUMNS}, got {reader.fieldnames}")
        moves = [
            Move(r["move_id"], r["display_name"], parse_notation(r["input_notation"]),
                 int(r["startup_frames"]), int(r["total_frames"]))
            for r in reader
        ]
    ids = [m.move_id for m in moves]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate move_id")
    seen: dict[Input, str] = {}
    for m in moves:
        if not 0 < m.startup_frames <= m.total_frames:
            raise ValueError(f"{path}: {m.move_id} needs 0 < startup_frames <= total_frames")
        for inp in m.inputs:
            if inp in seen:
                raise ValueError(f"{path}: input {inp} used by both {seen[inp]} and {m.move_id}")
            seen[inp] = m.move_id
    return moves


def numpad_to_screen(digit: int, facing: int) -> str | None:
    """Numpad digit relative to the character -> screen direction name (the inverse of
    ``screen_to_numpad``). None if it depends on facing and facing is unknown (0)."""
    if digit in (2, 5, 8):
        facing = 1
    if facing not in (1, -1):
        return None
    d = digit if facing == 1 else _MIRROR[digit]
    return next(k for k, v in _FACING_RIGHT.items() if v == d)


def format_input(digit: int, buttons) -> str:
    """``(6, {hk})`` -> ``"6HK"``; ``(5, {lp, lk})`` -> ``"5LP+LK"`` (button order LP MP HP LK MK HK)."""
    return f"{digit}" + "+".join(b.upper() for b in BUTTONS if b in buttons)


def move_inputs(move: Move, facing: int) -> list[dict]:
    """The input(s) that perform ``move`` for a character facing ``facing``: one dict per
    alternative with ``numpad`` (``"6HK"``), ``screen_direction`` (``"left"`` when facing
    left; None if facing is unknown and it matters) and ``buttons`` (``"HK"``)."""
    return [
        {"numpad": format_input(d, b), "screen_direction": numpad_to_screen(d, facing),
         "buttons": "+".join(x.upper() for x in BUTTONS if x in b)}
        for d, b in move.inputs
    ]


def resolve_move(digit: int | None, buttons, moves: list[Move], fallback: dict | None = None) -> Move | None:
    """The move a grounded press of ``buttons`` with numpad ``digit`` performs.

    Exact match on (digit, buttons) first. Otherwise, if ``digit`` is in ``fallback``
    (e.g. ``{1: 2}``: a down-back press gives the crouching normal), try that digit.
    None when nothing matches: the press is something outside the move list.
    """
    if digit is None:
        return None
    key = frozenset(buttons)
    table = {inp: m for m in moves for inp in m.inputs}
    if (digit, key) in table:
        return table[(digit, key)]
    alt = (fallback or {}).get(digit)
    if alt is not None:
        return table.get((int(alt), key))
    return None
