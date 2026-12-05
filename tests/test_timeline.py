"""Events -> input timeline (screen directions via facing), on synthetic events."""

import numpy as np

from sf6mr.movelist import Move, parse_notation
from sf6mr.timeline import build_timeline

MOVES = [
    Move("stLP", "Standing LP", parse_notation("5LP"), 4, 13),
    Move("6HK", "6HK", parse_notation("6HK"), 16, 40),
    Move("64MP", "6MP / 4MP", parse_notation("6MP|4MP"), 7, 24),
]
CLASSES = ["no_move", "stLP", "6HK", "64MP"]


def test_build_timeline():
    facing = np.r_[np.ones(100, np.int8), -np.ones(100, np.int8)]
    events = [
        {"cls": 2, "start": 150, "end": 190, "confidence": 0.81},   # 6HK facing left
        {"cls": 1, "start": 10, "end": 23, "confidence": 0.9},
        {"cls": 2, "start": 50, "end": 90, "confidence": 0.7},      # 6HK facing right
        {"cls": 3, "start": 199, "end": 220, "confidence": 0.6},
    ]
    rows = build_timeline(events, MOVES, CLASSES, facing, fps=60, offset=-2)
    assert [r["frame"] for r in rows] == [8, 48, 148, 197]          # sorted, shifted by the offset
    assert rows[0]["input"] == "5LP" and rows[0]["screen_input"] == "N LP" and rows[0]["time_s"] == round(8 / 60, 3)
    assert rows[1]["screen_input"] == "→ HK" and rows[2]["screen_input"] == "← HK"
    assert rows[2]["screen_input_ascii"] == "L+HK" and rows[2]["facing"] == -1
    assert rows[3]["input"] == "6MP / 4MP" and rows[3]["screen_input"] == "← MP / → MP"


def test_unknown_facing_and_clipping():
    facing = np.zeros(50, np.int8)
    rows = build_timeline([{"cls": 2, "start": 49, "end": 60, "confidence": 0.5}], MOVES, CLASSES, facing, offset=5)
    assert rows[0]["frame"] == 49 and rows[0]["screen_input"] == "? HK"
    assert build_timeline([], MOVES, CLASSES, facing) == []


def test_columns_match_rows():
    from sf6mr.timeline import COLUMNS

    rows = build_timeline([{"cls": 1, "start": 3, "end": 9, "confidence": 0.5}], MOVES, CLASSES, np.ones(20, np.int8))
    assert list(rows[0]) == COLUMNS
