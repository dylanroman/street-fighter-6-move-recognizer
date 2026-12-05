"""Phase 6 helpers: move events -> an input timeline.

Each event from stage 5 (``events.csv``: move, start, end, confidence) becomes one
input: the frame the button was pressed, the move, and the input that performs it in
numpad notation (relative to the character) and as a screen direction (using the
player's facing at that frame, from stage 3).

Events start at the press frame (stage 4 labels a move from its press, and the
classifier predicts the label of a window's centre frame), so ``input frame = event
start + offset`` with ``offset`` = the median start error measured on validation data
(``05_train_stgcn`` saves it; 0 if not measured).
"""

from __future__ import annotations

import numpy as np

from .movelist import Move, move_inputs

ARROWS = {"neutral": "N", "up": "↑", "down": "↓", "left": "←", "right": "→",
          "up_left": "↖", "up_right": "↗", "down_left": "↙", "down_right": "↘"}
ASCII = {"neutral": "N", "up": "U", "down": "D", "left": "L", "right": "R",
         "up_left": "UL", "up_right": "UR", "down_left": "DL", "down_right": "DR"}
COLUMNS = ["frame", "time_s", "move_id", "display_name", "input", "screen_input", "screen_input_ascii",
           "facing", "event_start", "event_end", "confidence"]


def build_timeline(events: list[dict], moves: list[Move], classes: list[str], facing: np.ndarray,
                   fps: float = 60.0, offset: int = 0) -> list[dict]:
    """One row per event, sorted by input frame. ``classes`` maps class index -> move_id
    (index 0 = no_move); ``facing (T,)`` is the player's facing (+1/-1/0)."""
    by_id = {m.move_id: m for m in moves}
    T = len(facing)
    rows = []
    for e in sorted(events, key=lambda e: e["start"]):
        move = by_id[classes[e["cls"]]]
        frame = int(np.clip(e["start"] + offset, 0, T - 1))
        f = int(facing[frame])
        alts = move_inputs(move, f)
        screen = [a["screen_direction"] for a in alts]
        rows.append({
            "frame": frame,
            "time_s": round(frame / fps, 3),
            "move_id": move.move_id,
            "display_name": move.display_name,
            "input": " / ".join(a["numpad"] for a in alts),
            "screen_input": " / ".join(f"{ARROWS[s]} {a['buttons']}" if s else f"? {a['buttons']}"
                                       for s, a in zip(screen, alts)),
            "screen_input_ascii": " / ".join(f"{ASCII[s]}+{a['buttons']}" if s else f"?+{a['buttons']}"
                                             for s, a in zip(screen, alts)),
            "facing": f,
            "event_start": int(e["start"]),
            "event_end": int(e["end"]),
            "confidence": round(float(e["confidence"]), 3),
        })
    return rows
