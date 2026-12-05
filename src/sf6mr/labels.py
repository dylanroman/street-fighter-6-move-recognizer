"""Stage 4 helpers: turn input-display presses into frame labels and training clips.

Per video (all frame indices 0-based source frames):

1. **Who is the player.** The input display shows the player's inputs. The tracked
   fighter (P1/P2 from stage 2) whose on-screen motion follows the held left/right
   arrows is the player (``identify_player``); the training dummy doesn't move with them.
2. **Facing at each press** (``facing_at_press``): the side of the opponent the player
   is on at the nearest frame where both hips are known, else stage 3's facing. Only
   forward/back presses need it.
3. **Frame labels** (``frame_labels``): a press of move *m* at frame *s* labels frames
   ``[s, s + total_frames(m))`` with *m*, cut short by the next press. Presses that
   aren't in the move list (jump-ins, specials, throws, unknown command normals) and
   frames where the display can't be read (pause menu) are IGNORE. Everything else is
   ``no_move``.
4. **Clips**: one row per move instance (its labelled span) and fixed-length
   ``no_move`` windows away from moves (``no_move_windows``). Clips are frame ranges
   into the stage-3 skeletons; Phase 5 cuts its training windows from them, so the
   window length can change without relabelling.
5. **Split** (``split_boundary``): test = whole videos matching a pattern (the mixed
   recordings); validation = the last ``val_fraction`` of every other video by time
   (from the first of its last 20% presses); train = the rest.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

IGNORE = -1
NO_MOVE = 0  # class index of no_move; moves are 1..K in move-list order
L_HIP, R_HIP, L_ANKLE, R_ANKLE = 11, 12, 15, 16


@dataclass(frozen=True)
class AutolabelParams:
    direction_fallback: dict | None = None  # numpad digit -> digit tried when no exact match ({1: 2})
    other_frames: int = 45        # frames ignored after a press that isn't in the move list
    facing_window: int = 30       # look this many frames either side of a press for both fighters
    facing_margin: float = 0.25   # ... at least this many torso lengths apart
    airborne_line: float = 0.82   # press with the lowest ankle above this fraction of frame height = jump-in
    val_fraction: float = 0.2
    test_pattern: str = "mixed"   # videos whose name contains this are test-only
    no_move_window: int = 30
    no_move_stride: int = 30
    no_move_margin: int = 6       # no_move windows stay this many frames away from moves / ignored frames
    min_coverage: float = 0.8     # clips need the player's hips in at least this share of frames
    min_identify_frames: int = 30

    @classmethod
    def from_config(cls, cfg: dict | None) -> "AutolabelParams":
        cfg = dict(cfg or {})
        known = {f.name for f in fields(cls)}
        params = {k: v for k, v in cfg.items() if k in known}
        if params.get("direction_fallback") is not None:
            params["direction_fallback"] = {int(k): int(v) for k, v in params["direction_fallback"].items()}
        return cls(**params)


# ---------------------------------------------------------------- who and which way

_ARROW_SIGN = {"left": -1, "right": 1}


def identify_player(direction_names, center_x: np.ndarray, min_frames: int = 30):
    """Which tracked fighter (0/1) the input display belongs to.

    ``direction_names``: (T,) screen direction of the newest input row (None if
    unreadable). ``center_x``: (T, 2) hip-centre x in pixels (NaN = unknown).
    Score per fighter = mean of (arrow sign x frame-to-frame x velocity) over frames
    where left/right is held. Returns ``(player or None, scores (2,), n_frames)``;
    None when there's too little walking or the two scores don't separate.
    """
    sign = np.array([_ARROW_SIGN.get(d, 0) if d else 0 for d in direction_names], float)
    vx = np.diff(np.asarray(center_x, float), axis=0, prepend=np.nan)
    use = (sign != 0)[:, None] & np.isfinite(vx)
    n = use.sum(0)
    scores = np.array([np.mean(sign[use[:, p]] * vx[use[:, p], p]) if n[p] else np.nan for p in range(2)])
    if min(n) < min_frames or not np.isfinite(scores).all():
        return None, scores, int(min(n))
    p = int(np.argmax(scores))
    return (p if scores[p] > 0 and scores[p] > scores[1 - p] else None), scores, int(min(n))


def facing_at_press(t: int, self_x: np.ndarray, opp_x: np.ndarray, scale: np.ndarray,
                    fallback: np.ndarray, window: int = 30, margin: float = 0.25) -> int:
    """+1 facing right, -1 left, 0 unknown at frame ``t``: the side of the opponent at
    the nearest frame within ``window`` where both hips are known and at least
    ``margin`` torso lengths apart (earlier frame wins a tie), else ``fallback[t]``."""
    T = len(self_x)
    for d in range(window + 1):
        for u in (t - d, t + d) if d else (t,):
            if 0 <= u < T:
                dx = opp_x[u] - self_x[u]
                if np.isfinite(dx) and np.isfinite(scale[u]) and abs(dx) > margin * scale[u]:
                    return int(np.sign(dx))
    return int(fallback[t])


def is_airborne(keypoints_player: np.ndarray, t: int, frame_h: int, line: float = 0.82,
                min_score: float = 0.3, box_bottom: float | None = None) -> bool:
    """True only if the fighter's box (when known) ends above the ground line *and* a
    visible ankle says so too. A box reaching the floor means grounded even if the pose
    is off (fighter half out of frame); no ankles means unknown, counted as grounded."""
    if box_bottom is not None and np.isfinite(box_bottom) and box_bottom >= line * frame_h:
        return False
    ank = keypoints_player[t, [L_ANKLE, R_ANKLE]]
    ok = np.isfinite(ank[:, 1]) & (ank[:, 2] >= min_score)
    return bool(ok.any() and ank[ok, 1].max() < line * frame_h)


# ---------------------------------------------------------------- frame labels

def frame_labels(n_frames: int, press_frames, press_class, press_total, valid: np.ndarray,
                 other_frames: int = 45):
    """Per-frame class: ``NO_MOVE`` (0), a move (1..K) or ``IGNORE`` (-1).

    ``press_class[i]`` is the move's class (>= 1) or IGNORE for a press that isn't in
    the move list; ``press_total[i]`` its total frames (unused for IGNORE presses,
    which blank ``other_frames``). Each span ends early at the next press. Frames
    where ``valid`` is False are IGNORE. Returns ``(labels (T,) int16, truncated (N,) bool)``.
    """
    f = np.asarray(press_frames, int)
    if np.any(np.diff(f) < 0):
        raise ValueError("press_frames must be sorted")
    labels = np.zeros(n_frames, np.int16)
    truncated = np.zeros(len(f), bool)
    for i, (s, c, tot) in enumerate(zip(f, press_class, press_total)):
        length = other_frames if c == IGNORE else int(tot)
        e = min(s + length, n_frames)
        if i + 1 < len(f) and f[i + 1] < e:
            e = int(f[i + 1])
            truncated[i] = True
        labels[s:e] = c
    labels[~np.asarray(valid, bool)] = IGNORE
    return labels, truncated


# ---------------------------------------------------------------- clips and split

def split_boundary(n_frames: int, move_press_frames, val_fraction: float = 0.2) -> int:
    """First validation frame: the frame of the first of the last ``val_fraction`` of
    presses (at least one), or ``(1 - val_fraction) * n_frames`` without presses."""
    f = np.sort(np.asarray(move_press_frames, int))
    if len(f) == 0:
        return int(round((1 - val_fraction) * n_frames))
    k = max(1, int(round(val_fraction * len(f))))
    return int(f[len(f) - k])


def coverage(hips_known: np.ndarray, start: int, end: int) -> float:
    return float(np.mean(hips_known[start:end])) if end > start else 0.0


def no_move_windows(labels: np.ndarray, window: int = 30, stride: int = 30, margin: int = 6,
                    boundary: int | None = None) -> list[tuple[int, int]]:
    """``[start, end)`` windows of all-``no_move`` frames at least ``margin`` frames
    from any other label, not crossing ``boundary`` (the train/val split)."""
    lab = np.asarray(labels)
    ok = lab == NO_MOVE
    if margin > 0:
        bad = np.flatnonzero(~ok)
        near = np.zeros_like(ok)
        for b in bad:
            near[max(0, b - margin):b + margin + 1] = True
        ok &= ~near
    if boundary is not None and 0 < boundary < len(ok):
        ok = ok.copy()
        ok[boundary - 1] = False  # cut runs at the split so no window crosses it
    out = []
    edges = np.diff(np.r_[0, ok.astype(int), 0])
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        for s in range(a, b - window + 1, stride):
            out.append((int(s), int(s + window)))
    return out
