"""Phase 5/8 helpers: per-frame class probabilities -> move events, and event scoring.

``probs (T, K)`` comes from the classifier's sliding windows (class 0 = no_move,
rows of NaN where the player's skeleton was missing). Steps:

1. ``smooth_probs``: moving average over ``smooth`` frames (NaN rows don't count).
2. per-frame argmax and its probability.
3. ``frames_to_events``: runs of the same move; runs of one move separated by at most
   ``merge_gap`` frames of anything else are merged; runs shorter than that move's
   minimum length are dropped (one-frame flickers); an event's confidence is the mean
   probability of its class over the event.

An event's ``start`` estimates the press frame (stage 4 labels a move from its press).
``match_events`` and ``edit_distance`` score predictions against the true presses.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

NO_MOVE = 0
IGNORE = -1


@dataclass(frozen=True)
class EventParams:
    smooth: int = 5                  # frames in the probability moving average (1 = off)
    merge_gap: int = 4               # same-move runs this close are one event
    min_event_frames: int = 4        # events shorter than max(this, fraction * total_frames) are dropped
    min_event_fraction: float = 0.33
    min_confidence: float = 0.0      # events with lower mean probability are dropped

    @classmethod
    def from_config(cls, cfg: dict | None) -> "EventParams":
        cfg = cfg or {}
        return cls(**{k: v for k, v in cfg.items() if k in {f.name for f in fields(cls)}})


def smooth_probs(probs: np.ndarray, k: int) -> np.ndarray:
    """Centred moving average along time; NaN rows are skipped (renormalised), rows
    with no valid neighbour stay NaN."""
    p = np.asarray(probs, float)
    if k <= 1:
        return p.copy()
    valid = ~np.isnan(p).any(axis=1)
    filled = np.where(valid[:, None], p, 0.0)
    kernel = np.ones(k)
    num = np.stack([np.convolve(filled[:, j], kernel, mode="same") for j in range(p.shape[1])], axis=1)
    den = np.convolve(valid.astype(float), kernel, mode="same")
    out = num / np.where(den > 0, den, np.nan)[:, None]
    return out


def frame_predictions(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """argmax class per frame (IGNORE where probs are NaN) and its probability."""
    p = np.asarray(probs, float)
    valid = ~np.isnan(p).any(axis=1)
    pred = np.full(len(p), IGNORE, int)
    conf = np.full(len(p), np.nan)
    pred[valid] = p[valid].argmax(axis=1)
    conf[valid] = p[valid].max(axis=1)
    return pred, conf


def _runs(labels: np.ndarray):
    edges = np.flatnonzero(np.diff(np.r_[np.nan, labels, np.nan]) != 0)
    return [(int(labels[a]), int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def frames_to_events(pred: np.ndarray, probs: np.ndarray, min_len: dict[int, int] | int,
                     merge_gap: int = 4, min_confidence: float = 0.0) -> list[dict]:
    """Merge per-frame predictions into events ``{cls, start, end, confidence}``
    (``end`` exclusive), sorted by start. ``probs`` (T, K) gives the confidences."""
    pred = np.asarray(pred, int)
    runs = [r for r in _runs(pred) if r[0] not in (NO_MOVE, IGNORE)]
    merged: list[list[int]] = []
    for c, a, b in runs:
        # The latest event of the same move, if it ended at most merge_gap frames ago:
        # extend it, and drop the short flickers of other moves inside the gap.
        k = next((i for i in range(len(merged) - 1, -1, -1) if merged[i][0] == c), None)
        if k is not None and a - merged[k][2] <= merge_gap:
            merged[k][2] = b
            del merged[k + 1:]
        else:
            merged.append([c, a, b])
    events = []
    for c, a, b in merged:
        need = min_len.get(c, 1) if isinstance(min_len, dict) else int(min_len)
        if b - a < need:
            continue
        col = np.asarray(probs, float)[a:b, c]
        conf = float(np.nanmean(col)) if np.isfinite(col).any() else 0.0
        if conf < min_confidence:
            continue
        events.append({"cls": c, "start": a, "end": b, "confidence": conf})
    return events


def min_lengths(total_frames: dict[int, int], params: EventParams = EventParams()) -> dict[int, int]:
    """Per class: max(min_event_frames, ceil(min_event_fraction * total_frames))."""
    return {c: max(params.min_event_frames, int(np.ceil(params.min_event_fraction * t)))
            for c, t in total_frames.items()}


def match_events(pred: list[dict], true: list[dict], tolerance: int = 8) -> dict:
    """Greedy one-to-one matching of predicted to true events of the **same class**
    whose starts are within ``tolerance`` frames (closest first). Returns
    ``{"pairs": [(pred_i, true_j, start_error)], "fp": [pred_i], "fn": [true_j]}``.
    ``start_error`` = predicted start - true start."""
    cand = []
    for i, p in enumerate(pred):
        for j, t in enumerate(true):
            d = p["start"] - t["start"]
            if p["cls"] == t["cls"] and abs(d) <= tolerance:
                cand.append((abs(d), i, j, d))
    used_p, used_t, pairs = set(), set(), []
    for _, i, j, d in sorted(cand):
        if i not in used_p and j not in used_t:
            used_p.add(i)
            used_t.add(j)
            pairs.append((i, j, d))
    return {"pairs": sorted(pairs, key=lambda x: x[1]),
            "fp": [i for i in range(len(pred)) if i not in used_p],
            "fn": [j for j in range(len(true)) if j not in used_t]}


def edit_distance(a, b) -> int:
    """Levenshtein distance between two sequences (e.g. of input strings)."""
    a, b = list(a), list(b)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]
