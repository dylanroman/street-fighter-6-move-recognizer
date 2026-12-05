"""Event merging (required), smoothing and event scoring on synthetic predictions."""

import numpy as np
import pytest

from sf6mr import events as ev


def _probs(labels, K=4, p=0.9):
    """One-hot-ish probabilities for a label sequence (-1 = NaN row)."""
    out = np.full((len(labels), K), (1 - p) / (K - 1))
    for t, c in enumerate(labels):
        if c < 0:
            out[t] = np.nan
        else:
            out[t, c] = p
    return out


def test_runs_merge_across_short_gaps_and_short_runs_are_dropped():
    #        no_move  move 1 (10) w/ 2-frame flicker   no_move  move 2 (3 frames: too short)  move 3
    labels = [0] * 5 + [1] * 4 + [2] * 2 + [1] * 4 + [0] * 6 + [2] * 3 + [0] * 3 + [3] * 8
    probs = _probs(labels)
    pred, _ = ev.frame_predictions(probs)
    events = ev.frames_to_events(pred, probs, min_len={1: 5, 2: 5, 3: 5}, merge_gap=2)
    assert [(e["cls"], e["start"], e["end"]) for e in events] == [(1, 5, 15), (3, 27, 35)]
    assert events[0]["confidence"] == pytest.approx((8 * 0.9 + 2 * 0.1 / 3) / 10)


def test_gap_larger_than_merge_gap_splits_and_ignore_breaks_nothing():
    labels = [1] * 6 + [0] * 5 + [1] * 6 + [-1] * 2 + [1] * 6
    probs = _probs(labels)
    pred, _ = ev.frame_predictions(probs)
    events = ev.frames_to_events(pred, probs, min_len=4, merge_gap=3)
    assert [(e["start"], e["end"]) for e in events] == [(0, 6), (11, 25)]   # NaN frames bridged (gap 2 <= 3)
    assert ev.frames_to_events(pred, probs, min_len=4, merge_gap=1)[1:] == [
        {"cls": 1, "start": 11, "end": 17, "confidence": pytest.approx(0.9)},
        {"cls": 1, "start": 19, "end": 25, "confidence": pytest.approx(0.9)},
    ]


def test_min_confidence_and_min_lengths():
    labels = [1] * 10
    probs = _probs(labels, p=0.4)
    pred, _ = ev.frame_predictions(probs)
    assert ev.frames_to_events(pred, probs, 3, min_confidence=0.5) == []
    p = ev.EventParams(min_event_frames=4, min_event_fraction=0.33)
    assert ev.min_lengths({1: 13, 2: 41, 3: 6}, p) == {1: 5, 2: 14, 3: 4}


def test_smooth_probs_skips_nan_rows():
    p = _probs([1, 1, -1, 1, 2, 1, 1], K=3)
    s = ev.smooth_probs(p, 3)
    assert not np.isnan(s[2]).any()                     # filled from its neighbours
    assert s[4].argmax() == 1                           # one-frame flicker smoothed away
    assert np.allclose(s.sum(axis=1), 1)
    assert np.isnan(ev.smooth_probs(_probs([-1, -1, -1], K=3), 3)).all()
    assert np.array_equal(ev.smooth_probs(p, 1), p, equal_nan=True)


def test_match_events_and_edit_distance():
    true = [{"cls": 1, "start": 100}, {"cls": 2, "start": 200}, {"cls": 1, "start": 300}]
    pred = [{"cls": 1, "start": 103}, {"cls": 3, "start": 201}, {"cls": 1, "start": 296}, {"cls": 1, "start": 500}]
    m = ev.match_events(pred, true, tolerance=8)
    assert m["pairs"] == [(0, 0, 3), (2, 2, -4)]
    assert m["fp"] == [1, 3] and m["fn"] == [1]
    assert ev.edit_distance("5LP 2MK", "5LP 2MK") == 0
    assert ev.edit_distance(["5LP", "2MK", "6HK"], ["5LP", "6HK"]) == 1
    assert ev.edit_distance([], ["a", "b"]) == 2
