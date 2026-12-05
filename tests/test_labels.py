"""Auto-labeling: player identification, facing at presses, frame labels, no_move
windows and the train/val split, on synthetic data."""

import numpy as np
import pytest

from sf6mr import labels as lb
from sf6mr.labels import IGNORE, NO_MOVE, AutolabelParams


def test_identify_player_follows_the_arrows():
    T = 200
    rng = np.random.default_rng(0)
    arrows = np.array(["right"] * 50 + ["neutral"] * 50 + ["left"] * 50 + [None] * 50, dtype=object)
    # Player = fighter 1: walks right then left. Fighter 0 (dummy) jitters in place;
    # the camera follows, so the dummy drifts against the walk direction a little.
    walk = np.r_[np.full(50, 4.0), np.zeros(50), np.full(50, -4.0), np.zeros(50)]
    x1 = 800 + np.cumsum(walk)
    x0 = 1400 - 0.5 * np.cumsum(walk) + rng.normal(0, 0.5, T)
    p, scores, n = lb.identify_player(arrows, np.c_[x0, x1])
    assert p == 1 and scores[1] > 3 and scores[0] < 0 and n >= 99
    # Too little walking: undecided
    p, _, _ = lb.identify_player(arrows[:10], np.c_[x0, x1][:10], min_frames=30)
    assert p is None


def test_facing_at_press():
    T = 100
    self_x = np.full(T, 500.0)
    opp_x = np.full(T, 1200.0)
    opp_x[40:60] = np.nan              # opponent lost around the press
    opp_x[70:] = 300.0                 # ... then on the other side
    scale = np.full(T, 200.0)
    fallback = np.full(T, -1, np.int8)
    assert lb.facing_at_press(10, self_x, opp_x, scale, fallback) == 1
    assert lb.facing_at_press(50, self_x, opp_x, scale, fallback, window=12) == 1   # frame 39 is nearer than 60
    assert lb.facing_at_press(50, self_x, opp_x, scale, fallback, window=5) == -1   # nothing near: fallback
    assert lb.facing_at_press(80, self_x, opp_x, scale, fallback) == -1
    near = opp_x.copy()
    near[:] = 520.0                    # overlapping fighters: too close to tell
    assert lb.facing_at_press(10, self_x, near, scale, np.zeros(T, np.int8)) == 0


def test_is_airborne():
    kp = np.full((3, 17, 3), np.nan)
    kp[0, [15, 16]] = [[0, 1050, 0.9], [0, 1060, 0.9]]   # feet on the floor
    kp[1, [15, 16]] = [[0, 600, 0.9], [0, 640, 0.9]]     # in the air
    # frame 2: no ankles -> unknown -> treated as grounded
    assert [lb.is_airborne(kp, t, 1080) for t in range(3)] == [False, True, False]
    # Half out of frame: the pose puts the ankles mid-height, but the box reaches the floor.
    assert not lb.is_airborne(kp, 1, 1080, box_bottom=1064)
    assert lb.is_airborne(kp, 1, 1080, box_bottom=700)
    assert lb.is_airborne(kp, 1, 1080, box_bottom=np.nan)


def test_frame_labels_spans_truncation_and_ignore():
    valid = np.ones(100, bool)
    valid[90:95] = False                                   # pause menu
    labels, trunc = lb.frame_labels(
        100,
        press_frames=[10, 30, 35, 60],
        press_class=[1, 2, IGNORE, 3],
        press_total=[13, 20, 0, 50],
        valid=valid,
        other_frames=8,
    )
    assert (labels[:10] == NO_MOVE).all() and (labels[10:23] == 1).all() and (labels[23:30] == NO_MOVE).all()
    assert (labels[30:35] == 2).all()                       # cut short by the press at 35
    assert (labels[35:43] == IGNORE).all() and (labels[43:60] == NO_MOVE).all()
    assert (labels[60:90] == 3).all() and (labels[90:95] == IGNORE).all() and (labels[95:] == 3).all()
    assert trunc.tolist() == [False, True, False, False]
    with pytest.raises(ValueError):
        lb.frame_labels(10, [5, 2], [1, 1], [3, 3], np.ones(10, bool))


def test_no_move_windows():
    labels = np.zeros(200, np.int16)
    labels[50:70] = 1
    labels[150:152] = IGNORE
    w = lb.no_move_windows(labels, window=30, stride=30, margin=6)
    assert w == [(0, 30), (76, 106), (106, 136), (158, 188)]
    for s, e in w:                                          # never near a move
        assert (labels[max(0, s - 6):e + 6] == NO_MOVE).all()
    # The split boundary cuts runs: no window crosses frame 120.
    w = lb.no_move_windows(labels, window=30, stride=30, margin=6, boundary=120)
    assert all(e <= 119 or s >= 120 for s, e in w)


def test_split_boundary_and_coverage():
    assert lb.split_boundary(1000, [100, 200, 300, 400, 500, 600, 700, 800, 900, 950]) == 900
    assert lb.split_boundary(1000, [500]) == 500
    assert lb.split_boundary(1000, []) == 800
    hips = np.r_[np.ones(8, bool), np.zeros(2, bool)]
    assert lb.coverage(hips, 0, 10) == pytest.approx(0.8) and lb.coverage(hips, 5, 5) == 0


def test_params_from_config():
    p = AutolabelParams.from_config({"direction_fallback": {"1": "2"}, "val_fraction": 0.25, "templates": "x"})
    assert p.direction_fallback == {1: 2} and p.val_fraction == 0.25
