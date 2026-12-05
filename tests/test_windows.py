"""Skeleton windows for the classifier, on synthetic sequences."""

import numpy as np

from sf6mr import windows as wn
from sf6mr.windows import WindowParams


def test_player_sequence_fills_missing_with_zero_score():
    j = np.random.default_rng(0).normal(size=(5, 2, 17, 3)).astype(np.float32)
    j[..., 2] = 0.8
    j[2, 1, 11] = np.nan          # P2 left hip missing at frame 2
    j[3, 1, 5, 2] = np.nan        # a NaN score
    seq, hips = wn.player_sequence(j, 1)
    assert seq.shape == (5, 17, 3) and seq.dtype == np.float32 and not np.isnan(seq).any()
    assert (seq[2, 11] == 0).all() and seq[3, 5, 2] == 0
    assert hips.tolist() == [True, True, False, True, True]
    assert np.array_equal(seq[0], j[0, 1])


def test_take_window_pads_outside_the_video():
    seq = np.arange(10, dtype=np.float32)[:, None, None] * np.ones((10, 17, 3), np.float32)
    w = wn.take_window(seq, center=1, window=6)            # frames -2 .. 3
    assert w.shape == (6, 17, 3)
    assert w[:, 0, 0].tolist() == [0, 0, 0, 1, 2, 3]
    assert wn.take_window(seq, 9, 6)[:, 0, 0].tolist() == [6, 7, 8, 9, 0, 0]
    hips = np.ones(10, bool)
    assert wn.window_coverage(hips, 1, 6) == 4 / 6 and wn.window_coverage(hips, 5, 6) == 1


def test_clip_centers():
    p = WindowParams(center_step=2, no_move_centers=2)
    assert wn.clip_centers("move", 100, 107, p) == [100, 102, 104, 106]
    assert wn.clip_centers("no_move", 0, 30, p) == [8, 22]
    assert wn.clip_centers("no_move", 0, 30, WindowParams(no_move_centers=1)) == [15]


def test_augment_keeps_missing_joints_and_shape():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(30, 17, 3)).astype(np.float32)
    x[..., 2] = 0.9
    x[:, 3] = 0                   # joint 3 never observed
    y = wn.augment(x, rng, WindowParams(drop_joint=0))
    assert y.shape == x.shape and (y[:, 3] == 0).all()
    assert not np.allclose(y[..., :2], x[..., :2]) and np.allclose(y[..., 2], x[..., 2])
    # Small augmentations: distances stay within the scale range (+ jitter)
    r = np.linalg.norm(y[:, 0, :2], axis=-1) / np.linalg.norm(x[:, 0, :2], axis=-1)
    assert np.median(r) > 0.85 and np.median(r) < 1.15
    z = wn.augment(x, np.random.default_rng(2), WindowParams(drop_joint=1.0))
    assert (z == 0).all()


def test_raw_sequence_without_normalization():
    kp = np.full((3, 2, 17, 3), np.nan, np.float32)
    kp[:, 0, :, :2] = [960, 540]          # P1 at the frame centre
    kp[:, 0, :, 2] = 0.9
    kp[1, 0, 11, 2] = 0.1                 # left hip unreliable at frame 1
    seq, hips = wn.raw_sequence(kp, 0, 1920, 1080)
    assert np.allclose(seq[0, :, :2], 0) and np.allclose(seq[0, :, 2], 0.9)
    assert (seq[1, 11] == 0).all() and hips.tolist() == [True, False, True]
    seq2, hips2 = wn.raw_sequence(kp, 1, 1920, 1080)   # P2 missing everywhere
    assert (seq2 == 0).all() and not hips2.any()
