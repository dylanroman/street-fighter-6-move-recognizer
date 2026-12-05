"""Phase 5 helpers: skeleton windows for the move classifier (model-free).

The classifier looks at ``window`` frames of the player's normalized skeleton
(stage 3, ``normalized.npz``) centred on one frame and predicts **that frame's
label**. Sliding the window over a video gives one prediction per frame, which
``sf6mr.events`` merges into move events. A move labels the frames
``[press, press + total_frames)`` (stage 4), so a predicted event starts at the
frame the button was pressed.

Model input per window: ``(window, 17, 3)`` with channels x, y (torso lengths,
x = forward, y = up, hip midpoint at 0) and the RTMPose score (0 for interpolated
joints). Missing joints become 0 with score 0 here, in the model input only; the
stored stage files keep NaN.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

L_HIP, R_HIP = 11, 12


@dataclass(frozen=True)
class WindowParams:
    window: int = 30            # frames per window (centred on the labelled frame)
    center_step: int = 2        # training: one window centred every 2 frames of a move
    no_move_centers: int = 2    # training: windows per no_move clip
    min_coverage: float = 0.6   # a window needs the player's hips in this share of its frames
    # augmentation (training only)
    scale: float = 0.1          # uniform scale in [1 - scale, 1 + scale]
    rotate_deg: float = 8.0     # rotation in [-rotate_deg, rotate_deg]
    jitter: float = 0.02        # Gaussian noise (torso lengths) on observed joints
    drop_joint: float = 0.05    # chance per joint per window of being dropped (score 0, x = y = 0)

    @classmethod
    def from_config(cls, cfg: dict | None) -> "WindowParams":
        cfg = cfg or {}
        return cls(**{k: v for k, v in cfg.items() if k in {f.name for f in fields(cls)}})


def player_sequence(joints: np.ndarray, player: int) -> tuple[np.ndarray, np.ndarray]:
    """``joints (T, 2, 17, 3)`` -> model-ready ``(T, 17, 3)`` float32 for one player
    (NaN -> 0, score 0) and ``hips (T,)`` bool: both hip joints known."""
    seq = np.array(joints[:, player], np.float32, copy=True)
    hips = ~np.isnan(seq[:, [L_HIP, R_HIP], 0]).any(axis=1)
    missing = np.isnan(seq[..., 0]) | np.isnan(seq[..., 1])
    seq[missing] = 0.0
    seq[..., 2] = np.nan_to_num(seq[..., 2], nan=0.0)
    return seq, hips


def raw_sequence(keypoints: np.ndarray, player: int, width: int, height: int,
                 min_score: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Ablation input without stage-3 normalization: the player's pixel keypoints
    (stage 2, ``keypoints (T, 2, 17, 3)``) centred on the frame centre and divided by
    the frame height (y down, no hip-centring, no mirroring, no gap filling).
    Joints below ``min_score`` count as missing, as in stage 3."""
    kp = np.array(keypoints[:, player], np.float32, copy=True)
    missing = ~(kp[..., 2] >= min_score)
    kp[..., 0] = (kp[..., 0] - width / 2) / height
    kp[..., 1] = (kp[..., 1] - height / 2) / height
    kp[missing] = 0.0
    hips = ~missing[:, [L_HIP, R_HIP]].any(axis=1)
    return kp, hips


def window_bounds(center: int, window: int) -> tuple[int, int]:
    s = int(center) - window // 2
    return s, s + window


def take_window(seq: np.ndarray, center: int, window: int) -> np.ndarray:
    """Frames ``[center - window//2, center - window//2 + window)``; frames outside the
    video are zeros (= no skeleton)."""
    T = len(seq)
    s, e = window_bounds(center, window)
    out = np.zeros((window,) + seq.shape[1:], seq.dtype)
    a, b = max(s, 0), min(e, T)
    if b > a:
        out[a - s:b - s] = seq[a:b]
    return out


def window_coverage(hips: np.ndarray, center: int, window: int) -> float:
    s, e = window_bounds(center, window)
    a, b = max(s, 0), min(e, len(hips))
    return float(hips[a:b].sum()) / window if b > a else 0.0


def clip_centers(kind: str, start: int, end: int, params: WindowParams = WindowParams()) -> list[int]:
    """Training window centres for a clip: every ``center_step`` frames of a move's
    span; ``no_move_centers`` centres spread over the middle half of a no_move window."""
    if kind == "move":
        return list(range(int(start), int(end), params.center_step))
    if params.no_move_centers == 1:
        return [(int(start) + int(end)) // 2]
    q = (int(end) - int(start)) / 4
    return sorted({int(round(c)) for c in np.linspace(start + q, end - q, params.no_move_centers)})


def sliding_batches(seq: np.ndarray, hips: np.ndarray, window: int, batch_size: int = 256,
                    min_coverage: float = 0.6, centers=None):
    """Yield ``(centers (n,), windows (n, window, 17, 3))`` for inference: one window
    centred on every frame (or on ``centers``), skipping windows whose hip coverage is
    below ``min_coverage`` (those frames get no prediction)."""
    centers = np.arange(len(seq)) if centers is None else np.asarray(centers)
    keep = [c for c in centers if window_coverage(hips, c, window) >= min_coverage]
    for i in range(0, len(keep), batch_size):
        cs = np.asarray(keep[i:i + batch_size])
        yield cs, np.stack([take_window(seq, c, window) for c in cs])


def augment(x: np.ndarray, rng: np.random.Generator, params: WindowParams = WindowParams()) -> np.ndarray:
    """Random scale, rotation, joint jitter and joint dropout for one window
    ``(window, 17, 3)``. Unobserved joints (score 0) stay at 0. No mirroring: every
    skeleton already faces +x, and flipping would turn forward into back."""
    out = x.copy()
    obs = out[..., 2] > 0
    a = np.deg2rad(rng.uniform(-params.rotate_deg, params.rotate_deg))
    s = rng.uniform(1 - params.scale, 1 + params.scale)
    rot = s * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    xy = out[..., :2] @ rot.T
    xy += rng.normal(0, params.jitter, xy.shape).astype(np.float32)
    out[..., :2] = np.where(obs[..., None], xy, 0.0)
    if params.drop_joint > 0:
        drop = rng.random(out.shape[1]) < params.drop_joint
        out[:, drop] = 0.0
    return out
