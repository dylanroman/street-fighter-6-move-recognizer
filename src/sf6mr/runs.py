"""Per-video stage outputs in ``data/runs/<video_stem>/``: paths, save and load.

File contracts (frame index = 0-based source frame, never skipped):

frames.json
    path (of the video), fps, width, height, frame_count (counted by decoding),
    hud_mask {enabled, regions (fractions), regions_px}.

detections.npz
    Raw person detections, one row per box (ragged over frames):
      det_frame  (N,)      int32    frame index of each box
      det_boxes  (N, 5)    float32  x0, y0, x1, y1, score (pixels)
      det_hist   (N, 144)  float16  sf6mr.track.color_hist of each box
    The chosen fighters:
      fighters   (T, 2, 5) float32  x0, y0, x1, y1, score for P1, P2; NaN when missing
      det_index  (T, 2)    int32    row in det_* used for each player, -1 when missing
      tracker    ()        str      JSON of the TrackerParams used

keypoints.npz
      keypoints  (T, 2, 17, 3) float32  x, y (pixels), score per COCO-17 joint;
                                        NaN when that player is missing in that frame.
    Scores are RTMPose SimCC confidences: higher is better, but they are not
    probabilities and can exceed 1.

normalized.npz  (sf6mr.normalize.normalize_sequence)
      joints    (T, 2, 17, 3) float32  x forward, y up, in torso lengths from the hip
                                       midpoint; channel 2 = RTMPose score (0 for
                                       interpolated joints). Left-facing fighters are
                                       mirrored with left/right joints swapped, so every
                                       skeleton faces +x. NaN where unavailable.
      observed  (T, 2, 17)    bool     joint came from RTMPose (not interpolated)
      center    (T, 2, 2)     float32  hip midpoint in pixels
      scale     (T, 2)        float32  torso length in pixels (rolling median)
      facing    (T, 2)        int8     +1 facing right on screen, -1 left, 0 unknown
      grounded  (T, 2)        bool     lowest ankle on the ground line
      lr_fixes  (2,)          int      left/right limb swaps undone per player
      params    ()            str      JSON of the NormalizeParams used

inputs.npz  (sf6mr.inputdisplay.read_frames; training recordings with the input display)
      direction  (T,)    int8     newest input row's screen direction, index into
                                  inputdisplay.DIRECTIONS; -1 = display unreadable
      dir_error  (T,)    float32  template error of that direction icon
      buttons    (T, 6)  bool     buttons on the newest row (inputdisplay.BUTTONS order)
      meta       ()      str      JSON: templates directory, read params

labels.npz  (stage 4, sf6mr.labels)
      labels          (T,)     int16  0 = no_move, 1..K = classes[k], -1 = ignore
      classes         ()       str    JSON list: ["no_move", move_id, ...] (move-list order)
      player          ()       int8   tracked fighter (0 = P1, 1 = P2) the inputs belong to
      split_boundary  ()       int32  first validation frame (train before it)
      press_frame     (N,)     int32  one row per button press
      press_buttons   (N, 6)   bool   newly pressed buttons
      press_direction (N,)     int8   screen direction (index into DIRECTIONS)
      press_facing    (N,)     int8   +1 right, -1 left, 0 unknown
      press_digit     (N,)     int8   numpad digit relative to the player, 0 = unknown
      press_airborne  (N,)     bool   ankles above the ground line (jump-in)
      press_class     (N,)     int16  class index, -1 = not in the move list (ignored)
      press_truncated (N,)     bool   span cut short by the next press
      params          ()       str    JSON of the AutolabelParams used

<datasets_dir>/<character>/clips.csv  (stage 4, all videos)
    video, kind (move | no_move), label, class_index, press_frame (-1 for no_move),
    start, end (frame range [start, end) in that video), total_frames, truncated,
    coverage (share of frames with the player's hips), split (train | val | test).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .config import resolve_path


def run_dir(cfg: dict, video: str | Path, create: bool = True) -> Path:
    d = resolve_path(cfg.get("runs_dir", "data/runs")) / Path(video).stem
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- frames.json

def save_frames_json(path: Path, info: dict) -> None:
    Path(path).write_text(json.dumps(info, indent=2) + "\n")


def load_frames_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------- detections.npz

def save_detections(
    path: Path,
    det_frame: np.ndarray,
    det_boxes: np.ndarray,
    det_hist: np.ndarray,
    fighters: np.ndarray,
    det_index: np.ndarray,
    tracker_params=None,
) -> None:
    np.savez_compressed(
        path,
        det_frame=np.asarray(det_frame, np.int32),
        det_boxes=np.asarray(det_boxes, np.float32).reshape(-1, 5),
        det_hist=np.asarray(det_hist, np.float16).reshape(len(det_frame), -1),
        fighters=np.asarray(fighters, np.float32),
        det_index=np.asarray(det_index, np.int32),
        tracker=np.array(json.dumps(asdict(tracker_params) if tracker_params is not None else {})),
    )


def load_detections(path: Path) -> dict:
    with np.load(path) as z:
        out = {k: z[k] for k in z.files}
    out["tracker"] = json.loads(str(out["tracker"]))
    return out


def split_by_frame(det_frame: np.ndarray, values: np.ndarray, n_frames: int) -> list[np.ndarray]:
    """Turn flat per-box rows into one array per frame (frames with no boxes get an empty array)."""
    det_frame = np.asarray(det_frame)
    order = np.argsort(det_frame, kind="stable")
    counts = np.bincount(det_frame, minlength=n_frames)[:n_frames]
    return np.split(np.asarray(values)[order], np.cumsum(counts)[:-1])


def to_flat_index(det_frame: np.ndarray, per_frame_index: np.ndarray) -> np.ndarray:
    """Convert (T, 2) row positions *within each frame* (what assign_fighters returns
    for ``split_by_frame`` input) to rows of the flat ``det_*`` arrays. -1 stays -1.
    ``det_frame`` must be sorted, as the detection loop writes it."""
    det_frame = np.asarray(det_frame)
    if np.any(np.diff(det_frame) < 0):
        raise ValueError("det_frame must be sorted by frame")
    starts = np.searchsorted(det_frame, np.arange(per_frame_index.shape[0]))
    return np.where(per_frame_index >= 0, per_frame_index + starts[:, None], -1).astype(np.int32)


# ---------------------------------------------------------------- keypoints.npz

def save_keypoints(path: Path, keypoints: np.ndarray) -> None:
    kp = np.asarray(keypoints, np.float32)
    if kp.ndim != 4 or kp.shape[1:] != (2, 17, 3):
        raise ValueError(f"keypoints must be (T, 2, 17, 3), got {kp.shape}")
    np.savez_compressed(path, keypoints=kp)


def load_keypoints(path: Path) -> np.ndarray:
    with np.load(path) as z:
        return z["keypoints"]


# ---------------------------------------------------------------- normalized.npz

def save_normalized(path: Path, result: dict, params) -> None:
    np.savez_compressed(path, **result, params=np.array(json.dumps(asdict(params))))


def load_normalized(path: Path) -> dict:
    with np.load(path) as z:
        out = {k: z[k] for k in z.files}
    out["params"] = json.loads(str(out["params"]))
    return out


# ---------------------------------------------------------------- inputs.npz / labels.npz

def save_inputs(path: Path, reading: dict, meta: dict) -> None:
    np.savez_compressed(
        path,
        direction=np.asarray(reading["direction"], np.int8),
        dir_error=np.asarray(reading["dir_error"], np.float32),
        buttons=np.asarray(reading["buttons"], bool),
        meta=np.array(json.dumps(meta)),
    )


def load_inputs(path: Path) -> dict:
    with np.load(path) as z:
        out = {k: z[k] for k in z.files}
    out["meta"] = json.loads(str(out["meta"]))
    return out


_LABEL_DTYPES = {
    "labels": np.int16, "player": np.int8, "split_boundary": np.int32,
    "press_frame": np.int32, "press_buttons": bool, "press_direction": np.int8,
    "press_facing": np.int8, "press_digit": np.int8, "press_airborne": bool,
    "press_class": np.int16, "press_truncated": bool,
}


def save_labels(path: Path, result: dict, classes: list[str], params) -> None:
    missing = set(_LABEL_DTYPES) - set(result)
    if missing:
        raise ValueError(f"labels result is missing {sorted(missing)}")
    n = len(result["press_frame"])
    for k in _LABEL_DTYPES:
        if k.startswith("press_") and len(result[k]) != n:
            raise ValueError(f"{k} has {len(result[k])} rows, press_frame has {n}")
    arrays = {k: np.asarray(result[k], dt) for k, dt in _LABEL_DTYPES.items()}
    np.savez_compressed(path, **arrays, classes=np.array(json.dumps(list(classes))),
                        params=np.array(json.dumps(asdict(params))))


def load_labels(path: Path) -> dict:
    with np.load(path) as z:
        out = {k: z[k] for k in z.files}
    out["classes"] = json.loads(str(out["classes"]))
    out["params"] = json.loads(str(out["params"]))
    out["player"] = int(out["player"])
    out["split_boundary"] = int(out["split_boundary"])
    return out
