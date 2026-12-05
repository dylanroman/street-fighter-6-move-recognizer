"""Stage 4 helpers: read SF6's Training Mode input display by template matching.

The input display is a column of rows at the left of the screen, newest on top. Each
row is one input state: how many frames it was held, a direction icon (N or an
arrow) and the buttons held. Arrows are **screen** directions, not forward/back.

Templates (one BGR image + one mask per icon) and the measured layout come from the
user's own recordings and live in ``data/templates/input_display/`` (``layout.json``,
``<name>.png``, ``<name>_mask.png``). Only the newest row is read: a press is the
first frame on which the newest row shows a button that the row before it didn't.

Matching is a masked mean absolute difference (0-255, lower is better) over a small
search window, so it is robust to the stage behind the icons and a pixel of jitter.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

import cv2
import numpy as np

DIRECTIONS = ("neutral", "up", "down", "left", "right", "up_left", "up_right", "down_left", "down_right")
BUTTONS = ("lp", "mp", "hp", "lk", "mk", "hk")


@dataclass(frozen=True)
class Layout:
    """Pixel positions at ``frame_size`` (measured at 1920x1080)."""

    frame_size: tuple[int, int] = (1920, 1080)
    row0_y: float = 327.0       # centre of the newest row
    row_pitch: float = 45.27
    n_rows: int = 17
    dir_x: float = 144.0        # centre of the direction icon
    btn_x0: float = 185.0       # centre of the first button icon
    btn_pitch: float = 41.0     # unverified: no multi-button row recorded yet

    @classmethod
    def from_json(cls, path: str | Path) -> "Layout":
        d = json.loads(Path(path).read_text())
        return cls(
            frame_size=tuple(d["frame_size"]),
            row0_y=d["rows"]["first_center_y"],
            row_pitch=d["rows"]["pitch_y"],
            n_rows=d["rows"]["count"],
            dir_x=d["direction_icon"]["center_x"],
            btn_x0=d["button_icons"]["first_center_x"],
            btn_pitch=d["button_icons"]["pitch_x"],
        )


@dataclass(frozen=True)
class ReadParams:
    max_error: float = 25.0   # an icon matches when its masked mean abs difference is below this
    search: int = 4           # search +-search px around the expected slot centre ...
    step: int = 2             # ... in steps of this many px
    max_buttons: int = 3      # button slots read per row

    @classmethod
    def from_config(cls, cfg: dict | None) -> "ReadParams":
        cfg = {k: v for k, v in (cfg or {}).items() if k in {f.name for f in fields(cls)}}
        return cls(**cfg)


Template = tuple[np.ndarray, np.ndarray]  # (float32 HxWx3 image, bool HxW mask)


def load_templates(directory: str | Path, names) -> dict[str, Template]:
    """``<name>.png`` + ``<name>_mask.png`` for each name. Raises if one is missing."""
    d = Path(directory)
    out = {}
    for n in names:
        img = cv2.imread(str(d / f"{n}.png"))
        mask = cv2.imread(str(d / f"{n}_mask.png"), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            raise FileNotFoundError(f"missing template {d / n}.png or its _mask.png")
        if img.shape[:2] != mask.shape:
            raise ValueError(f"template {n}: image {img.shape[:2]} and mask {mask.shape} differ")
        out[n] = (img.astype(np.float32), mask > 0)
    return out


def match_slot(frame: np.ndarray, cx: float, cy: float, templates: dict[str, Template],
               params: ReadParams = ReadParams()) -> np.ndarray:
    """Best (lowest) error of each template around (cx, cy), in ``templates`` order.
    Slots that fall partly outside the frame get +inf."""
    errs = np.full(len(templates), np.inf)
    H, W = frame.shape[:2]
    for k, (img, mask) in enumerate(templates.values()):
        h, w = mask.shape
        x0 = int(round(cx - w / 2)) - params.search
        y0 = int(round(cy - h / 2)) - params.search
        x1, y1 = x0 + w + 2 * params.search, y0 + h + 2 * params.search
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            continue
        win = frame[y0:y1, x0:x1].astype(np.float32)
        best = np.inf
        for dy in range(0, 2 * params.search + 1, params.step):
            for dx in range(0, 2 * params.search + 1, params.step):
                diff = np.abs(win[dy:dy + h, dx:dx + w] - img)[mask]
                best = min(best, float(diff.mean()))
        errs[k] = best
    return errs


def read_row(frame: np.ndarray, layout: Layout, directions: dict[str, Template],
             buttons: dict[str, Template], row: int = 0, params: ReadParams = ReadParams()):
    """Read one row. Returns ``(direction or None, direction error, tuple of buttons)``.
    Direction is None when no direction icon matches (display hidden, pause menu)."""
    y = layout.row0_y + row * layout.row_pitch
    e = match_slot(frame, layout.dir_x, y, directions, params)
    k = int(np.argmin(e))
    if not e[k] < params.max_error:
        return None, float(e[k]), ()
    held = []
    names = list(buttons)
    for s in range(params.max_buttons):
        eb = match_slot(frame, layout.btn_x0 + s * layout.btn_pitch, y, buttons, params)
        j = int(np.argmin(eb))
        if not eb[j] < params.max_error:
            break
        held.append(names[j])
    return list(directions)[k], float(e[k]), tuple(held)


def check_frame_size(layout: Layout, width: int, height: int) -> None:
    if (width, height) != tuple(layout.frame_size):
        raise ValueError(
            f"input-display layout was measured at {layout.frame_size[0]}x{layout.frame_size[1]}, "
            f"video is {width}x{height}: record at that resolution or re-measure the layout"
        )


def read_frames(frames, layout: Layout, directions: dict[str, Template], buttons: dict[str, Template],
                params: ReadParams = ReadParams()) -> dict:
    """Read the newest row of every frame of an iterable of BGR frames.

    Returns ``direction (T,) int8`` (index into ``DIRECTIONS``, -1 = unreadable),
    ``dir_error (T,) float32`` and ``buttons (T, 6) bool`` (in ``BUTTONS`` order).
    """
    unknown = (set(directions) - set(DIRECTIONS)) | (set(buttons) - set(BUTTONS))
    if unknown:
        raise ValueError(f"unknown template names: {sorted(unknown)}")
    d_idx, d_err, btn = [], [], []
    for frame in frames:
        name, err, held = read_row(frame, layout, directions, buttons, 0, params)
        d_idx.append(DIRECTIONS.index(name) if name is not None else -1)
        d_err.append(err)
        btn.append([b in held for b in BUTTONS])
    return {
        "direction": np.asarray(d_idx, np.int8),
        "dir_error": np.asarray(d_err, np.float32),
        "buttons": np.asarray(btn, bool).reshape(-1, len(BUTTONS)),
    }


def read_video(path: str | Path, layout: Layout, directions: dict[str, Template],
               buttons: dict[str, Template], params: ReadParams = ReadParams()) -> dict:
    """``read_frames`` over every frame of a video (checks the resolution first).
    A plain function of picklable arguments, so videos can be read in parallel."""
    from .frames import iter_frames, read_video_info

    info = read_video_info(path)
    check_frame_size(layout, info.width, info.height)
    out = read_frames((f for _, f in iter_frames(path)), layout, directions, buttons, params)
    if len(out["direction"]) != info.frame_count:
        raise RuntimeError(f"{path}: read {len(out['direction'])} frames, expected {info.frame_count}")
    return out


def detect_presses(direction: np.ndarray, buttons: np.ndarray) -> dict:
    """Button presses from per-frame newest-row readings.

    A press is a frame whose newest row holds a button that the previous *readable*
    frame's newest row didn't (so a held button that carries over into a new row,
    e.g. when the stick moves, is not a new press). Unreadable frames (direction -1)
    are skipped. Two buttons appearing together are one press with both buttons.

    Returns ``frame (N,) int32``, ``buttons (N, 6) bool`` (the newly pressed buttons)
    and ``direction (N,) int8`` (screen direction of that row).
    """
    direction = np.asarray(direction)
    buttons = np.asarray(buttons, bool).reshape(len(direction), len(BUTTONS))
    frames, new_btn, dirs = [], [], []
    prev = np.zeros(buttons.shape[1], bool)
    for t in np.flatnonzero(direction >= 0):
        new = buttons[t] & ~prev
        if new.any():
            frames.append(t)
            new_btn.append(new)
            dirs.append(direction[t])
        prev = buttons[t]
    return {
        "frame": np.asarray(frames, np.int32),
        "buttons": np.asarray(new_btn, bool).reshape(-1, buttons.shape[1]),
        "direction": np.asarray(dirs, np.int8),
    }
