"""Input-display reading and press detection on synthetic frames and icons."""

import json

import cv2
import numpy as np
import pytest

from sf6mr import inputdisplay as idp
from sf6mr.inputdisplay import BUTTONS, DIRECTIONS, Layout, ReadParams

SIZE = 20
LAYOUT = Layout(frame_size=(160, 120), row0_y=20, row_pitch=24, n_rows=4, dir_x=20, btn_x0=46, btn_pitch=24)


def _icon(seed: int) -> np.ndarray:
    """A distinct 20x20 icon: a coloured disc with a random pattern inside."""
    rng = np.random.default_rng(seed)
    img = np.zeros((SIZE, SIZE, 3), np.uint8)
    cv2.circle(img, (SIZE // 2, SIZE // 2), 9, tuple(int(c) for c in rng.integers(60, 255, 3)), -1)
    pattern = rng.integers(0, 2, (5, 5)).astype(bool)
    img[5:15, 5:15][np.kron(pattern, np.ones((2, 2), bool))] = 255
    return img


@pytest.fixture(scope="module")
def templates(tmp_path_factory):
    d = tmp_path_factory.mktemp("templates")
    mask = np.zeros((SIZE, SIZE), np.uint8)
    cv2.circle(mask, (SIZE // 2, SIZE // 2), 9, 255, -1)
    for k, name in enumerate(DIRECTIONS + BUTTONS):
        cv2.imwrite(str(d / f"{name}.png"), _icon(k))
        cv2.imwrite(str(d / f"{name}_mask.png"), mask)
    return idp.load_templates(d, DIRECTIONS), idp.load_templates(d, BUTTONS)


def _frame(direction=None, buttons=(), seed=0, jitter=(0, 0)):
    """Noisy background with the newest row drawn at the layout position (+ jitter)."""
    rng = np.random.default_rng(seed)
    f = rng.integers(90, 160, (120, 160, 3)).astype(np.uint8)
    jx, jy = jitter
    def paste(name, cx, cy):
        k = (DIRECTIONS + BUTTONS).index(name)
        y0, x0 = int(cy - SIZE / 2) + jy, int(cx - SIZE / 2) + jx
        icon = _icon(k)
        m = np.zeros((SIZE, SIZE), bool)
        cv2.circle(m.view(np.uint8), (SIZE // 2, SIZE // 2), 9, 1, -1)
        f[y0:y0 + SIZE, x0:x0 + SIZE][m] = icon[m]
    if direction:
        paste(direction, LAYOUT.dir_x, LAYOUT.row0_y)
    for s, b in enumerate(buttons):
        paste(b, LAYOUT.btn_x0 + s * LAYOUT.btn_pitch, LAYOUT.row0_y)
    return f


def test_read_row_finds_direction_and_buttons(templates):
    dirs, btns = templates
    for k, d in enumerate(DIRECTIONS):
        name, err, held = idp.read_row(_frame(d, seed=k), LAYOUT, dirs, btns)
        assert name == d and err < 5 and held == ()
    name, _, held = idp.read_row(_frame("down_left", ("lp", "lk"), jitter=(2, -2)), LAYOUT, dirs, btns)
    assert name == "down_left" and held == ("lp", "lk")


def test_read_row_unreadable_without_icons(templates):
    dirs, btns = templates
    name, err, held = idp.read_row(_frame(None), LAYOUT, dirs, btns)
    assert name is None and err >= ReadParams().max_error and held == ()


def test_read_frames_and_size_check(templates):
    dirs, btns = templates
    frames = [_frame("neutral"), _frame("neutral", ("mp",)), _frame(None)]
    r = idp.read_frames(frames, LAYOUT, dirs, btns)
    assert r["direction"].tolist() == [0, 0, -1]
    assert r["buttons"][1].tolist() == [b == "mp" for b in BUTTONS] and not r["buttons"][0].any()
    idp.check_frame_size(LAYOUT, 160, 120)
    with pytest.raises(ValueError, match="160x120"):
        idp.check_frame_size(LAYOUT, 1280, 720)


def _seq(rows):
    """rows: list of (direction name or None, buttons tuple) per frame."""
    d = np.array([DIRECTIONS.index(r[0]) if r[0] else -1 for r in rows], np.int8)
    b = np.array([[x in r[1] for x in BUTTONS] for r in rows], bool)
    return d, b


def test_detect_presses():
    rows = [
        ("neutral", ()),
        ("neutral", ("lp",)), ("neutral", ("lp",)),   # press LP at 1 (held 2 frames)
        ("right", ("lp",)),                           # stick moves, LP still held: no new press
        ("neutral", ()),
        (None, ()), (None, ()),                       # pause menu
        ("neutral", ()),
        ("down_left", ("hk",)),                       # press HK at 8
        ("down_left", ()),
        ("neutral", ("lp", "lk")),                    # two buttons together at 10
        ("neutral", ("lp", "lk", "mp")),              # MP added while holding: press of MP only at 11
    ]
    p = idp.detect_presses(*_seq(rows))
    assert p["frame"].tolist() == [1, 8, 10, 11]
    pressed = [tuple(np.array(BUTTONS)[b]) for b in p["buttons"]]
    assert pressed == [("lp",), ("hk",), ("lp", "lk"), ("mp",)]
    assert [DIRECTIONS[i] for i in p["direction"]] == ["neutral", "down_left", "neutral", "neutral"]


def test_unreadable_frames_dont_create_presses():
    # A button held across a pause menu isn't pressed again when the display comes back.
    p = idp.detect_presses(*_seq([("neutral", ("lp",)), (None, ()), ("neutral", ("lp",))]))
    assert p["frame"].tolist() == [0]
    assert idp.detect_presses(*_seq([])) ["frame"].shape == (0,)


def test_layout_from_json(tmp_path):
    p = tmp_path / "layout.json"
    p.write_text(json.dumps({
        "frame_size": [1920, 1080], "rows": {"first_center_y": 327.0, "pitch_y": 45.27, "count": 17},
        "direction_icon": {"center_x": 144, "size": 44},
        "button_icons": {"first_center_x": 185, "pitch_x": 41, "size": 44},
    }))
    assert Layout.from_json(p) == Layout()


def test_missing_template(tmp_path):
    with pytest.raises(FileNotFoundError):
        idp.load_templates(tmp_path, ["neutral"])
