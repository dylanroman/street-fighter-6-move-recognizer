"""Move lists, numpad notation and press -> move resolution."""

import pytest

from sf6mr.movelist import load_movelist, parse_notation, resolve_move, screen_to_numpad

CSV = """move_id,display_name,input_notation,startup_frames,total_frames
stLP,Standing LP,5LP,4,13
crLP,Crouching LP,2LP,4,13
stHK,Standing HK,5HK,14,34
6HK,6HK,6HK,16,40
64MP,6MP / 4MP,6MP|4MP,7,24
throw,Throw,5LP+LK,5,30
"""


@pytest.fixture
def moves(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text(CSV)
    return load_movelist(p)


def test_parse_notation():
    assert parse_notation("2HK") == ((2, frozenset({"hk"})),)
    assert parse_notation("6MP|4MP") == ((6, frozenset({"mp"})), (4, frozenset({"mp"})))
    assert parse_notation("5LP+LK") == ((5, frozenset({"lp", "lk"})),)
    for bad in ("LP", "5XP", "0LP", "236P"):
        with pytest.raises(ValueError):
            parse_notation(bad)


def test_screen_to_numpad_uses_facing():
    assert screen_to_numpad("right", 1) == 6 and screen_to_numpad("right", -1) == 4
    assert screen_to_numpad("left", 1) == 4 and screen_to_numpad("left", -1) == 6
    assert screen_to_numpad("down_left", 1) == 1 and screen_to_numpad("down_left", -1) == 3
    assert screen_to_numpad("up_right", -1) == 7
    for d, n in (("neutral", 5), ("down", 2), ("up", 8)):
        assert screen_to_numpad(d, 0) == n          # facing doesn't matter
    assert screen_to_numpad("right", 0) is None     # forward or back? unknown


def test_resolve_move(moves):
    get = lambda d, b, fb=None: (m.move_id if (m := resolve_move(d, b, moves, fb)) else None)
    assert get(5, {"lp"}) == "stLP" and get(2, {"lp"}) == "crLP"
    assert get(6, {"hk"}) == "6HK" and get(5, {"hk"}) == "stHK"
    assert get(4, {"mp"}) == get(6, {"mp"}) == "64MP"     # alternative inputs, one move
    assert get(5, {"lp", "lk"}) == "throw"
    assert get(1, {"lp"}) is None                          # down-back: no exact match ...
    assert get(1, {"lp"}, {1: 2}) == "crLP"                # ... unless 1 falls back to 2
    assert get(3, {"lp"}, {1: 2}) is None
    assert get(4, {"hk"}) is None                          # 4HK isn't in the list: not stHK
    assert get(None, {"lp"}) is None
    assert get(5, {"lp", "mp"}) is None


def test_move_to_input_mapping(moves):
    """Required: move -> input, with forward/back turned into screen directions by facing."""
    from sf6mr.movelist import move_inputs, numpad_to_screen

    by_id = {m.move_id: m for m in moves}
    assert move_inputs(by_id["stLP"], 1) == [{"numpad": "5LP", "screen_direction": "neutral", "buttons": "LP"}]
    assert move_inputs(by_id["crLP"], -1)[0]["screen_direction"] == "down"         # 2 doesn't depend on facing
    assert move_inputs(by_id["6HK"], 1)[0]["screen_direction"] == "right"          # forward = right ...
    assert move_inputs(by_id["6HK"], -1)[0]["screen_direction"] == "left"          # ... or left
    assert move_inputs(by_id["6HK"], 0)[0]["screen_direction"] is None             # unknown facing
    alts = move_inputs(by_id["64MP"], -1)
    assert [a["numpad"] for a in alts] == ["6MP", "4MP"] and [a["screen_direction"] for a in alts] == ["left", "right"]
    assert move_inputs(by_id["throw"], 1)[0] == {"numpad": "5LP+LK", "screen_direction": "neutral", "buttons": "LP+LK"}
    # numpad_to_screen inverts screen_to_numpad for every direction and facing
    for d in ("neutral", "up", "down", "left", "right", "up_left", "up_right", "down_left", "down_right"):
        for f in (1, -1):
            assert numpad_to_screen(screen_to_numpad(d, f), f) == d


def test_load_movelist_validates(tmp_path, moves):
    assert [m.move_id for m in moves][:2] == ["stLP", "crLP"] and moves[3].total_frames == 40
    head = "move_id,display_name,input_notation,startup_frames,total_frames\n"
    cases = {
        "dup id": head + "a,A,5LP,4,13\na,B,5MP,5,18\n",
        "dup input": head + "a,A,5LP,4,13\nb,B,5LP,5,18\n",
        "startup > total": head + "a,A,5LP,14,13\n",
        "columns": "move_id,name,input,startup\na,A,5LP,4\n",
    }
    for name, text in cases.items():
        p = tmp_path / f"{name}.csv"
        p.write_text(text)
        with pytest.raises(ValueError):
            load_movelist(p)


def test_project_movelist_loads():
    from sf6mr.config import load_config, resolve_path

    cfg = load_config()
    moves = load_movelist(resolve_path(cfg["movelists"]["chunli"]))
    assert len(moves) == 14 and {m.move_id for m in moves} >= {"stLP", "crHK", "6HK", "64MP"}
