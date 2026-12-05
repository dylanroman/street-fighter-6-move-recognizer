from sf6mr.config import apply_overrides, load_config


def test_default_config_loads():
    cfg = load_config()
    assert cfg["video"]["fps"] == 60
    assert cfg["characters"] == ["chunli"]


def test_movelists_exist_and_have_the_required_columns():
    import csv

    from sf6mr.config import resolve_path

    cfg = load_config()
    for ch in cfg["characters"]:
        with open(resolve_path(cfg["movelists"][ch]), newline="") as f:
            rows = list(csv.DictReader(f))
        assert rows and list(rows[0]) == ["move_id", "display_name", "input_notation", "startup_frames", "total_frames"]
        ids = [r["move_id"] for r in rows]
        assert len(ids) == len(set(ids))
        for r in rows:
            assert 0 < int(r["startup_frames"]) <= int(r["total_frames"]), r


def test_overrides_parse_types_and_create_keys():
    cfg = {"device": "cpu", "video": {"fps": 60}}
    out = apply_overrides(cfg, ["device=mps", "video.fps=60", "hud_mask.enabled=true", "x.y=[1, 2]"])
    assert out["device"] == "mps"
    assert out["hud_mask"]["enabled"] is True
    assert out["x"]["y"] == [1, 2]
    assert cfg["device"] == "cpu"  # original untouched


def test_model_configs_resolve():
    """The repo's model configs inherit from the installed mmdet/mmpose packages."""
    from mmengine.config import Config

    from sf6mr.config import resolve_path

    cfg = load_config()
    det = Config.fromfile(resolve_path(cfg["detection"]["config"]))
    assert det.model.type == "RTMDet" and det.model.bbox_head.num_classes == 1
    assert det.model.backbone.init_cfg is None  # nothing downloaded at build time
    pose = Config.fromfile(resolve_path(cfg["pose"]["config"]))
    assert pose.model.head.out_channels == 17 and pose.codec.input_size == (192, 256)
    assert pose.model.backbone.init_cfg is None
    gcn = Config.fromfile(resolve_path(cfg["classifier"]["config"]))
    assert gcn.model.backbone.data_bn_type == "none"  # its gradient is wrong on MPS (torch 2.1.2)
    assert gcn.model.backbone.graph_cfg.layout == "coco" and gcn.model.cls_head.in_channels == 256


def test_resolve_device():
    import pytest

    from sf6mr.config import resolve_device

    assert resolve_device("cpu") == "cpu" and resolve_device("CUDA:1") == "cuda:1" and resolve_device("mps") == "mps"
    assert resolve_device("auto") in ("cuda", "mps", "cpu") and resolve_device(None) in ("cuda", "mps", "cpu")
    with pytest.raises(ValueError):
        resolve_device("gpu")
    assert load_config()["device"] == "auto"
