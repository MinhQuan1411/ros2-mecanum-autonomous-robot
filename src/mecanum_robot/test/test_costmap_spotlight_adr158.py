"""ADR-158: global costmap pha nhạt, ô 6 × 6 m quanh robot giữ màu đậm và đi theo robot."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mecanum_robot.costmap_visualizer import fade_rgb, spotlight_marker, spotlight_window

PKG = Path(__file__).resolve().parents[1]


def _info(w=800, h=800, res=0.0125, ox=-5.0, oy=-5.0):
    return SimpleNamespace(width=w, height=h, resolution=res,
                           origin=SimpleNamespace(position=SimpleNamespace(x=ox, y=oy)))


def test_fade_blends_toward_background():
    rgb = np.zeros((2, 2, 3), np.uint8)
    assert fade_rgb(rgb, 0.5)[0, 0].tolist() == [116, 116, 116]
    assert fade_rgb(rgb, 0.0) is rgb


def test_window_is_view_size_inside_map():
    r0, r1, c0, c1 = spotlight_window((0.0, 0.0), 6.0, _info())
    assert abs((c1 - c0) * 0.0125 - 6.0) < 0.03 and abs((r1 - r0) * 0.0125 - 6.0) < 0.03


def test_window_clipped_at_map_edge():
    r0, r1, c0, c1 = spotlight_window((4.8, -4.8), 6.0, _info())
    assert c1 == 800 and r0 == 0 and (c1 - c0) < 480


def test_small_moves_reuse_window():
    info = _info()
    a = spotlight_window((1.0, 1.0), 6.0, info)
    assert spotlight_window((1.1, 1.05), 6.0, info) == a
    assert spotlight_window((1.3, 1.0), 6.0, info) != a


def test_outside_map_gives_none():
    assert spotlight_window((50.0, 50.0), 6.0, _info()) is None


def test_spotlight_marker_placed_at_window_corner(tmp_path, monkeypatch):
    import mecanum_robot.costmap_visualizer as cv
    monkeypatch.setattr(cv, "write_textured_quad", lambda rgb, w, h, **k: tmp_path / "spot.dae")
    info = _info(w=40, h=40)
    rgb = np.zeros((160, 160, 3), np.uint8)
    m = spotlight_marker(rgb, info, (8, 24, 4, 20))
    assert m.ns == "local_spotlight" and m.header.frame_id == "map"
    assert abs(m.pose.position.x - (-5.0 + 4 * 0.0125)) < 1e-9
    assert abs(m.pose.position.y - (-5.0 + 8 * 0.0125)) < 1e-9


def test_node_wires_fade_and_spotlight():
    src = (PKG / "mecanum_robot" / "costmap_visualizer.py").read_text(encoding="utf-8")
    assert 'declare_parameter("spotlight", True)' in src
    assert "fade_rgb(rgb, self.far_fade)" in src
    assert "self.create_timer(0.5, self.update_spotlight)" in src


def test_spotlight_shrinks_on_small_map():
    from mecanum_robot.costmap_visualizer import spotlight_size_m
    small = _info(w=340, h=344)                 # bản đồ người dùng ~4.3 m
    assert abs(spotlight_size_m(6.0, small) - 0.5 * 340 * 0.0125) < 1e-6
    assert spotlight_size_m(6.0, _info(w=2000, h=2000)) == 6.0
