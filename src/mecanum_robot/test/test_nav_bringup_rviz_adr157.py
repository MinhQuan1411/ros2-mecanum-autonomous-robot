"""ADR-157: --lite/--nav-ai không tự mở RViz; Nav2 bringup kẹt được phát hiện sau 20 s; transition 4 s."""
from pathlib import Path

from mecanum_robot.dashboard import (LIFECYCLE_TRANSITION_TIMEOUT_S, NAV_BRINGUP_STALL_S,
                                     nav_bringup_stalled)

PKG = Path(__file__).resolve().parents[1]
ROOT = PKG.parents[1]

STUCK = ("active", "unconfigured", "unconfigured", "unconfigured",
         "unconfigured", "unconfigured", "unconfigured", "unconfigured")


def test_stall_detected_only_after_unchanged_window():
    hist = [(20.0, STUCK), (25.0, STUCK), (30.0, STUCK)]
    assert not nav_bringup_stalled(hist, 30.0)
    hist += [(35.0, STUCK), (40.0, STUCK)]
    assert nav_bringup_stalled(hist, 40.0)


def test_progress_resets_stall_timer():
    moving = ("active", "active") + STUCK[2:]
    hist = [(20.0, STUCK), (30.0, STUCK), (38.0, moving), (40.0, moving)]
    assert not nav_bringup_stalled(hist, 40.0)


def test_all_active_is_never_stalled():
    ok = ("active",) * 8
    assert not nav_bringup_stalled([(0.0, ok), (60.0, ok)], 60.0)
    assert not nav_bringup_stalled([], 60.0)


def test_timing_constants():
    assert NAV_BRINGUP_STALL_S == 20.0
    assert LIFECYCLE_TRANSITION_TIMEOUT_S == 4.0


def test_desktop_launch_has_rviz_switch():
    src = (PKG / "launch" / "desktop.launch.py").read_text(encoding="utf-8")
    assert 'DeclareLaunchArgument("rviz"' in src
    assert 'condition=IfCondition(LaunchConfiguration("rviz"))' in src
    assert (PKG / "launch" / "rviz_manager.launch.py").is_file()


def test_lite_modes_disable_rviz_autostart():
    sh = (ROOT / "run_robot.sh").read_text(encoding="utf-8")
    assert 'export MECANUM_NO_RVIZ="${MECANUM_NO_RVIZ:-1}"' in sh
    app = (PKG / "mecanum_robot" / "app.py").read_text(encoding="utf-8")
    assert 'rviz_args = " rviz:=false"' in app and "{rviz_args}" in app


def test_dashboard_button_opens_rviz_manager():
    src = (PKG / "mecanum_robot" / "dashboard.py").read_text(encoding="utf-8")
    assert '"rviz_manager.launch.py"' in src and "Mở RViz 2D" in src
