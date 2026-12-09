"""ADR-154/155: vòng lặp chạy lâu (tunnel khựng không kết thúc vòng lặp, huỷ goal kẹt) + goto giọng nói."""
import time
from pathlib import Path

from test_delivery_loop_ui import _close, _finish, _loop_setup, _window

ROOT = Path(__file__).resolve().parents[1]


def _start(w, tmp_path, monkeypatch, sent, rounds=1):
    _loop_setup(w, tmp_path, monkeypatch, sent)
    w.delivery_loop_count.setValue(rounds)
    w.start_delivery_loop()
    assert w.motion_test_active


def test_link_stall_pauses_and_resends_same_goal(tmp_path, monkeypatch):
    app, node, w = _window(tmp_path, monkeypatch)
    try:
        sent = []
        _start(w, tmp_path, monkeypatch, sent)
        w.motion_test_current["min_clearance"] = 1.2       # không có vật cản gần
        w.motion_test_safety_prev = False
        w.latest_stm_safety_stop = True                     # deadman Pi (ADR-153)
        w._motion_sample_live()
        assert w.motion_test_active and w.motion_test_current["link_pause_since"] is not None
        w._motion_on_nav_finished(6)                        # Nav2 bỏ goal trong lúc mất liên lạc
        assert w.motion_test_active and not w.motion_test_results     # không tính lần thử
        assert w.motion_test_current["resend_pending"]
        w.latest_stm_safety_stop = False                    # liên lạc hồi
        w._motion_sample_live()
        w._motion_sample_live()
        labels = [s for s in sent if s.startswith("Test")]
        assert labels == ["Test A 1", "Test A 1"]           # gửi lại đúng goal A
        _finish(w)
        r = w.motion_test_results[0]
        assert r.success and r.link_pauses == 1 and r.source == "loop"
    finally:
        _close(app, node, w)


def test_real_obstacle_still_stops_loop(tmp_path, monkeypatch):
    app, node, w = _window(tmp_path, monkeypatch)
    try:
        sent = []
        _start(w, tmp_path, monkeypatch, sent)
        w.motion_test_current["min_clearance"] = 0.2
        w.motion_test_safety_prev = False
        w.latest_stm_safety_stop = True
        w._motion_sample_live()
        assert not w.motion_test_active and w.motion_test_results[0].collision
    finally:
        _close(app, node, w)


def test_link_wait_timeout_counts_as_failed_attempt(tmp_path, monkeypatch):
    import mecanum_robot.dashboard as dash
    app, node, w = _window(tmp_path, monkeypatch)
    try:
        sent = []
        _start(w, tmp_path, monkeypatch, sent)
        w.motion_test_current["min_clearance"] = 1.0
        w.motion_test_safety_prev = False
        w.latest_stm_safety_stop = True
        w._motion_sample_live()
        w.motion_test_current["link_pause_since"] -= dash.MOTION_LINK_WAIT_S + 1
        w._motion_sample_live()
        assert w.motion_test_active and len(w.motion_test_results) == 1
        assert not w.motion_test_results[0].success and "CANCEL" in sent
        assert "thử lại A" in w.delivery_loop_status.text()
    finally:
        _close(app, node, w)


def test_stuck_goal_cancelled_after_no_progress(tmp_path, monkeypatch):
    import mecanum_robot.dashboard as dash
    app, node, w = _window(tmp_path, monkeypatch)
    try:
        sent = []
        _start(w, tmp_path, monkeypatch, sent)
        w.update_navigation({"status": "feedback", "x": 0, "y": 0, "distance_remaining": 1.0})
        w.update_navigation({"status": "feedback", "x": 0, "y": 0, "distance_remaining": 0.97})
        w.motion_test_current["best_remaining_at"] -= dash.MOTION_NO_PROGRESS_S + 1
        w._motion_sample_live()
        assert "CANCEL" in sent and len(w.motion_test_results) == 1
        assert not w.motion_test_results[0].success and w.motion_test_active     # đi vào nhánh thử lại
    finally:
        _close(app, node, w)


def test_stale_pose_waits_instead_of_stopping(tmp_path, monkeypatch):
    import mecanum_robot.dashboard as dash
    app, node, w = _window(tmp_path, monkeypatch)
    try:
        sent = []
        _start(w, tmp_path, monkeypatch, sent, rounds=2)
        sent.clear()
        monkeypatch.setattr(w, "_has_fresh_map_pose", lambda: False)
        _finish(w)                                          # A xong; pose cũ ⇒ chưa gửi B
        assert w.motion_test_active and not sent and "chờ pose AMCL" in w.delivery_loop_status.text()
        w.motion_pose_wait_since = time.monotonic() - dash.MOTION_POSE_WAIT_S - 1
        w._motion_start_next()
        assert not w.motion_test_active
    finally:
        _close(app, node, w)


def test_voice_goto_runs_points_in_order_and_keeps_loop_results(tmp_path, monkeypatch):
    app, node, w = _window(tmp_path, monkeypatch)
    try:
        sent, said = [], []
        _start(w, tmp_path, monkeypatch, sent)
        for _ in range(3):
            _finish(w)                                      # vòng lặp xong A, B, C
        assert len(w.motion_test_results) == 3
        monkeypatch.setattr(w.ros, "announce_ai", lambda say, status="done", **k: said.append((status, say)))
        w.on_ai_action({"type": "goto", "label": "C", "labels": ["C", "A"]})
        assert w.motion_test_active and w.motion_test_source == "voice"
        _finish(w)
        _finish(w)
        assert not w.motion_test_active
        voice = [r for r in w.motion_test_results if r.source == "voice"]
        assert [r.point_label for r in voice] == ["C", "A"] and len(w.motion_test_results) == 5
        assert ("done", "Đã tới C.") in said and ("done", "Đã tới đủ 2 điểm.") in said
    finally:
        _close(app, node, w)


def test_voice_goto_unknown_label_or_nav_off_is_spoken(tmp_path, monkeypatch):
    app, node, w = _window(tmp_path, monkeypatch)
    try:
        sent, said = [], []
        _loop_setup(w, tmp_path, monkeypatch, sent)
        monkeypatch.setattr(w.ros, "announce_ai", lambda say, status="done", **k: said.append((status, say)))
        w.on_ai_action({"type": "goto", "label": "Z"})
        assert said and said[-1][0] == "refused" and "Z" in said[-1][1]
        monkeypatch.setattr(w, "_launch_alive", lambda role: False)
        w.on_ai_action({"type": "goto", "label": "A"})
        assert "Nav2 chưa chạy" in said[-1][1] and not w.motion_test_active
    finally:
        _close(app, node, w)


def test_near_goal_jitter_and_cpu_config():
    nav2 = (ROOT / "config" / "nav2_params.yaml").read_text(encoding="utf-8")
    robot = (ROOT / "config" / "robot.yaml").read_text(encoding="utf-8")
    assert "controller_frequency: 10.0" in nav2 and "model_dt: 0.1" in nav2
    assert "deadband_velocity:\n    - 0.012\n    - 0.012\n    - 0.04" in nav2
    assert "nav_tiny_cmd_xy_mps: 0.012" in robot and "nav_tiny_cmd_wz_radps: 0.04" in robot
    src = (ROOT / "mecanum_robot" / "laptop_controller.py").read_text(encoding="utf-8")
    assert "nav_pwm_active == 1\n" in src and "or nav_pwm_active != 1" not in src


def test_voice_metrics_by_source():
    from mecanum_robot.motion_test import TestResult
    from mecanum_robot.report_metrics import (CommandRecord, arrivals_by_label, clean_success_rate,
                                              summary_rows, voice_command_rates)
    rows = [TestResult("A", 1, True, source="voice"), TestResult("A", 2, True, collision=True, source="voice"),
            TestResult("B", 1, False, source="voice"), TestResult("A", 1, True)]
    assert arrivals_by_label(rows, "voice") == [("A", 2, 2, 1), ("B", 1, 0, 0)]
    assert clean_success_rate(rows, "voice") == (1, 3, 100.0 / 3)
    assert clean_success_rate(rows)[:2] == (2, 4)
    cmds = [CommandRecord("robot đi đến A", "goto", "ok", 0.1, source="voice", executed=True),
            CommandRecord("robot hát đi", "invalid", "", 0.1, source="voice"), CommandRecord("tiến", "move", "", 0.1)]
    v = voice_command_rates(cmds)
    assert v["n"] == 2 and v["understood"] == 1 and v["goto"] == 1 and v["executed"] == 1
    assert "dashboard" not in str(v)
    assert callable(summary_rows)
