"""ADR-160: câu hỏi trạng thái (pin/tốc độ/điểm đến/Nav2/kết nối) trả lời từ dữ liệu thật, không gọi LLM."""
import re
import time
from types import SimpleNamespace

import pytest

from mecanum_ai.ai_assistant_node import AiAssistantNode
from mecanum_ai.ai_intent import is_robot_related, parse_status_question


@pytest.mark.parametrize("text,kind", [
    ("robot ơi pin còn bao nhiêu", "battery"),
    ("robot đang đi nhanh bao nhiêu?", "speed"),
    ("robot ơi, tốc độ hiện tại bao nhiêu?", "speed"),
    ("robot đang đi tới điểm nào", "destination"),
    ("robot ơi còn bao xa nữa", "destination"),
    ("Nav2 sẵn sàng chưa", "nav2"),
    ("LiDAR có kết nối không", "sensors"),
    ("robot ơi esp32 có hoạt động không", "sensors"),
])
def test_status_questions_are_recognised(text, kind):
    assert parse_status_question(text) == kind
    assert is_robot_related(text)


@pytest.mark.parametrize("text", ["giảm tốc độ", "đi đến điểm A", "tiến 20 cm", "robot ơi phía trước có gì",
                                  "thời tiết hôm nay thế nào"])
def test_commands_and_other_questions_are_not_status(text):
    assert parse_status_question(text) is None


def _node(**kw):
    now = time.monotonic()
    d = SimpleNamespace(twist=None, twist_time=0.0, nav_status=None, plan_len=None, nav_client=None,
                        points_time=now, imu_time=now, hw_status=None, hw_time=0.0, mode="NAV")
    d.__dict__.update(kw)
    d.STATUS_FRESH_S = AiAssistantNode.STATUS_FRESH_S
    d.BATTERY_ANSWER = AiAssistantNode.BATTERY_ANSWER
    d.nav_state = lambda: {"NAV": "NAV2", "MANUAL": "FREE", "STOP": "STOP"}.get(d.mode, "UNKNOWN")
    d.current_map_pose = lambda: ((0.0, 0.0, 0.0), 0.1)
    return d


def ans(node, kind):
    return AiAssistantNode.status_answer(node, kind)


def test_battery_never_invents_a_number():
    text = ans(_node(), "battery")
    assert "chưa có cảm biến đo pin" in text and not re.search(r"\d", text)


def test_speed_from_odom_and_stale_data():
    now = time.monotonic()
    assert "0.20 m/s" in ans(_node(twist=(0.2, 0.0, 0.0), twist_time=now), "speed")
    assert "đứng yên" in ans(_node(twist=(0.0, 0.0, 0.0), twist_time=now), "speed")
    assert "Chưa có dữ liệu" in ans(_node(twist=(0.2, 0.0, 0.0), twist_time=now - 10), "speed")


def test_destination_active_done_and_idle():
    active = {"status": "ACTIVE", "goal_label": "A", "goal_x": 3.0, "goal_y": 4.0}
    text = ans(_node(nav_status=active, plan_len=5.5), "destination")
    assert "đi tới A" in text and "5.00 m" in text and "5.50 m" in text
    assert "đã tới B" in ans(_node(nav_status={"status": "DONE", "goal_label": "B", "reached": True}), "destination")
    assert "không có điểm đến" in ans(_node(), "destination")


def test_nav2_states():
    ready = SimpleNamespace(server_is_ready=lambda: True)
    assert "sẵn sàng nhận điểm đến" in ans(_node(nav_client=ready), "nav2")
    assert "đang khởi động" in ans(_node(), "nav2")
    assert "chưa bật" in ans(_node(mode="STOP"), "nav2")


def test_sensors_report_real_link_state():
    now = time.monotonic()
    text = ans(_node(hw_status={"esp32_connected": False, "stm32_connected": True, "stm32_age_s": 0.4},
                     hw_time=now, imu_time=now - 8), "sensors")
    assert "LiDAR kết nối tốt" in text and "IMU mất dữ liệu" in text
    assert "ESP32 mất kết nối" in text and "STM32 kết nối tốt" in text
    assert "chưa nhận được trạng thái" in ans(_node(), "sensors")


def test_handle_request_answers_status_without_llm():
    replies = []
    d = _node()
    d.reply = lambda say, **kw: replies.append((say, kw))
    d.status_answer = lambda kind: AiAssistantNode.status_answer(d, kind)
    d.handle_chat = lambda text: pytest.fail("không được gọi LLM")
    AiAssistantNode.handle_request(d, "robot ơi pin còn bao nhiêu?")
    assert replies and replies[0][1]["intent"] == "answer" and "pin" in replies[0][0]
