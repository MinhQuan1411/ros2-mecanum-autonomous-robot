"""ADR-162: --nav-ai trò chuyện tự nhiên mọi chủ đề + camera/YOLO; câu hỏi không bị coi là lệnh; trả lời vật cản tự nhiên."""
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mecanum_ai.ai_assistant_node import AiAssistantNode
from mecanum_ai.ai_intent import CHAT_SYSTEM_PROMPT_OPEN, is_robot_command, natural_distance
from mecanum_ai.voice_address import addressed, decide

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("text", ["hé lô gô bót", "hé lô gô bốt", "mê canum ơi", "mecanum ơi phía trước có gì"])
def test_more_misheard_calls_are_wake(text):
    assert addressed(text, "robot")[:2] == (True, "wake")


def test_followup_any_accepts_any_sentence_inside_window_only():
    kw = dict(wake_word="robot", owner=None, is_stop=False, is_command=False, followup_any=True)
    assert decide("kể chuyện cười đi", now=5.0, followup_until=20.0, **kw).accept
    assert not decide("kể chuyện cười đi", now=25.0, followup_until=20.0, **kw).accept


def test_question_is_not_a_command():
    assert not is_robot_command("bạn hãy cho tôi biết phía trước robot đang có gì")
    for cmd in ("đi đến điểm A", "tiến 20 cm", "về trạm sạc", "dừng lại", "robot đến A, B rồi C"):
        assert is_robot_command(cmd), cmd


def test_natural_distance():
    assert natural_distance(0.82) == "khoảng 80 phân"
    assert natural_distance(1.25) == "chừng 1 mét 2"
    assert natural_distance(1.0) == "chừng 1 mét"
    assert natural_distance(3.4) == "khoảng 3 mét"


def _node(scene=None, points=None):
    now = time.monotonic()
    d = SimpleNamespace(scene=scene, scene_time=now, scene_status=None, scene_status_time=0.0,
                        points=np.asarray(points if points is not None else np.zeros((0, 2))),
                        points_time=now if points is not None else 0.0, lock=__import__("threading").Lock())
    for name in ("SIDE_WORDS", "SECTOR_VI", "NEAR_M"):
        setattr(d, name, getattr(AiAssistantNode, name))
    d.lidar_sectors = lambda: AiAssistantNode.lidar_sectors(d)
    return d


def ask(node, text):
    return AiAssistantNode.sensor_answer_natural(node, text)


def test_natural_front_answer_names_objects_without_jargon():
    scene = {"objects": [{"label_vi": "ghế", "distance_m": 0.82, "certain": True},
                         {"label_vi": "người", "distance_m": 1.6, "certain": True}], "lidar": {}}
    text = ask(_node(scene), "phía trước có gì")
    assert "ghế" in text and "80 phân" in text and "người" in text
    for jargon in ("Nav2", "YOLO", "LiDAR", "Camera"):
        assert jargon not in text


def test_natural_unsure_and_no_data_do_not_invent():
    scene = {"objects": [{"label_vi": "ghế", "distance_m": 1.0, "certain": False}], "lidar": {}}
    assert "chưa nhìn rõ" in ask(_node(scene), "phía trước có gì") and "ghế" not in ask(_node(scene), "phía trước có gì")
    assert "chưa nhận được" in ask(_node(None), "phía trước có gì")


def test_natural_side_answer_from_lidar():
    pts = [[0.0, 0.6], [2.5, 0.0], [-3.0, 0.0]]          # trái 0.6 m, trước 2.5 m, sau 3 m
    text = ask(_node(None, pts), "bên trái có gì không")
    assert "bên trái" in text.lower() and "60 phân" in text


def test_open_prompt_used_when_focus_off(monkeypatch):
    monkeypatch.setenv("MECANUM_AI_ROBOT_FOCUS", "0")
    seen = {}
    d = SimpleNamespace(history=[], reply=lambda *a, **k: None)
    d.llm = SimpleNamespace(chat=lambda messages, **k: seen.setdefault("m", messages) and "Chào bạn")
    AiAssistantNode.handle_chat(d, "kể chuyện cười đi")
    assert seen["m"][0]["content"] == CHAT_SYSTEM_PROMPT_OPEN


def test_run_robot_nav_ai_turns_on_camera_and_open_chat():
    sh = (ROOT / "run_robot.sh").read_text(encoding="utf-8")
    assert "--nav-ai) LITE=1; NAV_AI=1; AI=1; YOLO=1; CAM3D=1;" in sh
    for env in ('MECANUM_AI_ROBOT_FOCUS="${USER_FOCUS:-0}"', 'MECANUM_FOLLOWUP_S="${USER_FOLLOWUP:-20}"',
                'MECANUM_FOLLOWUP_ANY="${MECANUM_FOLLOWUP_ANY:-1}"', 'MECANUM_SPEAKER_POLICY="${USER_SPEAKER:-off}"',
                'MECANUM_AI_STYLE="${MECANUM_AI_STYLE:-natural}"'):
        assert env in sh, env
