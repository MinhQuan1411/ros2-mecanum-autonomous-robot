"""ADR-163: định tuyến thông minh (kiến thức chung ⇒ model chat, cảnh vật ⇒ cảm biến thật), làm sạch câu chat,
model chat riêng có dự phòng, trả lời đích danh vật camera thấy."""
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mecanum_ai.ai_assistant_node import AiAssistantNode as A
from mecanum_ai.ai_intent import (CHAT_FALLBACK, DANGLING_REPLY, clean_chat_reply, is_dangling_request,
                                  is_robot_map_question, parse_status_question)
from mecanum_ai.scene_geometry import vi_label

ROOT = Path(__file__).resolve().parents[3]


def _router(monkeypatch):
    monkeypatch.setenv("MECANUM_AI_STYLE", "natural")
    calls = []
    d = SimpleNamespace(SCENE_WORDS=A.SCENE_WORDS)
    d.reply = lambda say, **kw: calls.append(("reply", say, kw.get("intent")))
    d.status_answer = lambda kind: f"status:{kind}"
    d.stations = lambda: ["A", "B"]
    d.act = lambda it, lat: calls.append(("act", it.kind, None))
    d.handle_chat = lambda text: calls.append(("chat", text, None))
    d.is_scene_question = lambda text: A.is_scene_question(d, text)
    d.sensor_answer_natural = lambda text: "scene"
    return d, calls


@pytest.mark.parametrize("text,expect", [
    ("Việt Nam nằm ở đâu trên bản đồ thế giới", "chat"),
    ("kể chuyện cười đi", "chat"),
    ("robot đang ở đâu", "status:position"),
    ("camera có người không", "scene"),
    ("phía trước có gì", "scene"),
    ("bạn hãy cho tôi biết", DANGLING_REPLY),
])
def test_natural_routing(monkeypatch, text, expect):
    d, calls = _router(monkeypatch)
    A.handle_request(d, text)
    kind, payload, _ = calls[-1]
    assert (payload if kind == "reply" else kind) == expect


def test_goto_still_deterministic(monkeypatch):
    d, calls = _router(monkeypatch)
    A.handle_request(d, "đi đến điểm A")
    assert calls[-1][:2] == ("act", "goto")


def test_map_question_detection():
    assert is_robot_map_question("robot đang ở đâu") and is_robot_map_question("vị trí của robot")
    assert not is_robot_map_question("Việt Nam nằm ở đâu trên bản đồ thế giới")
    assert parse_status_question("đi tới trạm sạc") is None
    assert is_dangling_request("hãy hãy cho tôi biết") and not is_dangling_request("cho tôi biết phía trước có gì")


def test_clean_chat_reply():
    assert clean_chat_reply("<think>x</think>**Tokyo** là thủ đô. 😀 Hai. Ba. Bốn.") == "Tokyo là thủ đô. Hai. Ba."
    assert clean_chat_reply("Điều kiện hiện tại: Bàn phím đang ở vị trí ban đầu") == CHAT_FALLBACK
    assert clean_chat_reply("…") == CHAT_FALLBACK
    assert clean_chat_reply("Tôi khỏe.") == "Mình khỏe."
    assert clean_chat_reply("Bạn cứ nói với tôi nhé.") == "Bạn cứ nói với mình nhé."


def _chat_node(chat_fn, main_fn):
    replies = []
    d = SimpleNamespace(history=[], chat_history=[], chat_time=0.0, CHAT_IDLE_RESET_S=180.0, CHAT_TIMEOUT_S=15.0)
    d.llm = SimpleNamespace(model="qwen2.5:0.5b", chat=main_fn)
    d.chat_llm = SimpleNamespace(model="qwen2.5:3b", chat=chat_fn)
    d.reply = lambda say, **kw: replies.append(say)
    d.get_logger = lambda: SimpleNamespace(warning=lambda *a: None)
    return d, replies


def test_chat_uses_chat_model_and_own_history():
    d, replies = _chat_node(lambda m, **k: "Thủ đô Nhật Bản là Tokyo.", lambda m, **k: pytest.fail("không dùng 0.5b"))
    A.handle_chat(d, "thủ đô Nhật Bản là gì")
    assert replies == ["Thủ đô Nhật Bản là Tokyo."] and len(d.chat_history) == 2 and d.history == []


def test_chat_falls_back_to_main_model():
    def boom(m, **k):
        raise TimeoutError("slow")
    d, replies = _chat_node(boom, lambda m, **k: "Mình ở đây.")
    A.handle_chat(d, "chào")
    assert replies == ["Mình ở đây."]


def _scene_node(scene):
    now = time.monotonic()
    d = SimpleNamespace(scene=scene, scene_time=now, scene_status=None, points=np.zeros((0, 2)), points_time=0.0,
                        lock=__import__("threading").Lock())
    for n in ("SIDE_WORDS", "SECTOR_VI", "NEAR_M"):
        setattr(d, n, getattr(A, n))
    d.lidar_sectors = lambda: A.lidar_sectors(d)
    return d


def test_asked_person_confirmed_raw_and_absent():
    yes = {"objects": [{"label": "person", "label_vi": "người", "distance_m": 1.2, "certain": True}], "lidar": {}}
    assert A.sensor_answer_natural(_scene_node(yes), "camera có người không").startswith("Có")
    raw = {"objects": [], "best_raw": [{"label": "person", "score": 0.6}], "lidar": {}}
    assert "Hình như có người" in A.sensor_answer_natural(_scene_node(raw), "có người không")
    none = {"objects": [{"label": "laptop", "label_vi": "laptop", "distance_m": 0.8, "certain": True}], "lidar": {}}
    assert "không thấy người" in A.sensor_answer_natural(_scene_node(none), "có người không")


def test_english_label_is_translated():
    assert vi_label("bird") == "chim"
    scene = {"objects": [{"label": "bird", "label_vi": "bird", "distance_m": 1.0, "certain": True}], "lidar": {}}
    assert "chim" in A.sensor_answer_natural(_scene_node(scene), "phía trước có gì")


def test_run_robot_sets_chat_model():
    sh = (ROOT / "run_robot.sh").read_text(encoding="utf-8")
    assert 'CHAT_MODEL="${MECANUM_AI_CHAT_MODEL:-qwen2.5:3b}"' in sh and 'export MECANUM_AI_CHAT_MODEL="$CHAT_MODEL"' in sh
