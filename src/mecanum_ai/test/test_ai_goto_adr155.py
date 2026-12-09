"""ADR-155: "robot ơi đi đến điểm A / A, B rồi C" ⇒ goto tất định theo điểm đã lưu, không qua LLM."""
import json

import pytest

from mecanum_ai.ai_intent import is_robot_related, needs_action, parse_goto_command

ST = ["Station A", "Station B", "Station C", "Trạm sạc", "Bếp"]


@pytest.mark.parametrize("text,want", [
    ("robot ơi, đi đến điểm A", ["Station A"]),
    ("robot đến A, B rồi C", ["Station A", "Station B", "Station C"]),
    ("robot về trạm sạc", ["Trạm sạc"]),
    ("tới chỗ bếp nhé", ["Bếp"]),
    ("tôi muốn robot đi tới điểm B", ["Station B"]),
    ("đi đến điểm xê rồi về điểm a", ["Station C", "Station A"]),
])
def test_goto_parsed(text, want):
    it = parse_goto_command(text, ST)
    assert it is not None and it.kind == "goto" and it.stations == want and it.station == want[0]


@pytest.mark.parametrize("text", ["điểm A ở đâu", "nói về điểm A", "robot tiến 20 cm", "robot ơi đi tới điểm Z",
                                  "tôi đến rồi", "robot đi đến A bao xa"])
def test_not_goto(text):
    assert parse_goto_command(text, ST) is None


def test_no_saved_points_means_no_goto():
    assert parse_goto_command("đi đến điểm A", []) is None


def test_voice_filters_accept_goto_phrases():
    assert needs_action("robot ơi đi đến điểm A") and needs_action("về trạm sạc")
    assert is_robot_related("robot đến A, B rồi C")
    assert not is_robot_related("robot thời tiết hôm nay")


def test_assistant_publishes_labels_without_llm():
    from mecanum_ai.ai_assistant_node import AiAssistantNode

    class _Pub:
        def __init__(self):
            self.msgs = []

        def publish(self, m):
            self.msgs.append(json.loads(m.data))

    class _D:
        free_drive = False

        def __init__(self):
            self.action_pub, self.replies, self.chats = _Pub(), [], 0

        def stations(self):
            return ST

        def reply(self, text, **kw):
            self.replies.append((text, kw))

        def handle_chat(self, text):
            self.chats += 1

        def act(self, it, latency):
            AiAssistantNode.act(self, it, latency)

    d = _D()
    AiAssistantNode.handle_request(d, "robot ơi đi đến điểm A rồi điểm C")
    assert d.action_pub.msgs == [{"type": "goto", "label": "Station A", "labels": ["Station A", "Station C"]}]
    assert d.replies[0][1]["intent"] == "goto" and d.chats == 0
