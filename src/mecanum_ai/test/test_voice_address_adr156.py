"""ADR-156: chỉ nghe khi được gọi ở đầu câu; 8 s nói tiếp; lệnh di chuyển chỉ nhận giọng chủ."""
import json
from pathlib import Path

import pytest

from mecanum_ai.ai_intent import is_robot_command, is_stop_command
from mecanum_ai.voice_address import addressed, decide


@pytest.mark.parametrize("text", ["robot ơi đi đến A", "Robot, quay trái", "ê robot tiến 20 cm", "con robot ơi dừng",
                                  "rô bốt ơi tới điểm B", "này robot, phía trước có gì", "Robot tiến 20 cm"])
def test_addressed_vocative(text):
    assert addressed(text, "robot")[0]


@pytest.mark.parametrize("text,why", [("con robot này đi chậm quá", "third_person"),
                                      ("robot của tôi hư rồi", "third_person"),
                                      ("hôm qua tôi thấy robot", "third_person"),
                                      ("mình đi đến bếp nha", "no_wake"),
                                      ("lát đi đến chỗ bếp ăn cơm", "no_wake")])
def test_not_addressed(text, why):
    assert addressed(text, "robot") == (False, why, "")


def test_multiword_wake_and_disabled():
    assert addressed("Robot Mecanum, phía trước có gì", "robot mecanum")[0]
    assert addressed("phía trước có gì", "")[0]


def _d(text, now=100.0, until=0.0, owner=None):
    return decide(text, wake_word="robot", now=now, followup_until=until, owner=owner,
                  is_stop=is_stop_command(text), is_command=is_robot_command(text))


def test_stop_always_accepted_even_stranger():
    h = _d("dừng lại", owner=False)
    assert h.accept and h.reason == "stop"


def test_followup_window_accepts_only_commands():
    assert _d("rồi về B", until=105.0).reason == "followup"
    assert _d("ừ để mai tính", until=105.0).reason == "followup_not_command"
    assert not _d("rồi về B", until=99.0).accept
    assert not _d("mình đi đến bếp nha", until=0.0).accept


def test_owner_policy():
    assert _d("robot ơi tiến 20 cm", owner=False).reason == "not_owner"
    assert _d("robot ơi phía trước có gì", owner=False).accept
    assert _d("robot ơi tiến 20 cm", owner=True).accept
    assert _d("robot ơi tiến 20 cm", owner=None).accept          # chưa đăng ký giọng


def test_any_position_keeps_old_behaviour():
    h = decide("con robot này chạy chậm", wake_word="robot", now=0, followup_until=0, owner=None,
               is_stop=False, is_command=False, position="any")
    assert h.accept


def test_arm_followup_skips_refused():
    from mecanum_ai.voice_node import VoiceNode

    class _N:
        followup_s, followup_until, tts_on, _followup_pending = 8.0, 0.0, True, False

    n = _N()
    VoiceNode.arm_followup(n, {"say": "Không thấy điểm Z", "status": "refused"})
    assert n.followup_until == 0.0
    VoiceNode.arm_followup(n, {"say": "Mình đi tới A", "status": "ok", "intent": "goto"})
    assert n.followup_until > 0 and n._followup_pending
    src = (Path(__file__).resolve().parents[1] / "mecanum_ai" / "voice_node.py").read_text(encoding="utf-8")
    assert "self.speaking_until + self.followup_s" in src
    assert json.dumps({}) == "{}"
