"""ADR-161: lời chào tới robot / Whisper nghe nhầm tên / chỉ gọi tên đều được đáp; giọng chủ chấm sau khi cắt lặng."""
from pathlib import Path

import pytest

from mecanum_ai.ai_intent import fast_reply, is_robot_related
from mecanum_ai.voice_address import addressed, decide

SRC = Path(__file__).resolve().parents[1] / "mecanum_ai"


@pytest.mark.parametrize("text", ["xin chào robot", "chào robot, phía trước có gì", "hello robot",
                                  "thu bót ơi", "bót ơi phía trước có gì", "robot ơi"])
def test_greeting_and_misheard_calls_are_wake(text):
    assert addressed(text, "robot")[:2] == (True, "wake")


@pytest.mark.parametrize("text", ["con robot này chậm quá", "robot của tôi chạy chậm", "chào robot của tôi đi"])
def test_talking_about_robot_still_ignored(text):
    assert addressed(text, "robot")[0] is False


def test_plain_bot_word_is_not_a_call():
    assert addressed("cửa hàng bốt điện thoại", "robot")[0] is False


def test_followup_accepts_robot_questions_not_chitchat():
    kw = dict(wake_word="robot", now=10.0, followup_until=18.0, owner=True, is_stop=False)
    assert decide("phía trước có gì", is_command=False, is_robot_question=True, **kw).accept
    assert not decide("ừ để mai tính", is_command=False, is_robot_question=False, **kw).accept
    assert not decide("phía trước có gì", wake_word="robot", now=30.0, followup_until=18.0, owner=True,
                      is_stop=False, is_command=False, is_robot_question=True).accept


def test_pure_call_gets_answer_and_passes_domain_filter():
    for t in ("robot ơi", "thu bót ơi"):
        assert "mình đây" in fast_reply(t) and is_robot_related(t)
    assert "Xin chào" in fast_reply("xin chào robot")
    assert fast_reply("robot ơi phía trước có gì") == ""


def test_voice_node_trims_silence_before_speaker_check():
    src = (SRC / "voice_node.py").read_text(encoding="utf-8")
    i = src.index("spk_audio = trim_silence(")
    assert i < src.index("self.speaker.verify(spk_audio")
    assert "is_robot_question=is_robot_related(text)" in src
