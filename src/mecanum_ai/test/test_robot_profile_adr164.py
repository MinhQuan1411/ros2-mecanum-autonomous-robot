"""ADR-164: robot biết thông số kỹ thuật + tình trạng của chính mình từ file cấu hình thật, không bịa số."""
import time
from types import SimpleNamespace

import pytest
import yaml

from mecanum_ai.ai_assistant_node import AiAssistantNode as A
from mecanum_ai.ai_intent import parse_spec_question, parse_status_question
from mecanum_ai.robot_profile import (build_profile, numbers_grounded, profile_text, spec_answer)


@pytest.fixture
def profile(tmp_path):
    veh = tmp_path / "vehicle.yaml"
    veh.write_text(yaml.safe_dump({"mass_kg": 4.6, "motor_torque_kgcm": 2.7, "ik_torque_utilization": 0.15,
                                   "wheel_diameter_m": 0.08, "chassis_length_m": 0.36, "chassis_width_m": 0.26,
                                   "wheelbase_m": 0.237958, "track_width_m": 0.209557, "encoder_ppr_motor": 11.0,
                                   "gear_ratio": 103.0, "max_motor_rpm": 60.0}))
    return build_profile(vehicle_path=veh, encoder_path=tmp_path / "none.json")


def test_profile_reads_real_numbers(profile):
    assert profile["vehicle"]["mass_kg"] == 4.6 and profile["vehicle_source"] == "tab Thông số xe"
    assert abs(profile["derived"]["max_wheel_speed_mps"] - 0.2513) < 1e-3
    text = profile_text(profile)
    for needle in ("4.6 kg", "921600", "115200", "STM32F103", "SLAMTEC C1", "PA10", "60 vòng/phút", "103"):
        assert needle in text, needle


def test_missing_vehicle_file_uses_project_defaults(tmp_path):
    p = build_profile(vehicle_path=tmp_path / "missing.yaml", encoder_path=tmp_path / "none.json")
    assert p.get("vehicle_source") in (None, "mặc định dự án")


@pytest.mark.parametrize("text,topic", [
    ("robot nặng bao nhiêu", "size"), ("kích thước của bạn thế nào", "size"),
    ("bạn kết nối với vi điều khiển thế nào", "wiring"), ("tốc độ tối đa của robot", "speed"),
    ("bánh xe của bạn loại gì", "wheels"), ("robot gồm những bộ phận gì", "parts"),
    ("thông số kỹ thuật của bạn", "parts"), ("bạn dùng máy tính gì", "compute"),
])
def test_spec_questions(text, topic):
    assert parse_spec_question(text) == topic
    assert parse_status_question(text) is None


@pytest.mark.parametrize("text,kind", [
    ("LiDAR có kết nối không", "sensors"), ("tốc độ hiện tại bao nhiêu", "speed"),
    ("tình trạng hiện tại của bạn thế nào", "overall"), ("robot có ổn không", "overall"),
])
def test_live_status_still_live(text, kind):
    assert parse_spec_question(text) is None and parse_status_question(text) == kind


@pytest.mark.parametrize("text", ["Việt Nam rộng bao nhiêu", "tăng tốc độ tối đa lên", "đi tới điểm A"])
def test_not_spec(text):
    assert parse_spec_question(text) is None


def test_deterministic_answers_and_grounding(profile):
    sheet = profile_text(profile)
    assert "115200" in spec_answer(profile, "wiring") and "921600" in spec_answer(profile, "wiring")
    assert "4.6" in spec_answer(profile, "size")
    assert numbers_grounded("Mình nặng 4.6 kg, dài 0.36 m", sheet)
    assert not numbers_grounded("Mình nặng 5 kg", sheet)
    assert numbers_grounded("Mình dài 36 phân, tối đa 60 vòng/phút", sheet)
    assert not numbers_grounded("tối đa 50 vòng/phút", sheet) and not numbers_grounded("xoay 90 độ/giây", sheet)


def _spec_node(profile, chat):
    out = []
    d = SimpleNamespace(SPEC_PROMPT=A.SPEC_PROMPT, profile=SimpleNamespace(get=lambda: profile),
                        llm=SimpleNamespace(model="m"), chat_llm=SimpleNamespace(model="c", chat=chat),
                        reply=lambda say, **kw: out.append((say, kw.get("intent"))),
                        get_logger=lambda: SimpleNamespace(warning=lambda *a: None))
    return d, out


def test_spec_reply_uses_profile_and_rejects_invented_numbers(profile):
    seen = {}
    d, out = _spec_node(profile, lambda m, **k: seen.setdefault("m", m) and "Mình nặng 4.6 kg.")
    A.spec_reply(d, "size", "robot nặng bao nhiêu")
    assert "HỒ SƠ ROBOT" in seen["m"][0]["content"] and out[-1] == ("Mình nặng 4.6 kg.", "answer")
    d, out = _spec_node(profile, lambda m, **k: "Mình nặng 9 kg.")
    A.spec_reply(d, "size", "robot nặng bao nhiêu")
    assert "4.6" in out[-1][0] and "9 kg" not in out[-1][0]


def test_wiring_never_goes_through_llm(profile):
    d, out = _spec_node(profile, lambda m, **k: pytest.fail("đi dây phải tất định"))
    A.spec_reply(d, "wiring", "kết nối thế nào")
    assert "115200" in out[-1][0]


def test_overall_status_reports_problem_first():
    now = time.monotonic()
    d = SimpleNamespace(twist=(0.0, 0.0, 0.0), twist_time=now, nav_status=None, plan_len=None,
                        nav_client=SimpleNamespace(server_is_ready=lambda: True), points_time=now, imu_time=now,
                        hw_status={"esp32_connected": False, "stm32_connected": True, "stm32_age_s": 0.3},
                        hw_time=now, mode="NAV", STATUS_FRESH_S=A.STATUS_FRESH_S, BATTERY_ANSWER=A.BATTERY_ANSWER)
    d.nav_state = lambda: "NAV2"
    d.current_map_pose = lambda: ((0.0, 0.0, 0.0), 0.1)
    d.status_answer = lambda k: A.status_answer(d, k)
    text = A.overall_status(d)
    assert text.startswith("Có điểm cần chú ý: ESP32 mất kết nối")
    assert "chế độ điều hướng" in text and "LiDAR" in text and "đứng yên" in text
