"""ADR-164: hồ sơ kỹ thuật của chính robot — đọc số liệu THẬT từ file cấu hình đang dùng (không ghi cứng số).

Nguồn:
- ``~/.config/mecanum_robot/vehicle.yaml`` (tab Thông số xe) qua ``mecanum_robot.vehicle_store``;
- ``~/.config/mecanum_robot/encoder_calibration.json`` (CPR đã hiệu chỉnh) qua ``mecanum_robot.encoder_store``;
- ``src/mecanum_robot/config/robot.yaml`` (cổng/baud ESP32, STM32);
- ``src/mecanum_robot/config/nav2_params.yaml`` (giới hạn tốc độ Nav2, footprint).
Phần cứng/đi dây cố định lấy từ ``docs/GOAL.md``, ``README.md``, ``PROTOCOL.md``, ``AGENTS.md``.
Thuần Python (không ROS) để test được.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import yaml

# Đối chiếu docs/GOAL.md §2/§4, README.md (JGA25-370, STM32F103, SLAMTEC C1), PROTOCOL.md (đi dây), AGENTS.md (ICM-20948).
HARDWARE = {
    "esp32": "ESP32 — đọc 4 encoder bánh, 4 cảm biến siêu âm, servo và lớp an toàn cứng",
    "stm32": "STM32F103 — điều khiển 4 động cơ JGA25-370 60 rpm, PID tốc độ từng bánh và watchdog",
    "pi": ("Raspberry Pi 4 8GB — gateway thuần: cầu ROS↔serial tới ESP32/STM32, đọc IMU ICM-20948 qua I2C, "
           "LiDAR SLAMTEC C1, camera USB UVC; chạy ROS 2 Humble trong Docker; không chạy AI"),
    "laptop": ("Laptop i7-13650HX + RTX 4050 6GB — bộ não: odometry, lọc Madgwick + EKF, SLAM Toolbox/AMCL, "
               "Nav2 (MPPI), dashboard và toàn bộ AI"),
    "sensors": "LiDAR SLAMTEC C1 360° (10 Hz), IMU ICM-20948, camera USB UVC, 4 cảm biến siêu âm, 4 encoder bánh",
    "ai": ("YOLO11n nhận diện vật, Depth Anything V2 ước lượng độ sâu, PhoWhisper nghe tiếng Việt, "
           "giọng đọc Microsoft HoaiMy, model ngôn ngữ qwen2.5 qua Ollama — tất cả chạy local trên laptop"),
    "links": ("điều khiển đi bằng DDS qua tunnel tun0 giữa laptop và Pi; video đi HTTP thẳng tới cổng 8080; "
              "AI chạy trên laptop, chỉ trao đổi JSON nhỏ"),
}
WIRING = ("Pi nối ESP32 bằng cáp USB serial; Pi nối STM32 bằng UART: GPIO14/TX (chân 8) sang PA10/RX, "
          "GPIO15/RX (chân 10) nhận từ PA9/TX, chung GND (chân 6)")
CACHE_S = 60.0


def _default_workspace() -> Path:
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "src" / "mecanum_robot" / "config" / "robot.yaml").is_file():
            return p
    return Path.home() / "DoAn_XeTuHanh_ROS2"


def _yaml(path: Path) -> dict:
    try:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}


def _find(d, key):
    """Giá trị đầu tiên của ``key`` trong dict lồng nhau (yaml ROS có ros__parameters)."""
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            hit = _find(v, key)
            if hit is not None:
                return hit
    return None


def build_profile(workspace: Path | None = None, vehicle_path: Path | None = None,
                  encoder_path: Path | None = None) -> dict:
    """Gom số liệu thật. Thiếu file nào thì bỏ phần đó (vehicle thiếu ⇒ mặc định dự án, ghi rõ ``vehicle_source``)."""
    ws = Path(workspace) if workspace else _default_workspace()
    prof: dict = {"hardware": dict(HARDWARE), "wiring": WIRING}
    try:
        from mecanum_robot import vehicle_store
        vpath = Path(vehicle_path) if vehicle_path else vehicle_store.store_path()
        v = vehicle_store.load(vpath)
        d = vehicle_store.derived(v)
        prof["vehicle"] = v
        prof["derived"] = d
        prof["vehicle_source"] = "tab Thông số xe" if vpath.is_file() else "mặc định dự án"
    except Exception:  # noqa: BLE001 — thiếu gói/file: bỏ phần này
        pass
    try:
        from mecanum_robot import encoder_store
        epath = Path(encoder_path) if encoder_path else encoder_store.encoder_calibration_path()
        if epath.is_file():
            prof["cpr"] = list(encoder_store.load_encoder_cpr(epath))
    except Exception:  # noqa: BLE001
        pass
    robot = _yaml(ws / "src" / "mecanum_robot" / "config" / "robot.yaml")
    links = {k: _find(robot, k) for k in ("esp32_port", "esp32_baud", "stm32_port", "stm32_baud")}
    if any(v is not None for v in links.values()):
        prof["serial"] = links
    nav = _yaml(ws / "src" / "mecanum_robot" / "config" / "nav2_params.yaml")
    limits = {k: _find(nav, k) for k in ("vx_max", "vy_max", "wz_max")}
    if any(v is not None for v in limits.values()):
        prof["nav2"] = limits
    return prof


def _num(x, digits=2) -> str:
    s = f"{float(x):.{digits}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s or "0"


def profile_text(p: dict) -> str:
    """"HỒ SƠ ROBOT" tiếng Việt cho prompt LLM — mỗi dòng một sự thật có đơn vị."""
    lines = ["HỒ SƠ ROBOT (số liệu thật, chỉ dùng các số này):",
             "- Loại: robot di động 4 bánh mecanum đi được mọi hướng (tiến, lùi, ngang, chéo, xoay tại chỗ), ROS 2 Humble."]
    v, d = p.get("vehicle"), p.get("derived")
    if v:
        lines += [f"- Thân xe: dài {_num(v['chassis_length_m'])} m, rộng {_num(v['chassis_width_m'])} m; "
                  f"khối lượng {_num(v['mass_kg'], 1)} kg (nguồn: {p.get('vehicle_source', '')}).",
                  f"- Bánh mecanum đường kính {_num(v['wheel_diameter_m'] * 100, 1)} cm; khoảng cách trục trước–sau "
                  f"{_num(v['wheelbase_m'] * 100, 1)} cm, khoảng cách bánh trái–phải {_num(v['track_width_m'] * 100, 1)} cm.",
                  f"- Động cơ: 4 động cơ giảm tốc JGA25-370, tỉ số truyền {_num(v['gear_ratio'], 0)}, encoder "
                  f"{_num(v['encoder_ppr_motor'], 0)} xung/vòng trục động cơ, tối đa {_num(v['max_motor_rpm'], 0)} vòng/phút "
                  f"ở bánh, mô-men {_num(v['motor_torque_kgcm'], 1)} kg·cm."]
    if d:
        lines += [f"- Tốc độ tối đa theo động cơ: tiến/lùi {_num(d['max_wheel_speed_mps'], 2)} m/s, đi ngang "
                  f"{_num(d['max_lateral_speed_mps'], 2)} m/s, xoay {_num(math.degrees(d['max_rotation_radps']), 0)} độ/giây; "
                  f"gia tốc tối đa khoảng {_num(d['max_accel_mps2'], 2)} m/s²."]
    if p.get("nav2"):
        n = p["nav2"]
        lines.append(f"- Khi tự hành Nav2 giới hạn: tiến {_num(n.get('vx_max') or 0)} m/s, ngang {_num(n.get('vy_max') or 0)} m/s, "
                     f"xoay {_num(math.degrees(float(n.get('wz_max') or 0)), 0)} độ/giây.")
    if p.get("cpr"):
        lines.append("- Encoder đã hiệu chỉnh (xung/vòng bánh) FL/FR/RL/RR: " + "/".join(_num(c, 1) for c in p["cpr"]) + ".")
    hw = p.get("hardware", {})
    lines += [f"- {hw[k]}." for k in ("esp32", "stm32", "pi", "laptop") if k in hw]
    if p.get("serial"):
        s = p["serial"]
        lines.append(f"- Cổng serial trên Pi: ESP32 {s.get('esp32_port')} tốc độ {s.get('esp32_baud')} baud; "
                     f"STM32 {s.get('stm32_port')} tốc độ {s.get('stm32_baud')} baud (khung 8-N-1, lệnh ASCII kết thúc xuống dòng).")
    if p.get("wiring"):
        lines.append(f"- Đi dây: {p['wiring']}.")
    for k in ("sensors", "links", "ai"):
        if k in hw:
            lines.append(f"- {'Cảm biến' if k == 'sensors' else 'Truyền thông' if k == 'links' else 'AI'}: {hw[k]}.")
    return "\n".join(lines)


def spec_answer(p: dict, topic: str) -> str:
    """Câu trả lời tất định (dự phòng khi LLM lỗi) — chỉ từ hồ sơ."""
    v, d = p.get("vehicle"), p.get("derived")
    if topic == "size" and v:
        return (f"Mình dài {_num(v['chassis_length_m'] * 100, 0)} phân, rộng {_num(v['chassis_width_m'] * 100, 0)} phân "
                f"và nặng khoảng {_num(v['mass_kg'], 1)} ký, chạy trên 4 bánh mecanum đường kính "
                f"{_num(v['wheel_diameter_m'] * 100, 0)} phân.")
    if topic == "wheels" and v:
        return (f"Mình có 4 bánh mecanum đường kính {_num(v['wheel_diameter_m'] * 100, 0)} phân, mỗi bánh một động cơ "
                f"JGA25-370 tỉ số truyền {_num(v['gear_ratio'], 0)}, tối đa {_num(v['max_motor_rpm'], 0)} vòng/phút, "
                f"có encoder {_num(v['encoder_ppr_motor'], 0)} xung để đo tốc độ từng bánh.")
    if topic == "speed" and d:
        out = (f"Theo động cơ, mình chạy tối đa khoảng {_num(d['max_wheel_speed_mps'], 2)} m/s, đi ngang "
               f"{_num(d['max_lateral_speed_mps'], 2)} m/s và xoay khoảng {_num(math.degrees(d['max_rotation_radps']), 0)} độ/giây")
        if p.get("nav2"):
            out += f"; khi tự hành mình giới hạn ở {_num(p['nav2'].get('vx_max') or 0)} m/s cho an toàn"
        return out + "."
    if topic == "wiring":
        s = p.get("serial") or {}
        baud = (f" ESP32 chạy {s.get('esp32_baud')} baud, STM32 chạy {s.get('stm32_baud')} baud." if s else "")
        return ("Raspberry Pi là cầu nối: Pi nói chuyện với ESP32 qua cáp USB serial và với STM32 qua UART, "
                "GPIO14 sang PA10, GPIO15 nhận từ PA9, chung GND." + baud +
                " Laptop gửi lệnh tới Pi qua DDS trong tunnel tun0.")
    if topic == "parts":
        return ("Mình gồm ESP32 đọc encoder và cảm biến siêu âm, STM32F103 điều khiển 4 động cơ, Raspberry Pi 4 làm cầu nối "
                "với LiDAR SLAMTEC C1, IMU ICM-20948 và camera USB, còn laptop có GPU RTX 4050 là bộ não chạy Nav2 và AI.")
    if topic == "compute":
        return ("Bộ não của mình là laptop i7-13650HX có GPU RTX 4050 6GB, chạy odometry, EKF, SLAM, Nav2 và toàn bộ AI; "
                "Raspberry Pi 4 trên xe chỉ làm cầu nối cảm biến, không chạy AI.")
    return "Mình chưa có số liệu đó trong hồ sơ kỹ thuật."


# Chủ đề nhiều số/tên dễ bị model nhỏ trộn (vd. nói STM32 cũng 921600 baud) ⇒ luôn trả câu tất định.
DETERMINISTIC_TOPICS = {"wiring", "parts", "compute", "speed"}


_UNIT_RE = None
# đơn vị ⇒ (nhóm, hệ số về đơn vị gốc của nhóm)
_UNITS = {"kg": ("kg", 1.0), "ký": ("kg", 1.0), "ki lô": ("kg", 1.0), "m/s": ("mps", 1.0), "cm": ("len", 0.01),
          "phân": ("len", 0.01), "centimet": ("len", 0.01), "mét": ("len", 1.0), "m": ("len", 1.0),
          "độ/giây": ("dps", 1.0), "độ/s": ("dps", 1.0), "độ": ("deg", 1.0), "baud": ("baud", 1.0),
          "vòng/phút": ("rpm", 1.0), "rpm": ("rpm", 1.0), "kg·cm": ("torque", 1.0),
          "xung": ("ppr", 1.0)}


def _measures(text: str) -> list[tuple[str, float]]:
    """(nhóm đơn vị, giá trị quy đổi) của mọi "số + đơn vị" trong câu."""
    import re
    global _UNIT_RE
    if _UNIT_RE is None:
        units = sorted(_UNITS, key=len, reverse=True)
        _UNIT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(" + "|".join(re.escape(u) for u in units) + r")(?!\w)")
    out = []
    for num, unit in _UNIT_RE.findall(str(text or "")):
        group, k = _UNITS[unit]
        out.append((group, float(num.replace(",", ".")) * k))
    return out


def numbers_grounded(answer: str, profile_txt: str) -> bool:
    """ADR-164: mọi "số + đơn vị" trong câu trả lời phải khớp một số liệu trong hồ sơ (cho phép m↔cm, sai lệch làm tròn)."""
    known = _measures(profile_txt)
    for group, value in _measures(answer):
        tol = max(0.02 * abs(value), 0.006 if group == "len" else 0.01)
        if not any(g == group and abs(v - value) <= tol for g, v in known):
            return False
    return True


class ProfileCache:
    """Đọc lại hồ sơ tối đa mỗi ``CACHE_S`` giây (đổi tab Thông số xe ⇒ robot cập nhật)."""

    def __init__(self, workspace: Path | None = None):
        self.workspace = workspace
        self._t = 0.0
        self._p: dict | None = None

    def get(self) -> dict:
        now = time.monotonic()
        if self._p is None or now - self._t > CACHE_S:
            self._p = build_profile(self.workspace)
            self._t = now
        return self._p
