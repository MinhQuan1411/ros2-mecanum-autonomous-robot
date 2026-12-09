"""ADR-156: robot chỉ nghe khi được GỌI ở đầu câu; 8 s nói tiếp; lệnh di chuyển chỉ nhận giọng chủ.

Thuần Python (không ROS) để test được. ``voice_node`` gọi :func:`decide` cho mỗi câu ASR.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

LEAD_FILLERS = {"e", "nay", "hey", "oi", "a", "u", "alo", "ne", "hi", "ok"}
# ADR-161: lời chào gửi TỚI robot ("xin chào robot") là lời gọi, không phải nói VỀ robot.
GREETING_LEAD = {"xin", "chao", "hello", "hi", "he", "lo", "helo"}   # ADR-162: "hé lô gô bót" = hello robot
THIRD_PERSON_BEFORE = {"con", "cai", "chiec", "thang", "em", "may", "tay"}
THIRD_PERSON_AFTER = {"nay", "kia", "do", "no", "cua", "minh", "toi", "bi", "hu", "chay", "thi", "la", "cung", "dang"}
# Whisper tiếng Việt hay viết "robot" thành các biến thể này.
WAKE_VARIANTS = {"robot": (("robot",), ("ro", "bot"), ("robo",), ("robo", "t"), ("ro", "bo"),
                           # ADR-161: Whisper nghe nhầm "robot ơi" (log 2026-12-10: "thu bót ơi")
                           ("thu", "bot"), ("lo", "bot"), ("ro", "bot", "t"), ("bot",),
                           # ADR-162: "hé lô gô bót"; gọi bằng tên robot "Mecanum" ("mê canum")
                           ("go", "bot"), ("mecanum",), ("me", "canum"), ("me", "ca", "num"))}
# Biến thể một âm tiết dễ trùng từ thường ("bốt" điện thoại) ⇒ chỉ tính là lời gọi khi ngay sau là "ơi".
WAKE_NEEDS_OI = {("bot",)}

REASON_VI = {
    "stop": "lệnh dừng (luôn nhận)",
    "wake": "được gọi",
    "followup": "nói tiếp trong cửa sổ",
    "no_wake": "không gọi robot ở đầu câu",
    "third_person": "đang nói VỀ robot, không gọi robot",
    "not_owner": "lệnh di chuyển chỉ nhận giọng chủ",
    "followup_not_command": "đang nghe tiếp nhưng câu không phải lệnh robot",
    "off": "wake word tắt",
}


def plain_tokens(text: str) -> list[str]:
    t = unicodedata.normalize("NFD", str(text or "").lower().replace("đ", "d"))
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9 ,]", " ", t).replace(",", " , ").split()


def _wake_forms(wake_word: str) -> list[tuple[str, ...]]:
    base = tuple(w for w in plain_tokens(wake_word) if w != ",")
    if not base:
        return []
    forms = list(WAKE_VARIANTS.get(" ".join(base), ())) + [base]
    return sorted(set(forms), key=len, reverse=True)


def addressed(text: str, wake_word: str) -> tuple[bool, str, str]:
    """(được gọi?, lý do, phần câu sau tên gọi). Phải gọi ở đầu câu, kiểu xưng hô (vocative)."""
    forms = _wake_forms(wake_word)
    if not forms:
        return True, "off", str(text or "").strip()
    toks = plain_tokens(text)
    words = [w for w in toks if w != ","]
    i = 0
    before = None
    while i < len(toks) and i < 4:
        tok = toks[i]
        if tok == ",":
            i += 1
            continue
        hit = next((f for f in forms if tuple(toks[i:i + len(f)]) == f
                    and (f not in WAKE_NEEDS_OI or (toks[i + len(f):i + len(f) + 1] == ["oi"]))), None)
        if hit is not None:
            j = i + len(hit)
            nxt = toks[j] if j < len(toks) else ""
            vocative = nxt in ("oi", ",", "") or (nxt == "a" and j + 1 >= len(toks))
            if before in GREETING_LEAD and nxt not in THIRD_PERSON_AFTER:
                vocative = True                       # "xin chào robot", "chào robot, phía trước có gì"
            if before in THIRD_PERSON_BEFORE and not vocative:
                return False, "third_person", ""
            if nxt in THIRD_PERSON_AFTER and not vocative:
                return False, "third_person", ""
            rest_toks = toks[j:]
            while rest_toks and rest_toks[0] in (",", "oi"):
                rest_toks = rest_toks[1:]
            return True, "wake", " ".join(t for t in rest_toks if t != ",")
        if tok in LEAD_FILLERS or tok in THIRD_PERSON_BEFORE or tok in GREETING_LEAD:
            before = tok
            i += 1
            continue
        break
    if any(tuple(words[k:k + len(f)]) == f for f in forms if f not in WAKE_NEEDS_OI for k in range(len(words))):
        return False, "third_person", ""      # có nhắc "robot" nhưng không phải gọi ở đầu câu
    return False, "no_wake", ""


@dataclass(frozen=True)
class Heard:
    accept: bool
    reason: str
    text: str

    @property
    def reason_vi(self) -> str:
        return REASON_VI.get(self.reason, self.reason)


def decide(text: str, *, wake_word: str, now: float, followup_until: float, owner: bool | None,
           is_stop: bool, is_command: bool, position: str = "start", is_robot_question: bool = False,
           followup_any: bool = False) -> Heard:
    """Quyết định một câu ASR. ``owner``: True/False theo Speaker ID, None = chưa đăng ký giọng (bỏ qua luật giọng chủ)."""
    text = str(text or "").strip()
    if is_stop:
        return Heard(True, "stop", text)
    if position == "any":
        called = not _wake_forms(wake_word) or any(
            tuple(plain_tokens(text)[k:k + len(f)]) == f
            for f in _wake_forms(wake_word) for k in range(len(plain_tokens(text))))
        reason = "wake" if called else "no_wake"
    else:
        called, reason, _rest = addressed(text, wake_word)
    if not called:
        if now <= followup_until:
            # ADR-161: trong cửa sổ nói tiếp nhận lệnh robot HOẶC câu hỏi thuộc miền robot; chuyện phiếm vẫn bỏ.
            if not (is_command or is_robot_question or followup_any):   # ADR-162: followup_any ⇒ nhận mọi câu
                return Heard(False, "followup_not_command", text)
            reason = "followup"
        else:
            return Heard(False, reason, text)
    if owner is False and is_command:
        return Heard(False, "not_owner", text)
    return Heard(True, reason, text)
