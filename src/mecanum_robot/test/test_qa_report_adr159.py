"""ADR-159: tab Kiểm thử mục 6 — câu hỏi riêng robot: trả lời được / từ chối / không trả lời, chấm Đúng/Sai, CSV."""
import os

from mecanum_robot.report_metrics import (CommandRecord, QA_NO_ANSWER_S, looks_like_question, qa_rates, qa_status,
                                          qa_summary_text)


def rec(text, intent="", reply="", lat=None, correct=None, **kw):
    return CommandRecord(text, intent, reply, lat, correct, **kw)


def test_kind_by_reply_intent():
    assert rec("robot ơi phía trước có gì", "look", "Có một cái ghế").kind == "question"
    assert rec("pin còn bao nhiêu", "answer", "Pin 80 %").kind == "question"
    assert rec("robot ơi kể chuyện cười", "chat", "...").kind == "question"
    assert rec("thời tiết hôm nay", "off_topic", "Ngoài chuyên môn").kind == "question"
    assert rec("robot ơi đi đến điểm A", "goto", "Mình đi tới A").kind == "command"
    assert rec("robot tiến 20 cm", "move", "Đang thực hiện").kind == "command"


def test_unanswered_question_still_counts_as_question():
    assert rec("robot ơi phía trước có gì?").kind == "question"
    assert rec("robot ơi pin còn bao nhiêu", "error").kind == "question"
    assert rec("robot ơi đi đến điểm A").kind == "command"
    assert looks_like_question("robot ơi, cho tôi biết vị trí hiện tại")
    assert not looks_like_question("robot quay trái 90 độ")


def test_qa_status_states():
    assert qa_status(rec("a?", "answer", "ok", 1.0)) == "answered"
    assert qa_status(rec("a?", "off_topic", "không")) == "off_topic"
    assert qa_status(rec("a?", "error", "lỗi", status="error")) == "no_answer"
    asked = rec("a?", asked_at=100.0)
    assert qa_status(asked, now=110.0) == "pending"
    assert qa_status(asked, now=100.0 + QA_NO_ANSWER_S) == "no_answer"


def test_qa_rates_and_text():
    recs = [rec("phía trước có gì?", "look", "ghế", 2.0, True, source="voice"),
            rec("pin bao nhiêu?", "answer", "80 %", 1.0, False),
            rec("thời tiết?", "off_topic", "ngoài chuyên môn"),
            rec("đi đến A", "goto", "đi")]
    q = qa_rates(recs)
    assert (q["n"], q["answered"], q["off_topic"], q["judged"], q["correct"]) == (3, 2, 1, 2, 1)
    assert q["voice"] == 1 and q["voice_answered"] == 1
    txt = qa_summary_text(q)
    assert "trả lời được 66.7 % (2/3)" in txt and "đúng 50.0 % (1/2" in txt


def test_tab_splits_questions_and_ignores_thinking(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget
    from mecanum_robot.report_tab import ReportTabMixin
    app = QApplication.instance() or QApplication([])  # noqa: F841

    class Ros:
        latest_odom_raw_pose = (0.0, 0.0, 0.0)
        latest_odom_pose = (0.0, 0.0, 0.0)
        latency_probe = None
        last_odom_twist = (0.0, 0.0, 0.0)

    class W(ReportTabMixin, QMainWindow):
        def __init__(self):
            super().__init__()
            self.ros = Ros()
            self.motion_test_results = []
            self.motion_test_points = ()
            page = QWidget(); lay = QVBoxLayout(page)
            lay.addWidget(self.build_report_summary_box())
            for b in self.build_report_detail_boxes():
                lay.addWidget(b)
            self.setCentralWidget(page)

    w = W()
    w.on_report_ai_request("robot ơi phía trước có gì?")
    w.on_report_ai_reply({"say": "Mình đang nhìn camera…", "status": "thinking"})
    assert w.report_commands[0].reply == ""
    w.on_report_ai_reply({"say": "Có một cái ghế.", "status": "ok", "intent": "look", "latency_s": 1.5})
    w.on_report_ai_request("robot ơi đi đến điểm A")
    w.on_report_ai_reply({"say": "Mình đi tới A", "status": "ok", "intent": "goto", "latency_s": 0.1})
    w.refresh_report()
    assert w.report_qa_table.rowCount() == 1 and w.report_cmd_table.rowCount() == 1
    assert w.report_qa_table.item(0, 3).text() == "Trả lời"
    w.report_qa_table.selectRow(0)
    w.mark_selected_questions(True)
    assert w.report_commands[0].correct is True and w.report_commands[1].correct is None
    md, csvs = w.build_report_markdown()
    assert "6_hoi_dap.csv" in csvs and "phía trước có gì" in csvs["6_hoi_dap.csv"]
    assert "phía trước có gì" not in csvs["5_lenh.csv"] and "đi đến điểm A" in csvs["5_lenh.csv"]
    w.clear_question_records()
    assert [c.kind for c in w.report_commands] == ["command"]
