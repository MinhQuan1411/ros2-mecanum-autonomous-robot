"""ADR-157: đăng ký giọng đo ồn nền + loại mẫu chỉ có ồn; VAD tự nâng ngưỡng khi ồn nền > min_rms."""
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(PKG / "scripts"))

from mecanum_ai.voice_vad import FRAME, SAMPLE_RATE, Segmenter, VadConfig  # noqa: E402


def test_threshold_follows_room_noise():
    import enroll_speaker as es
    noise = es.noise_floor([0.007] * 40 + [0.0071] * 10)
    assert abs(es.speech_threshold(noise) - 0.021) < 0.001
    assert es.speech_threshold(0.0001) == 0.004


def test_noise_only_sample_is_rejected():
    import enroll_speaker as es
    thr = es.speech_threshold(0.007)
    ok, why = es.sample_ok({"duration_s": 3.0, "rms": 0.0074}, thr)
    assert not ok and "ồn" in why
    assert es.sample_ok({"duration_s": 1.5, "rms": 0.15}, thr)[0]
    assert not es.sample_ok({"duration_s": 0.3, "rms": 0.15}, thr)[0]
    assert not es.sample_ok({"duration_s": 1.5, "rms": 0.045}, thr, median_rms=0.2)[0]


def test_outlier_embedding_found():
    import enroll_speaker as es
    good = [np.array([1.0, 0.05 * i, 0.0], np.float32) for i in range(6)]
    bad = np.array([0.0, 0.0, 1.0], np.float32)
    assert es.outliers(good + [bad]) == [6]
    assert es.outliers(good) == []


def test_enter_buffer_flushed_before_each_prompt():
    src = (PKG / "scripts" / "enroll_speaker.py").read_text(encoding="utf-8")
    assert "tcflush" in src and "_flush_stdin()" in src


def _feed(seg, x):
    out = []
    for i in range(0, len(x) - FRAME + 1, FRAME):
        a = seg.push(x[i:i + FRAME])
        if a is not None:
            out.append(len(a) / SAMPLE_RATE)
    return out


def test_vad_raises_threshold_after_noise_segment():
    rng = np.random.default_rng(0)
    seg = Segmenter(VadConfig(min_rms=0.004, ratio=3.0))
    noise = (rng.standard_normal(int(12 * SAMPLE_RATE)) * 0.007).astype(np.float32)
    speech = (rng.standard_normal(int(1.5 * SAMPLE_RATE)) * 0.1).astype(np.float32)
    tail = (rng.standard_normal(int(2 * SAMPLE_RATE)) * 0.007).astype(np.float32)
    out = _feed(seg, np.concatenate([noise, speech, tail]))
    assert seg.threshold > 0.015
    assert out[-1] < 3.0                      # câu nói thật được cắt gọn, không còn đoạn 10 s


def test_vad_loud_continuous_speech_does_not_raise_threshold():
    rng = np.random.default_rng(1)
    seg = Segmenter(VadConfig(min_rms=0.004, ratio=3.0, max_s=3.0))
    loud = (rng.standard_normal(int(7 * SAMPLE_RATE)) * 0.08).astype(np.float32)
    _feed(seg, loud)
    assert seg.threshold < 0.01
