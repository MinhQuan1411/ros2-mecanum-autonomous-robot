#!/usr/bin/env python3
"""Đăng ký voiceprint cho Robot Mecanum (ADR-112/113) — chỉ lưu embedding, không lưu audio.

CÁCH DỄ (khuyến nghị) — hướng dẫn từng câu:

    ~/.venvs/mecanum_ai/bin/python src/mecanum_ai/scripts/enroll_speaker.py --guided

    → đo ồn nền, lần lượt hiện câu mẫu, nhấn Enter rồi nói; chỉ ghi khi nghe thấy giọng,
      câu hỏng/lệch giọng phải ghi lại đúng câu đó (ADR-157), cuối cùng lưu profile.

CÁCH CŨ — ghi liên tục (ít tin cậy hơn, VAD cắt 10 s/câu):

    ... enroll_speaker.py --seconds 40

Đăng ký từ WAV có sẵn (test / không cần micro):

    ... enroll_speaker.py --wav-dir /path/to/wav --out /tmp/profile.npz
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mecanum_ai.voice_audio import preprocess_audio  # noqa: E402
from mecanum_ai.voice_record import (record_fixed, select_microphone, speech_stats,  # noqa: E402
                                     trim_silence)
from mecanum_ai.voice_speaker import (DEFAULT_MIN_S, DEFAULT_MODEL, DEFAULT_PROFILE, DEFAULT_THRESHOLD,  # noqa: E402
                                      SpeakerEmbedder, cosine, save_profile)
from mecanum_ai.voice_vad import SAMPLE_RATE, normalize_audio  # noqa: E402

PROMPTS = [
    "Xin chào robot Mecanum.",
    "Phía trước robot có những vật gì?",
    "Tiến lên một mét rồi dừng lại.",
    "Quay trái chín mươi độ.",
    "Cho tôi biết vị trí hiện tại của robot.",
    "Robot hãy giới thiệu về các cảm biến đang dùng.",
    "Đi tới trạm sạc đi.",
    "Cảm ơn robot, tôi muốn hỏi thêm một câu.",
]


def _read_wav(path: Path):
    from scipy.io import wavfile
    rate, data = wavfile.read(str(path))
    x = np.asarray(data)
    if x.ndim > 1:
        x = x[:, 0]
    x = x.astype(np.float32)
    if np.issubdtype(np.asarray(data).dtype, np.integer):
        x /= max(1.0, float(np.iinfo(np.asarray(data).dtype).max))
    if rate != SAMPLE_RATE and x.size > 1:
        n = int(round(x.size * SAMPLE_RATE / float(rate)))
        x = np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x).astype(np.float32)
    return x


# ADR-157: ngưỡng cố định 0.004 thấp hơn ồn nền phòng (~0.007) nên mẫu chỉ có ồn vẫn "OK".
NOISE_RATIO = 3.0
MIN_SPEECH_S = 0.6
WAIT_SPEECH_S = 6.0
MAX_SPEECH_S = 6.0
OUTLIER_SIM = 0.55


def noise_floor(levels) -> float:
    """Ồn nền = trung vị mức RMS các khung lúc im lặng."""
    x = np.asarray(levels, dtype=np.float64).reshape(-1)
    return float(np.median(x)) if x.size else 0.0


def speech_threshold(noise: float, min_rms: float = 0.004) -> float:
    return float(max(min_rms, NOISE_RATIO * float(noise)))


def sample_ok(stats: dict, threshold: float, median_rms: float = 0.0):
    """(ok, lý do) — loại mẫu ngắn, mẫu chỉ có ồn, mẫu nhỏ bất thường so với các câu đã đạt."""
    if stats.get("duration_s", 0.0) < MIN_SPEECH_S:
        return False, "quá ngắn / chưa nghe thấy"
    rms = float(stats.get("rms", 0.0))
    if rms < 2.0 * threshold:
        return False, "chỉ có tiếng ồn nền"
    if median_rms > 0 and rms < 0.3 * median_rms:
        return False, "nhỏ hơn hẳn các câu khác"
    return True, "OK"


def outliers(embs, thr: float = OUTLIER_SIM):
    """Chỉ số các embedding lệch xa giọng trung bình (thường là mẫu lẫn ồn/người khác)."""
    if len(embs) < 2:
        return []
    mean = np.mean(np.stack(embs), axis=0)
    return [i for i, e in enumerate(embs) if cosine(e, mean) < thr]


def _flush_stdin() -> None:
    """Xả phím Enter thừa để câu sau không tự bắt đầu ghi."""
    try:
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:
        pass


def _record_utterance(mic, gain: float, threshold: float):
    """Chờ người nói (≤ WAIT_SPEECH_S) rồi ghi tới khi ngừng nói (≤ MAX_SPEECH_S)."""
    from mecanum_ai.voice_vad import FRAME, Segmenter, VadConfig
    seg = Segmenter(VadConfig(min_rms=threshold, ratio=1e6, max_s=MAX_SPEECH_S, end_silence_s=0.6,
                              min_s=0.2, noise_alpha=0.0, adapt=False))
    wait_frames = int(WAIT_SPEECH_S * SAMPLE_RATE / FRAME)
    total = int((WAIT_SPEECH_S + MAX_SPEECH_S) * SAMPLE_RATE / FRAME)
    with mic.recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=FRAME) as rec:
        for k in range(total):
            frame = np.asarray(rec.record(numframes=FRAME)[:, 0], dtype=np.float32)
            if gain != 1.0:
                frame = np.clip(frame * gain, -1.0, 1.0)
            audio = seg.push(frame)
            if audio is not None:
                return audio
            if not seg.active and k >= wait_frames:
                return None
    return seg.flush()


def _measure_noise(mic, gain: float, min_rms: float) -> float:
    from mecanum_ai.voice_record import frame_levels
    print("Giữ im lặng 2 giây để đo tiếng ồn nền…")
    raw = record_fixed(mic, 1.5, gain)
    noise = noise_floor(frame_levels(raw))
    thr = speech_threshold(noise, min_rms)
    print(f"  ồn nền rms={noise:.4f} ⇒ ngưỡng tiếng nói {thr:.4f}\n")
    return thr


def _ask_one(mic, name_idx: str, prompt: str, gain: float, thr: float, median_rms: float, max_tries: int):
    for attempt in range(1, max_tries + 1):
        _flush_stdin()
        print(f"{name_idx}" + (f" (lần {attempt})" if attempt > 1 else "") + f': "{prompt}"')
        input("  Nhấn Enter, rồi nói ngay… ")
        print("  đang nghe…", flush=True)
        audio = _record_utterance(mic, gain, thr)
        if audio is None:
            print("  -> Chưa nghe thấy — nói lại câu này.")
            continue
        speech = trim_silence(audio, min_rms=thr)
        st = speech_stats(speech, min_rms=thr)
        ok, why = sample_ok(st, thr, median_rms)
        print(f"  -> {st['duration_s']:.2f}s tiếng | rms={st['rms']:.4f} | {why}")
        if ok:
            return speech, float(st["rms"])
        print("     Nói gần micro hơn / to rõ hơn, rồi thử lại câu này.")
    return None, 0.0


def _guided_samples(samples: int, sample_seconds: float, gain: float, device: str, index: int,
                    min_s: float, min_rms: float, max_tries: int):
    """Thu từng câu có hướng dẫn (ADR-157): đo ồn nền, chờ tiếng nói, câu hỏng ghi lại đúng câu đó."""
    mic, name = select_microphone(device, index)
    print(f"Micro: {name} | cần {samples} câu")
    print("Mỗi câu: nhấn Enter rồi nói ngay. Ctrl+C để dừng.\n")
    thr = _measure_noise(mic, gain, min_rms)
    kept, levels, prompts = [], [], []
    for i in range(samples):
        prompt = PROMPTS[i % len(PROMPTS)]
        median_rms = float(np.median(levels)) if levels else 0.0
        speech, lvl = _ask_one(mic, f"Câu {i + 1}/{samples}", prompt, gain, thr, median_rms, max_tries)
        if speech is not None:
            kept.append(speech)
            levels.append(lvl)
            prompts.append(prompt)
    _guided_samples.ctx = {"mic": mic, "gain": gain, "thr": thr, "levels": levels,
                           "prompts": prompts, "max_tries": max_tries}
    return kept, name


def _continuous_samples(seconds: float, gain: float, device: str, index: int):
    """Ghi liên tục, cắt câu bằng VAD (cách cũ)."""
    from mecanum_ai.voice_vad import FRAME, Segmenter, VadConfig
    mic, name = select_microphone(device, index)
    seg = Segmenter(VadConfig(min_rms=0.004, ratio=2.5, max_s=6.0))
    out = []
    total = int(max(1.0, seconds) * SAMPLE_RATE / FRAME)
    print(f"Micro: {name} | nói 6–10 câu trong {seconds:.0f}s…")
    with mic.recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=FRAME) as rec:
        for _ in range(total):
            frame = np.asarray(rec.record(numframes=FRAME)[:, 0], dtype=np.float32)
            if gain != 1.0:
                frame = np.clip(frame * gain, -1.0, 1.0)
            audio = seg.push(frame)
            if audio is not None:
                out.append(audio)
                print(f"  câu {len(out)}: {len(audio) / SAMPLE_RATE:.2f}s")
    tail = seg.flush()
    if tail is not None:
        out.append(tail)
        print(f"  câu {len(out)}: {len(tail) / SAMPLE_RATE:.2f}s")
    return out, name


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_PROFILE))
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--guided", action="store_true", help="thu từng câu có hướng dẫn (khuyến nghị)")
    ap.add_argument("--samples", type=int, default=8, help="số câu ở chế độ --guided")
    ap.add_argument("--sample-seconds", type=float, default=3.0, help="giây ghi mỗi câu")
    ap.add_argument("--seconds", type=float, default=40.0, help="chế độ ghi liên tục (cũ)")
    ap.add_argument("--min-s", type=float, default=DEFAULT_MIN_S)
    ap.add_argument("--min-rms", type=float, default=0.004)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--mic-device", default="")
    ap.add_argument("--mic-index", type=int, default=-1)
    ap.add_argument("--gain", type=float, default=2.0)
    ap.add_argument("--wav-dir", default="", help="đăng ký từ WAV thay vì micro")
    ap.add_argument("--min-samples", type=int, default=6)
    ap.add_argument("--max-tries", type=int, default=3, help="số lần nói lại mỗi câu")
    a = ap.parse_args(argv)

    if a.wav_dir:
        wavs = sorted(Path(a.wav_dir).expanduser().glob("*.wav"))
        if not wavs:
            print("Không có .wav trong --wav-dir")
            return 2
        audio = [_read_wav(p) for p in wavs]
        mic_name = f"wav:{a.wav_dir}"
        print(f"Đọc {len(audio)} WAV từ {a.wav_dir}")
    elif a.guided:
        audio, mic_name = _guided_samples(a.samples, a.sample_seconds, max(0.1, min(20.0, a.gain)),
                                          a.mic_device, a.mic_index, a.min_s, a.min_rms,
                                          max(1, a.max_tries))
    else:
        audio, mic_name = _continuous_samples(a.seconds, max(0.1, min(20.0, a.gain)),
                                               a.mic_device, a.mic_index)

    clean = [preprocess_audio(normalize_audio(x), SAMPLE_RATE) for x in audio
             if len(x) / SAMPLE_RATE >= a.min_s]
    if len(clean) < a.min_samples:
        print(f"Chỉ có {len(clean)} câu ≥ {a.min_s}s; cần ≥ {a.min_samples}. "
              f"Nói chậm/rõ hơn hoặc dùng --guided để thu từng câu.")
        return 2

    embedder = SpeakerEmbedder(a.model)
    embs = []
    for i, x in enumerate(clean, 1):
        e = embedder.embed(x, SAMPLE_RATE)
        if np.linalg.norm(e) > 1e-6:
            embs.append(e)
        print(f"  embedding {i}/{len(clean)}: {len(e)} chiều")
    if len(embs) < a.min_samples:
        print(f"Chỉ tạo được {len(embs)} embedding hợp lệ; cần ≥ {a.min_samples}.")
        return 2
    ctx = getattr(_guided_samples, "ctx", None) if a.guided else None
    for _round in range(2 if ctx and len(embs) == len(clean) else 0):
        bad = outliers(embs)
        if not bad:
            break
        print(f"Câu lệch giọng trung bình: {', '.join(str(i + 1) for i in bad)} — ghi lại các câu này.")
        for i in bad:
            median_rms = float(np.median(ctx["levels"])) if ctx["levels"] else 0.0
            speech, _lvl = _ask_one(ctx["mic"], f"Ghi lại câu {i + 1}", ctx["prompts"][i], ctx["gain"],
                                    ctx["thr"], median_rms, ctx["max_tries"])
            if speech is None or len(speech) / SAMPLE_RATE < a.min_s:
                continue
            e = embedder.embed(preprocess_audio(normalize_audio(speech), SAMPLE_RATE), SAMPLE_RATE)
            if np.linalg.norm(e) > 1e-6:
                embs[i] = e
    # Độ đồng nhất nội bộ: càng cao càng tốt; < 0.60 thường do thu lẫn tiếng/người khác.
    mean = np.mean(np.stack(embs), axis=0)
    sims = [cosine(e, mean) for e in embs]
    meta = {"model": str(Path(a.model).expanduser()), "mic": mic_name,
            "threshold": float(a.threshold), "min_s": float(a.min_s),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "samples": len(embs),
            "mode": "guided" if a.guided else ("wav" if a.wav_dir else "continuous"),
            "consistency_mean": round(float(np.mean(sims)), 4), "consistency_min": round(float(np.min(sims)), 4)}
    path = save_profile(a.out, embs, meta)
    print(f"Đã lưu {path} | consistency mean={meta['consistency_mean']:.3f} min={meta['consistency_min']:.3f}")
    if meta["consistency_min"] < 0.60:
        print("CẢNH BÁO: độ đồng nhất thấp — nên đăng ký lại ở phòng yên tĩnh, gần micro.")
    else:
        print("Profile tốt: các câu đều cùng một giọng.")
    print(f"Kiểm tra nhanh: scripts/test_speaker.py --profile {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
