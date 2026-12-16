"""Phone microphone over Wi-Fi (IP Webcam /audio.wav) for boards without a mic."""

import io
import os
import struct
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from voice_engine import (  # noqa: E402
    HttpWavInputStream,
    LinearResampler,
    VoiceEngine,
    is_url_microphone,
    parse_wav_stream_header,
)


def wav_header(sr, ch=1, bits=16, extra_chunk=False):
    fmt = struct.pack("<HHIIHH", 1, ch, sr, sr * ch * bits // 8, ch * bits // 8, bits)
    out = b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    if extra_chunk:
        out += b"LIST" + struct.pack("<I", 4) + b"INFO"
    return out + b"data" + struct.pack("<I", 0xFFFFFFFF)


def tone(sr, seconds, freq=440.0, amp=0.5):
    t = np.arange(int(sr * seconds)) / sr
    return (amp * np.sin(2 * np.pi * freq * t) * 32767).astype("<i2").tobytes()


class _Resp(io.BytesIO):
    def __init__(self, data, chunk=None):
        super().__init__(data)
        self.chunk = chunk

    def read(self, n=-1):
        if self.chunk and n and n > self.chunk:
            n = self.chunk
        time.sleep(0.0005)
        return super().read(n)


def test_header_parsing_with_extra_chunk():
    stream = io.BytesIO(wav_header(44100, 2, extra_chunk=True) + b"\x00\x00\x00\x00")
    assert parse_wav_stream_header(stream.read) == (44100, 2, 16)
    assert stream.read() == b"\x00\x00\x00\x00"  # stops exactly at the audio data
    with pytest.raises(ValueError):
        parse_wav_stream_header(io.BytesIO(b"<html>not audio</html>" * 3).read)


def test_streaming_resampler_matches_rate_and_pitch():
    src = np.sin(2 * np.pi * 440 * np.arange(44100) / 44100).astype(np.float32)
    r = LinearResampler(44100, 16000)
    out = np.concatenate([r.process(src[i:i + 1000]) for i in range(0, src.size, 1000)])
    assert abs(out.size - 16000) <= 2
    zero_cross = np.sum(np.diff(np.signbit(out).astype(int)) != 0)
    assert abs(zero_cross / 2 - 440) <= 3  # still a 440 Hz tone after resampling


def test_http_wav_stream_delivers_16k_audio_then_reports_end():
    payload = wav_header(44100, 1) + tone(44100, 1.0)
    got = []
    stream = HttpWavInputStream(
        "http://10.0.0.5:8080/audio.wav", 16000, 1280,
        callback=lambda data, n, t, s: got.append(data[:, 0].copy()),
        urlopen=lambda url, timeout: _Resp(payload, chunk=4096),
    )
    with stream:
        deadline = time.time() + 5
        while stream.failed is None and time.time() < deadline:
            time.sleep(0.01)
    audio = np.concatenate(got)
    assert stream.source_samplerate == 44100
    assert abs(audio.size - 16000) <= 3
    assert 0.45 < float(np.abs(audio).max()) < 0.55
    assert isinstance(stream.failed, EOFError)  # end of stream is reported so Jarvis reconnects


def test_stereo_odd_chunks_are_reassembled():
    stereo = np.zeros((8000, 2), dtype="<i2")
    stereo[:, 0] = 16000
    stereo[:, 1] = 16000
    payload = wav_header(16000, 2) + stereo.tobytes()
    got = []
    stream = HttpWavInputStream(
        "http://x/audio.wav", 16000, 1280,
        callback=lambda data, n, t, s: got.append(data[:, 0].copy()),
        urlopen=lambda url, timeout: _Resp(payload, chunk=1001),  # splits samples mid-frame
    )
    with stream:
        deadline = time.time() + 5
        while stream.failed is None and time.time() < deadline:
            time.sleep(0.01)
    audio = np.concatenate(got)
    assert audio.size == 8000 and np.allclose(audio, 16000 / 32768.0)


def test_voice_engine_uses_phone_stream_for_url_mic():
    assert is_url_microphone("http://10.1.2.3:8080/audio.wav")
    assert not is_url_microphone("auto") and not is_url_microphone(3)
    ve = VoiceEngine(wake_engine="vosk", microphone="http://10.1.2.3:8080/audio.wav")
    s = ve._open_input_stream({"index": "phone", "name": "http://10.1.2.3:8080/audio.wav"}, lambda *a: None)
    assert isinstance(s, HttpWavInputStream) and s.url.endswith("/audio.wav")


def test_mic_phone_option_builds_url_from_camera():
    import assistant

    assert assistant.phone_audio_url("http://10.136.120.184:8080/video") == "http://10.136.120.184:8080/audio.wav"
    assert assistant.resolve_phone_microphone("phone", "http://192.168.43.1:8080/video") == "http://192.168.43.1:8080/audio.wav"
    assert assistant.resolve_phone_microphone("PHONE", None) == "auto"
    assert assistant.resolve_phone_microphone(2, "http://x:8080/video") == 2
    assert assistant.resolve_phone_microphone("auto", "http://x:8080/video") == "auto"
