"""Hands-free microphone capture: listens continuously, cuts out each phrase you say, hands it over as one clip.

Runs the audio callback on PortAudio's thread and only talks to the UI through Qt signals (queued, thread-safe).
"""
from __future__ import annotations

import collections
import time

import numpy as np
import sounddevice as sd
import webrtcvad
from PySide6.QtCore import QObject, Signal

SR = 16000
FRAME = 480                       # 30 ms
START_FRAMES = 5                  # of the last 8 frames voiced -> a phrase has started
END_SILENCE = 18                  # 540 ms of quiet -> the phrase is over
MAX_FRAMES = 100                  # 3 s: longer than any wake phrase
LONG_END_SILENCE = 50             # 1.5 s: reading a sentence includes pauses for breath/commas
LONG_MAX_FRAMES = 700             # 21 s
MIN_FRAMES = 8                    # 240 ms
PREROLL = 10                      # frames kept from before speech began


def db(x: np.ndarray) -> float:
    return 20 * np.log10(float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-9)


def input_devices() -> list[tuple[int, str]]:
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and not d["name"].lower().startswith(("monitor", "hdmi")):
            out.append((i, d["name"]))
    return out


class Recorder(QObject):
    level = Signal(float)         # dBFS of the latest frames, for the meter
    clip = Signal(object)         # float32 mono 16 kHz array of one phrase
    speaking = Signal(bool)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self._vad = webrtcvad.Vad(2)
        self._stream = None
        self._device = None
        self._floor_hist = collections.deque(maxlen=100)   # ~3 s of frame levels, to find the room's noise floor
        self._paused = True
        self._long = False
        self._ignore_until = 0.0
        self._reset()
        self._probe = None          # list collecting frame dB while a mic check runs

    def _reset(self):
        self._pre = collections.deque(maxlen=PREROLL)
        self._recent = collections.deque(maxlen=8)
        self._buf: list[np.ndarray] = []
        self._in_speech = False
        self._quiet = 0
        self._n = 0

    # ---- control (UI thread)
    def set_device(self, index):
        self._device = index
        if self._stream is not None:
            self.stop()
            self.start()

    def start(self):
        if self._stream is not None:
            return
        try:
            self._stream = sd.InputStream(samplerate=SR, channels=1, dtype="int16", blocksize=FRAME,
                                          device=self._device, callback=self._on_audio)
            self._stream.start()
        except Exception as e:                      # no mic, busy, permission
            self._stream = None
            self.failed.emit(f"Can't open the microphone: {e}")

    def stop(self):
        s, self._stream = self._stream, None
        if s is not None:
            try:
                s.stop()
                s.close()
            except Exception:
                pass
        self._reset()

    def set_long(self, long: bool):
        """Long mode (reading a sentence): wait through pauses, allow up to ~20 s."""
        self._long = long

    def set_paused(self, paused: bool):
        self._paused = paused
        self._reset()

    def hold(self, seconds: float):
        """Ignore the microphone for a moment (e.g. while a confirmation sound plays)."""
        self._ignore_until = time.monotonic() + seconds
        self._reset()

    def probe(self, seconds: float = 3.0) -> tuple[float, float]:
        """Blocking-free helper: start collecting; call finish_probe() later. Returns nothing."""
        self._probe = []

    def finish_probe(self) -> tuple[float, float]:
        """(noise floor dBFS, speech level dBFS) from the frames collected since probe()."""
        frames, self._probe = self._probe or [], None
        if len(frames) < 10:
            return -90.0, -90.0
        a = np.array(frames)
        return float(np.percentile(a, 20)), float(np.percentile(a, 95))

    # ---- audio thread
    def _on_audio(self, indata, frames, time_info, status):
        x = indata[:, 0]
        d = db(x.astype(np.float32) / 32768.0)
        if self._probe is not None:
            self._probe.append(d)
        self._n += 1
        if self._n % 3 == 0:
            self.level.emit(d)
        if self._paused or time.monotonic() < self._ignore_until:
            return
        self._floor_hist.append(d)
        floor = float(np.percentile(self._floor_hist, 20)) if len(self._floor_hist) >= 20 else -60.0
        voiced = self._vad.is_speech(x.tobytes(), SR) and d > max(-55.0, floor + 9.0)
        self._recent.append(voiced)
        frame = x.astype(np.float32) / 32768.0
        if not self._in_speech:
            self._pre.append(frame)
            if sum(self._recent) >= START_FRAMES:
                self._in_speech = True
                self._buf = list(self._pre)
                self._quiet = 0
                self.speaking.emit(True)
            return
        self._buf.append(frame)
        self._quiet = 0 if voiced else self._quiet + 1
        end, cap = (LONG_END_SILENCE, LONG_MAX_FRAMES) if self._long else (END_SILENCE, MAX_FRAMES)
        if self._quiet >= end or len(self._buf) >= cap:
            clip = np.concatenate(self._buf)
            n = len(self._buf)
            self._reset()
            self.speaking.emit(False)
            if n - self._quiet >= MIN_FRAMES:
                self.clip.emit(clip)
