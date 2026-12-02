"""Audio helpers shared by every step (no TensorFlow / PyTorch imports)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000


def to_mono_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    """Any shape / rate / dtype -> float32 mono 16 kHz in [-1, 1]."""
    a = np.asarray(audio)
    if a.dtype.kind == "i":
        a = a.astype(np.float32) / float(np.iinfo(a.dtype).max + 1)
    elif a.dtype.kind == "u":
        info = np.iinfo(a.dtype)
        a = (a.astype(np.float32) - (info.max + 1) / 2) / ((info.max + 1) / 2)
    a = a.astype(np.float32)
    if a.ndim == 2:
        # (samples, channels) or (channels, samples)
        a = a.mean(axis=1) if a.shape[0] >= a.shape[1] else a.mean(axis=0)
    if sr != SR:
        import librosa
        a = librosa.resample(a, orig_sr=sr, target_sr=SR)
    return np.clip(a, -1.0, 1.0)


def load(path) -> np.ndarray:
    try:
        a, sr = sf.read(str(path), always_2d=False)
    except Exception:
        import librosa  # mp3/m4a/webm etc. via audioread/ffmpeg
        a, sr = librosa.load(str(path), sr=None, mono=False)
        if a.ndim == 2:
            a = a.T
    return to_mono_16k(a, sr)


def save(path, audio: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    a = np.clip(np.asarray(audio, dtype=np.float32), -1, 1)
    sf.write(str(path), (a * 32767).astype(np.int16), SR, subtype="PCM_16")


def trim(audio: np.ndarray, pad_s: float = 0.15, rel_db: float = -35.0) -> np.ndarray:
    """Cut leading/trailing silence, keeping a little padding (energy based, robust to room noise)."""
    if len(audio) < SR // 10:
        return audio
    frame = 320  # 20 ms
    n = len(audio) // frame
    rms = np.sqrt(np.mean(audio[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    voiced = np.where(db > db.max() + rel_db)[0]
    if len(voiced) == 0:
        return audio
    pad = int(pad_s * SR)
    start = max(0, voiced[0] * frame - pad)
    end = min(len(audio), (voiced[-1] + 1) * frame + pad)
    return audio[start:end]


def quality(audio: np.ndarray) -> dict:
    """Simple checks for a recording: length, loudness, clipping."""
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0
    clipped = float(np.mean(np.abs(audio) > 0.99)) if len(audio) else 0.0
    problems = []
    dur = len(audio) / SR
    if dur < 0.3:
        problems.append("too short")
    if dur > 4.0:
        problems.append("long: say just the phrase")
    if peak < 0.03:
        problems.append("very quiet")
    if clipped > 0.001:
        problems.append("clipping (too loud)")
    return {"seconds": round(dur, 2), "peak": round(peak, 3), "rms_db": round(20 * np.log10(rms + 1e-9), 1),
            "problems": problems}


def mix_at_snr(clip: np.ndarray, noise: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Mix background noise under a clip at the given signal-to-noise ratio."""
    if len(noise) < len(clip):
        noise = np.tile(noise, int(np.ceil(len(clip) / max(1, len(noise)))) + 1)
    start = rng.integers(0, len(noise) - len(clip) + 1)
    n = noise[start:start + len(clip)]
    ps = np.mean(clip ** 2) + 1e-12
    pn = np.mean(n ** 2) + 1e-12
    n = n * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    out = clip + n
    peak = np.max(np.abs(out))
    return out / peak * 0.9 if peak > 0.99 else out


def wavs(folder) -> list[Path]:
    folder = Path(folder)
    return sorted(folder.rglob("*.wav")) if folder.exists() else []
