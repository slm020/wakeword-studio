"""Optional: teach the wake word to ignore TV and films, using videos you own. Runs in the train environment.

Recipe that cut TV false wake-ups about 4x at the same recall in testing (weight 2, TV also behind the wake word):
  1. take one random 15 min chunk from each of up to 90 titles in your video folder, every 5th title held back
     for testing only
  2. training titles -> 5 s negative features, twice: clean and with a random room echo (a speaker hearing the TV
     across the room)  -> negative_datasets/tv
  3. training titles -> 30 s wav pieces mixed BEHIND the wake word clips, so the model does not learn
     "background talking = no" and go deaf in noise  -> tv_bg/
  4. held-out titles -> negative_datasets/tv_eval (TV false wake-ups per hour in the test results)

Nothing leaves your machine. Needs ffmpeg/ffprobe.
"""
from __future__ import annotations

import random
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .config import DATA

EXT = {".mkv", ".mp4", ".avi", ".m4v", ".mov", ".webm", ".ts", ".wmv"}
CHUNK_S = 900
SR = 16000


def _videos(root: Path) -> list[Path]:
    """One video per folder (largest file), so a series with 100 episodes doesn't crowd out everything else."""
    best: dict[Path, Path] = {}
    for p in root.rglob("*"):
        if p.suffix.lower() in EXT and p.is_file() and not re.search(r"sample|trailer", p.name, re.I):
            cur = best.get(p.parent)
            if cur is None or p.stat().st_size > cur.stat().st_size:
                best[p.parent] = p
    return sorted(best.values())


def _duration(p: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def _load(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16)


def extract(videos: str, titles: int = 90, seed: int = 1) -> tuple[list[Path], list[Path]]:
    """Step 1: audio chunks -> DATA/tv_audio/{train,eval}/*.flac"""
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise SystemExit("ffmpeg and ffprobe are needed for the TV step: install ffmpeg first")
    root = Path(videos).expanduser()
    found = _videos(root)
    if len(found) < 5:
        raise SystemExit(f"Found only {len(found)} videos under {root}: need at least 5 (ideally 50+ different titles)")
    rng = random.Random(seed)
    rng.shuffle(found)
    out = DATA / "tv_audio"
    shutil.rmtree(out, ignore_errors=True)
    train, ev = [], []
    for i, p in enumerate(found):
        if len(train) + len(ev) >= titles:
            break
        d = _duration(p)
        if d < CHUNK_S + 60:
            continue
        start = rng.uniform(0.1 * d, max(0.1 * d, 0.85 * d - CHUNK_S))
        held = (len(train) + len(ev)) % 5 == 0
        dest = out / ("eval" if held else "train") / f"{len(train) + len(ev):03d}.flac"
        dest.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(int(start)), "-i", str(p), "-t", str(CHUNK_S),
                            "-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-sample_fmt", "s16", str(dest)])
        if r.returncode == 0 and dest.exists():
            (ev if held else train).append(dest)
        print(f"PROGRESS TV audio {len(train) + len(ev)}/{titles}", flush=True)
    if not train or not ev:
        raise SystemExit("Not enough usable videos (each needs an audio track and to be over 16 minutes long)")
    print(f"{len(train)} titles for training, {len(ev)} held back for testing", flush=True)
    return train, ev


def _room(a: np.ndarray, rirs: list[Path], rng: random.Random) -> np.ndarray:
    import scipy.io.wavfile
    import scipy.signal
    _, ir = scipy.io.wavfile.read(rng.choice(rirs))
    ir = ir.astype(np.float32)
    ir = ir if ir.ndim == 1 else ir[:, 0]
    y = scipy.signal.fftconvolve(a.astype(np.float32), ir / (np.abs(ir).max() + 1e-9))[: len(a)]
    y *= (np.abs(a).max() + 1) / (np.abs(y).max() + 1e-9) * rng.uniform(0.3, 1.0)
    return np.clip(y, -32768, 32767).astype(np.int16)


def build(train: list[Path], ev: list[Path]) -> None:
    """Steps 2-4: features + backgrounds."""
    from microwakeword.audio.audio_utils import generate_features_for_clip
    from mmap_ninja.ragged import RaggedMmap

    rirs = sorted((DATA / "mit_rirs").glob("*.wav"))
    if not rirs:
        raise SystemExit("Room echoes (mit_rirs) are missing: download the shared datasets first")
    rng = random.Random(4)

    def entries(aug, seconds=5):
        n = SR * seconds
        for f in train:
            a = _load(f)
            for i in range(0, len(a) - n, n):
                seg = a[i:i + n]
                if np.abs(seg).max() < 200:      # digital silence
                    continue
                yield generate_features_for_clip(aug(seg) if aug else seg, step_ms=10)

    neg = DATA / "negative_datasets"
    for name, aug in (("tv_clean", None), ("tv_room", lambda s: _room(s, rirs, rng))):
        out = neg / "tv" / "training" / f"{name}_mmap"
        shutil.rmtree(out, ignore_errors=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"Building TV features ({name})...", flush=True)
        RaggedMmap.from_generator(out_dir=str(out), sample_generator=entries(aug), batch_size=200, verbose=False)

    out = neg / "tv_eval" / "testing_ambient" / "tv_eval_mmap"
    shutil.rmtree(out, ignore_errors=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    RaggedMmap.from_generator(out_dir=str(out), batch_size=1, verbose=False,
                              sample_generator=(generate_features_for_clip(_load(f), step_ms=10) for f in ev))

    bg = DATA / "tv_bg"
    shutil.rmtree(bg, ignore_errors=True)
    bg.mkdir(parents=True)
    print("Cutting TV backgrounds...", flush=True)
    for f in train:               # training titles only: the held-out ones stay unseen
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(f), "-f", "segment", "-segment_time", "30",
                        "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(bg / f"{f.stem}_%03d.wav")], check=True)
    print("TV audio ready.", flush=True)


def prepare(videos: str, titles: int = 90) -> None:
    train, ev = extract(videos, titles)
    build(train, ev)
