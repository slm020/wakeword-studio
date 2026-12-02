"""Your own recordings: saving, sessions, and which sessions are kept back for testing."""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import yaml

from . import audio as A
from .config import Project, slugify

KINDS = {
    "wake": "The wake word",
    "negative": "Near-misses / normal talk (must NOT wake it)",
    "reference": "Reading a sentence (for voice cloning)",
}

# Read aloud for the voice-cloning reference (5-10 seconds each).
REFERENCE_SENTENCES = [
    "The weather turned cold last night, so I put the kettle on and found a warm jumper.",
    "Could you remind me to call the garage tomorrow morning about the car's brakes?",
    "We walked the dogs along the river and stopped at the little bakery near the bridge.",
    "Please turn the lights down in the living room and play something quiet.",
    "I'm going to the gym after work, then I'll cook pasta with garlic and spinach.",
    "The train was delayed by twenty minutes, which is about what I expected.",
    "My phone battery is nearly flat, so I'll charge it before we leave.",
    "It's been a busy week, but the weekend should be calm and sunny.",
]

# Shown while recording the wake word, to get natural variety.
WAKE_PROMPTS = [
    "Say it normally, at your usual distance",
    "Say it quickly, like you're in a hurry",
    "Say it slowly and clearly",
    "Say it quietly",
    "Say it louder, from across the room",
    "Say it tired / mumbled",
    "Say it like a question",
    "Say it while the TV or music is on",
    "Say it while walking past",
    "Say it with your head turned away",
]


def rec_dir(p: Project) -> Path:
    return p.path("recordings")


def save_recording(p: Project, kind: str, session: str, audio: np.ndarray, sr: int, speaker: str = "",
                   text: str = "") -> dict:
    """Store one recording (any rate/channels), trimmed, as 16 kHz mono. Returns quality info."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {list(KINDS)}")
    a = A.to_mono_16k(audio, sr)
    if kind != "reference":
        a = A.trim(a)
    q = A.quality(a)
    sess = slugify(session or "default")
    who = slugify(speaker or "me")
    path = rec_dir(p) / kind / sess / f"{who}_{time.strftime('%Y%m%d-%H%M%S')}_{random.randint(0, 999):03d}.wav"
    A.save(path, a)
    if text:
        path.with_suffix(".txt").write_text(text.strip() + "\n")
    q["path"] = str(path)
    return q


def import_files(p: Project, kind: str, session: str, files: list, speaker: str = "", text: str = "") -> list:
    out = []
    for f in files:
        a = A.load(f)
        out.append(save_recording(p, kind, session, a, A.SR, speaker, text))
    return out


def sessions(p: Project) -> list[dict]:
    rows = []
    hold = holdout_sessions(p)
    for kind in KINDS:
        base = rec_dir(p) / kind
        if not base.exists():
            continue
        for s in sorted(d for d in base.iterdir() if d.is_dir()):
            n = len(list(s.glob("*.wav")))
            if n:
                rows.append({"kind": kind, "session": s.name, "clips": n,
                             "testing": f"{kind}/{s.name}" in hold})
    return rows


def holdout_sessions(p: Project) -> set:
    f = rec_dir(p) / "holdout.yaml"
    if f.exists():
        return set(yaml.safe_load(f.read_text()) or [])
    return set()


def set_holdout(p: Project, keys: list[str]) -> None:
    f = rec_dir(p) / "holdout.yaml"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(yaml.safe_dump(sorted(set(keys))))


def split(p: Project) -> dict:
    """Split recordings into training and testing.

    Whole sessions are held out (clips from one sitting are near-copies, so a random split would leak).
    If you never chose test sessions and have several wake-word sessions, the newest one is held out.
    With only one session, every 5th clip is held out and the result says the test is optimistic.
    """
    hold = holdout_sessions(p)
    out = {"train_wake": [], "test_wake": [], "train_negative": [], "test_negative": [], "reference": [],
           "note": ""}
    for kind in ("wake", "negative"):
        base = rec_dir(p) / kind
        sess = sorted((d for d in base.iterdir() if d.is_dir() and any(d.glob("*.wav"))),
                      key=lambda d: d.stat().st_mtime) if base.exists() else []
        chosen = [d for d in sess if f"{kind}/{d.name}" in hold]
        if not chosen and len(sess) >= 2 and not any(k.startswith(kind + "/") for k in hold):
            chosen = [sess[-1]]
            hold.add(f"{kind}/{sess[-1].name}")
            set_holdout(p, list(hold))   # fixed from now on, so adding clips later can't move the test set
            if kind == "wake":
                out["note"] += f"Testing on your newest wake-word session '{sess[-1].name}' (choose others in Record). "
        for d in sess:
            files = sorted(d.glob("*.wav"))
            if d in chosen:
                out[f"test_{kind}"] += files
            elif len(sess) == 1 and not chosen and kind == "wake" and len(files) >= 10:
                out[f"test_{kind}"] += files[4::5]
                out[f"train_{kind}"] += [f for i, f in enumerate(files) if i % 5 != 4]
                out["note"] += ("Only one wake-word session: testing on every 5th clip from it, so the real-voice "
                                "score will look better than it is. Record a second session (another room or "
                                "distance) for an honest test. ")
            else:
                out[f"train_{kind}"] += files
    ref = rec_dir(p) / "reference"
    for d in (sorted(x for x in ref.iterdir() if x.is_dir()) if ref.exists() else []):
        if f"reference/{d.name}" not in hold:
            out["reference"] += sorted(d.glob("*.wav"))
    return out
