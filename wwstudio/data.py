"""Shared datasets (downloaded once, used by every project). Runs in the train environment.

  mit_rirs/            room echoes (impulse responses)                     ~ 30 MB
  fma_16k/             music, mixed under clips as background              ~ 600 MB
  audioset_16k/        everyday sounds, mixed under clips                  ~ 1 GB
  negative_datasets/   real speech, chatter and noise that must NOT wake    ~ 20 GB
                       it (pre-computed features by the microWakeWord author)
"""
from __future__ import annotations

import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from . import audio as A
from .config import DATA

NEGATIVE_SETS = ["speech", "dinner_party", "no_speech", "dinner_party_eval"]
PARTS = ["rirs", "background", "negatives"]


def status() -> dict:
    def n_wavs(name):
        d = DATA / name
        return len(list(d.glob("*.wav"))) if d.exists() else 0
    neg = {s: (DATA / "negative_datasets" / s).exists() for s in NEGATIVE_SETS}
    return {"room echoes (mit_rirs)": n_wavs("mit_rirs"), "music (fma_16k)": n_wavs("fma_16k"),
            "sounds (audioset_16k)": n_wavs("audioset_16k"),
            "negative speech/chatter/noise": ", ".join(k for k, v in neg.items() if v) or "missing",
            "folder": str(DATA)}


def ready() -> list[str]:
    """What is still missing for training (empty list = ready)."""
    missing = []
    if not list((DATA / "mit_rirs").glob("*.wav")):
        missing.append("room echoes")
    if not background_dirs():
        missing.append("background audio")
    if not (DATA / "negative_datasets" / "dinner_party_eval").exists():
        missing.append("negative datasets")
    return missing


def tv_available() -> bool:
    """TV / film dialogue negatives (and held-out test set) are linked or built."""
    return (DATA / "negative_datasets" / "tv").exists()


def tv_bg_dir() -> str | None:
    d = DATA / "tv_bg"
    return str(d) if d.exists() and any(d.glob("*.wav")) else None


def background_dirs() -> list[str]:
    return [str(DATA / d) for d in ("fma_16k", "audioset_16k", "background")
            if (DATA / d).exists() and any((DATA / d).glob("*.wav"))]


def link(existing: str) -> list[str]:
    """Use datasets you already downloaded (e.g. an old microWakeWord notebook folder) instead of downloading."""
    src = Path(existing).expanduser()
    DATA.mkdir(parents=True, exist_ok=True)
    done = []
    for name in ["mit_rirs", "fma_16k", "audioset_16k", "negative_datasets", "tv_bg"]:
        s, d = src / name, DATA / name
        if s.exists() and not d.exists():
            d.symlink_to(s.resolve(), target_is_directory=True)
            done.append(name)
    print("Linked:", ", ".join(done) or "nothing new", flush=True)
    return done


def _save_16k(raw: bytes, suffix: str, out: Path) -> None:
    import librosa
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(raw)
        tmp.flush()
        a, _ = librosa.load(tmp.name, sr=A.SR, mono=True)
    A.save(out, a)


def _done(folder: Path) -> Path:
    return folder / ".complete"


def download_rirs() -> None:
    import datasets
    out = DATA / "mit_rirs"
    if _done(out).exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    print("Downloading room echoes (MIT impulse responses)...", flush=True)
    ds = datasets.load_dataset("davidscripka/MIT_environmental_impulse_responses", split="train", streaming=True)
    ds = ds.cast_column("audio", datasets.Audio(decode=True))
    for i, row in enumerate(ds):
        a = row["audio"]
        if a is not None:
            A.save(out / f"rir_{i}.wav", A.to_mono_16k(np.asarray(a["array"]), a["sampling_rate"]))
    _done(out).touch()


def download_background(max_audioset: int = 3000) -> None:
    from huggingface_hub import hf_hub_download
    out = DATA / "fma_16k"
    if not _done(out).exists():
        out.mkdir(parents=True, exist_ok=True)
        print("Downloading music clips (Free Music Archive)...", flush=True)
        z = hf_hub_download("mchl914/fma_xsmall", "fma_xs.zip", repo_type="dataset")
        with zipfile.ZipFile(z) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".mp3")]
            for i, name in enumerate(names):
                try:
                    _save_16k(zf.read(name), ".mp3", out / f"fma_{i}.wav")
                except Exception as e:
                    print("skipped", name, type(e).__name__, flush=True)
                if i % 100 == 0:
                    print(f"PROGRESS music {i}/{len(names)}", flush=True)
        _done(out).touch()

    out = DATA / "audioset_16k"
    if not _done(out).exists():
        import pyarrow.parquet as pq
        out.mkdir(parents=True, exist_ok=True)
        print("Downloading everyday sounds (AudioSet)...", flush=True)
        n = len(list(out.glob("*.wav")))
        for shard in range(38):
            if n >= max_audioset:
                break
            path = hf_hub_download("agkphysics/AudioSet", f"data/bal_train/{shard:02d}.parquet", repo_type="dataset")
            for a in pq.read_table(path, columns=["audio"])["audio"].to_pylist():
                raw = a.get("bytes")
                if not raw:
                    continue
                try:
                    _save_16k(raw, os.path.splitext(a.get("path") or ".wav")[1] or ".wav", out / f"as_{n}.wav")
                    n += 1
                except Exception as e:
                    print("skip:", type(e).__name__, flush=True)
                if n >= max_audioset:
                    break
            print(f"PROGRESS sounds {n}/{max_audioset}", flush=True)
        _done(out).touch()


def download_negatives() -> None:
    from huggingface_hub import hf_hub_download
    root = DATA / "negative_datasets"
    root.mkdir(parents=True, exist_ok=True)
    for name in NEGATIVE_SETS:
        if (root / name).exists():
            continue
        print(f"Downloading {name} (large)...", flush=True)
        z = hf_hub_download("kahrendt/microwakeword", f"{name}.zip", repo_type="dataset", local_dir=root)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(root)
        os.remove(z)


def download(parts: list[str]) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    if "rirs" in parts:
        download_rirs()
    if "background" in parts:
        download_background()
    if "negatives" in parts:
        download_negatives()
    print("Downloads finished.", flush=True)
