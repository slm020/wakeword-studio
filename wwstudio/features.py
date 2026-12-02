"""Augment clips and turn them into the same spectrogram features the ESP32 computes. Train environment."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

from . import data as D
from . import recordings as R
from .config import DATA, Project


def _augmenter(duration_s: float = 3.2, tv_bg: bool = False):
    from microwakeword.audio.augmentation import Augmentation
    bg = D.background_dirs() + ([D.tv_bg_dir()] if tv_bg and D.tv_bg_dir() else [])
    rirs = DATA / "mit_rirs"
    if not bg or not any(rirs.glob("*.wav")):
        raise RuntimeError("Background audio / room echoes missing: run the downloads in the Data tab first")
    return Augmentation(
        augmentation_duration_s=duration_s,
        augmentation_probabilities={"SevenBandParametricEQ": 0.1, "TanhDistortion": 0.1, "PitchShift": 0.1,
                                    "BandStopFilter": 0.1, "AddColorNoise": 0.1, "AddBackgroundNoise": 0.75,
                                    "Gain": 1.0, "RIR": 0.5},
        impulse_paths=[str(rirs)], background_paths=bg,
        background_min_snr_db=-5, background_max_snr_db=10,
        min_jitter_s=0.195, max_jitter_s=0.205,
    )


def _stage(files: list[Path], folder: Path) -> None:
    """One folder of symlinks, so microWakeWord's Clips can read files from many places."""
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for i, f in enumerate(files):
        (folder / f"{i:06d}.wav").symlink_to(Path(f).resolve())


def _fingerprint(files: list[Path], extra) -> str:
    h = hashlib.sha1(json.dumps(extra).encode())
    for f in sorted(files, key=str):
        st = Path(f).stat()
        h.update(f"{f}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


def build_set(files: list[Path], out: Path, train_repeat: int = 2, label: str = "", tv_bg: bool = False) -> bool:
    """train/validation/test spectrograms for a list of wavs. Skips work if nothing changed."""
    from microwakeword.audio.clips import Clips
    from microwakeword.audio.spectrograms import SpectrogramGeneration
    from mmap_ninja.ragged import RaggedMmap

    stamp = out / "inputs.sha1"
    fp = _fingerprint(files, [train_repeat, D.background_dirs(), bool(tv_bg and D.tv_bg_dir())])
    if stamp.exists() and stamp.read_text() == fp:
        print(f"{label}: unchanged, reusing features", flush=True)
        return True
    if len(files) < 10:
        print(f"{label}: only {len(files)} clips, skipped (need 10+)", flush=True)
        shutil.rmtree(out, ignore_errors=True)
        return False
    staging = out.parent / f".staging_{out.name}"
    _stage(files, staging)
    shutil.rmtree(out, ignore_errors=True)
    clips = Clips(input_directory=str(staging), file_pattern="*.wav", max_clip_duration_s=None,
                  remove_silence=False, random_split_seed=10, split_count=0.1)
    aug = _augmenter(tv_bg=tv_bg)
    for split, name, repeat, slide in [("training", "train", train_repeat, 10),
                                       ("validation", "validation", 1, 10),
                                       ("testing", "test", 1, 1)]:
        os.makedirs(out / split, exist_ok=True)
        spec = SpectrogramGeneration(clips=clips, augmenter=aug, slide_frames=slide, step_ms=10)
        print(f"{label}: {split} features", flush=True)
        RaggedMmap.from_generator(out_dir=str(out / split / "wakeword_mmap"),
                                  sample_generator=spec.spectrogram_generator(split=name, repeat=repeat),
                                  batch_size=100, verbose=False)
    shutil.rmtree(staging, ignore_errors=True)
    stamp.write_text(fp)
    return True


def build(p: Project) -> dict:
    """Feature sets for one project. Returns which sets exist."""
    root = p.path("features")
    root.mkdir(parents=True, exist_ok=True)
    rec = R.split(p)
    if rec["note"]:
        print("NOTE:", rec["note"], flush=True)
    synth_pos = sorted(p.path("clips", "positive").glob("*/*.wav"))
    synth_neg = sorted(p.path("clips", "negative").glob("*/*.wav"))
    sets = {}
    sets["synthetic"] = build_set(synth_pos, root / "synthetic", 2, "synthetic wake word", p.tv_bg)
    sets["real"] = build_set(rec["train_wake"], root / "real", max(2, p.real_repeat), "your wake word recordings", p.tv_bg)
    sets["near_miss"] = build_set(synth_neg + rec["train_negative"], root / "near_miss", 2, "near-miss phrases", p.tv_bg)
    if not sets["synthetic"] and not sets["real"]:
        raise RuntimeError("No wake word clips to train on: generate voices and/or record yourself first")
    (root / "sets.json").write_text(json.dumps(sets))
    print("Features finished.", flush=True)
    return sets
