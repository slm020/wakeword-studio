"""Whisper check: keep only synthetic clips that really say the wake word (and near-misses that don't).

Synthetic voices often mispronounce names ("Claude" -> "clawed", "club"). Training on those teaches the model a
blurred word that sits next to real near-misses, so every generated clip is transcribed and filtered here.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from . import audio as A
from . import recordings as R
from .config import Project


def normalise(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("-", " ")).split()


def matches(transcript: str, accepted: list[str], slack: int = 1) -> bool:
    """True if one accepted phrase appears (as whole words) and at most `slack` other words were heard."""
    t = normalise(transcript)
    for phrase in accepted:
        a = normalise(phrase)
        if not a:
            continue
        for i in range(len(t) - len(a) + 1):
            if t[i:i + len(a)] == a and len(t) - len(a) <= slack:
                return True
    return False


def contains(transcript: str, accepted: list[str]) -> bool:
    t = " " + " ".join(normalise(transcript)) + " "
    return any(" " + " ".join(normalise(a)) + " " in t for a in accepted if normalise(a))


class Transcriber:
    def __init__(self, model: str):
        import torch
        from transformers import pipeline
        cuda = torch.cuda.is_available()
        self.pipe = pipeline("automatic-speech-recognition", model=model,
                             device=0 if cuda else -1, dtype=torch.float16 if cuda else torch.float32)
        self.batch = 16 if cuda else 4

    def __call__(self, files: list[Path]) -> dict:
        out = {}
        for i in range(0, len(files), 64):
            chunk = files[i:i + 64]
            arrays = [{"raw": A.load(f), "sampling_rate": A.SR} for f in chunk]
            res = self.pipe(arrays, batch_size=self.batch,
                            generate_kwargs={"language": "english", "task": "transcribe"})
            for f, r in zip(chunk, res):
                out[str(f)] = r["text"].strip()
            print(f"PROGRESS whisper {min(i + 64, len(files))}/{len(files)}", flush=True)
        return out


def _cache(folder: Path) -> tuple[Path, dict]:
    f = folder / "whisper.json"
    return f, (json.loads(f.read_text()) if f.exists() else {})


def restore_rejected(p: Project) -> int:
    """Put every rejected clip back, so a check with new 'accepted' phrases looks at them again."""
    n = 0
    root = p.path("rejected")
    for f in list(root.glob("*/*/*.wav")):
        dest = p.path("clips", *f.relative_to(root).parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(f), dest)
        n += 1
    shutil.rmtree(root, ignore_errors=True)
    return n


def check(p: Project, recheck: bool = False) -> dict:
    """Filter every generated folder; transcribe your recordings (they are only flagged, never moved)."""
    if not p.accepted:
        raise RuntimeError("Add at least one 'what Whisper should hear' line first")
    if recheck:
        print(f"Re-checking: restored {restore_rejected(p)} rejected clips", flush=True)
    rules = {"positive": True, "test_positive": True, "negative": False, "test_negative": False}
    todo = []
    for sub, want in rules.items():
        root = p.path("clips", sub)
        for folder in (sorted(d for d in root.iterdir() if d.is_dir()) if root.exists() else []):
            todo.append((folder, sub, want))
    rec_root = R.rec_dir(p)
    rec_folders = [d for k in ("wake", "negative") for d in sorted((rec_root / k).glob("*")) if d.is_dir()]

    tr = None
    summary = {}
    for folder, sub, want in todo:
        cache_file, cache = _cache(folder)
        files = sorted(folder.glob("*.wav"))
        new = [f for f in files if f.name not in cache]
        if new:
            tr = tr or Transcriber(p.whisper_model)
            print(f"Checking {len(new)} clips in {sub}/{folder.name}", flush=True)
            for path, text in tr(new).items():
                cache[Path(path).name] = text
            cache_file.write_text(json.dumps(cache, indent=0))
        rejected_dir = p.path("rejected", sub, folder.name)
        kept = moved = 0
        for f in files:
            text = cache.get(f.name, "")
            ok = matches(text, p.accepted) if want else not contains(text, p.accepted)
            if ok:
                kept += 1
            else:
                rejected_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(f), rejected_dir / f.name)
                moved += 1
        if moved:
            # remember why, for the UI
            rc, rcache = _cache(rejected_dir)
            rcache.update({f.name: cache[f.name] for f in files if not (folder / f.name).exists()})
            rc.write_text(json.dumps(rcache, indent=0))
        summary[f"{sub}/{folder.name}"] = {"kept": kept, "rejected": moved}
        print(f"{sub}/{folder.name}: kept {kept}, rejected {moved}", flush=True)

    for folder in rec_folders:
        cache_file, cache = _cache(folder)
        new = [f for f in sorted(folder.glob("*.wav")) if f.name not in cache]
        if new:
            tr = tr or Transcriber(p.whisper_model)
            for path, text in tr(new).items():
                cache[Path(path).name] = text
            cache_file.write_text(json.dumps(cache, indent=0))
    print("Check finished.", flush=True)
    return summary


def recording_flags(p: Project) -> list[dict]:
    """Your recordings whose transcript looks wrong (shown in the Record tab; you decide what to delete)."""
    rows = []
    for kind in ("wake", "negative"):
        for folder in sorted((R.rec_dir(p) / kind).glob("*")):
            _, cache = _cache(folder)
            for name, text in cache.items():
                if not (folder / name).exists():
                    continue
                bad = (not contains(text, p.accepted)) if kind == "wake" else contains(text, p.accepted)
                if bad:
                    rows.append({"file": str(folder / name), "kind": kind, "session": folder.name, "heard": text})
    return rows


def rejected_examples(p: Project, limit: int = 30) -> list[dict]:
    rows = []
    for sub in ("positive", "negative", "test_positive", "test_negative"):
        for folder in sorted(p.path("rejected", sub).glob("*")):
            _, cache = _cache(folder)
            for name, text in list(cache.items())[:limit]:
                if (folder / name).exists():
                    rows.append({"file": str(folder / name), "set": f"{sub}/{folder.name}", "heard": text})
    return rows[: limit * 4]
