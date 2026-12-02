"""Synthetic voices: Piper (many speakers), Kokoro (natural), OmniVoice (cloned and designed voices).

Runs in the voice environment. Each engine writes 16 kHz mono wavs plus a voices.tsv listing who said what.
Re-running continues where it stopped; use clear() to start a folder again.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from . import audio as A
from . import recordings as R
from .config import CACHE, Project

# ---------------------------------------------------------------- voices
# Piper voices used for training and, separately, voices kept back for testing only.
# (Lessons from earlier models: default Piper settings give better models than wild speed/noise variety.)
PIPER = {
    "british": {
        "train": ["en_GB-vctk-medium", "en_GB-aru-medium", "en_GB-semaine-medium", "en_GB-alba-medium",
                  "en_GB-cori-high", "en_GB-jenny_dioco-medium", "en_GB-southern_english_female-low"],
        "test": ["en_GB-alan-medium", "en_GB-northern_english_male-medium"],
    },
    "american": {
        "train": ["en_US-libritts_r-medium", "en_US-lessac-medium", "en_US-ryan-high", "en_US-amy-medium",
                  "en_US-joe-medium", "en_US-kristin-medium", "en_US-hfc_female-medium", "en_US-hfc_male-medium"],
        "test": ["en_US-l2arctic-medium", "en_US-norman-medium"],
    },
}
PIPER_LENGTH_SCALES = [0.9, 1.0, 1.1]

KOKORO = {
    "british": {"lang": "b", "train": ["bf_alice", "bf_emma", "bf_lily", "bm_daniel", "bm_george", "bm_lewis"],
                "test": ["bf_isabella", "bm_fable"]},
    "american": {"lang": "a", "train": ["af_heart", "af_bella", "af_sarah", "af_sky", "af_jessica", "am_adam",
                                        "am_michael", "am_fenrir", "am_puck", "am_liam"],
                 "test": ["af_nicole", "am_eric"]},
}

DESIGN = {
    "gender": ["male", "female"],
    "age": ["young adult", "middle-aged", "elderly", "teenager"],
    "pitch": ["low pitch", "moderate pitch", "high pitch", "very low pitch", "very high pitch"],
    "accent": {"british": ["british accent"],
               "american": ["american accent"],
               "mixed": ["british accent", "american accent", "australian accent", "canadian accent",
                         "indian accent"]},
}


def accents(p: Project) -> list[str]:
    return ["british", "american"] if p.accent == "mixed" else [p.accent]


def progress(label: str, i: int, n: int) -> None:
    if i == n or i % 25 == 0:
        print(f"PROGRESS {label} {i}/{n}", flush=True)


def say_variants(texts: list[str], rng: np.random.Generator) -> str:
    t = str(rng.choice(texts)).strip()
    words = t.split()
    options = [t, t + ".", t + "!", t + "?", t[:1].upper() + t[1:] + "."]
    if len(words) >= 2:
        options.append(words[0] + ", " + " ".join(words[1:]) + ".")   # "hello, claude." adds a natural pause
    return str(rng.choice(options))


class Writer:
    """Numbered wav files in a folder + voices.tsv. Continues numbering on re-runs."""

    def __init__(self, folder: Path, prefix: str, target: int):
        self.folder, self.prefix, self.target = folder, prefix, target
        folder.mkdir(parents=True, exist_ok=True)
        self.existing = len(list(folder.glob(f"{prefix}_*.wav")))
        rejected = Path(str(folder).replace("/clips/", "/rejected/", 1))
        numbers = [int(f.stem.rsplit("_", 1)[1]) for d in (folder, rejected) for f in d.glob(f"{prefix}_*.wav")
                   if f.stem.rsplit("_", 1)[1].isdigit()]
        self.i = max(numbers) + 1 if numbers else 0
        self.meta = open(folder / "voices.tsv", "a")

    @property
    def needed(self) -> int:
        return max(0, self.target - self.existing)

    def add(self, audio: np.ndarray, sr: int, voice: str, text: str) -> None:
        a = A.trim(A.to_mono_16k(audio, sr), pad_s=0.1)
        name = f"{self.prefix}_{self.i:06d}.wav"
        A.save(self.folder / name, a)
        self.meta.write(f"{name}\t{voice}\t{text}\n")
        self.meta.flush()
        self.i += 1
        self.existing += 1

    def close(self):
        self.meta.close()


# ---------------------------------------------------------------- Piper
def _piper_voice(name: str):
    from huggingface_hub import hf_hub_download
    from piper import PiperVoice
    catalog = json.loads(Path(hf_hub_download("rhasspy/piper-voices", "voices.json",
                                              local_dir=CACHE / "piper")).read_text())
    if name not in catalog:
        print(f"WARNING: Piper voice {name} not found, skipping", flush=True)
        return None, 0
    files = [f for f in catalog[name]["files"] if f.endswith((".onnx", ".onnx.json"))]
    paths = [hf_hub_download("rhasspy/piper-voices", f, local_dir=CACHE / "piper") for f in files]
    onnx = next(x for x in paths if x.endswith(".onnx"))
    return PiperVoice.load(onnx), int(catalog[name].get("num_speakers", 1))


def piper(texts, folder: Path, count: int, voice_names: list[str], seed: int, label: str):
    from piper import SynthesisConfig
    w = Writer(folder, "piper", count)
    n = w.needed
    if not n or not texts:
        return
    rng = np.random.default_rng(seed + w.i)
    voices = [(*_piper_voice(x), x) for x in voice_names]
    voices = [v for v in voices if v[0] is not None]
    if not voices:
        raise RuntimeError("No Piper voices could be loaded")
    for k in range(n):
        voice, speakers, vname = voices[k % len(voices)]
        spk = int(rng.integers(0, speakers)) if speakers > 1 else None
        text = say_variants(texts, rng)
        cfg = SynthesisConfig(speaker_id=spk, length_scale=float(rng.choice(PIPER_LENGTH_SCALES)))
        chunks = list(voice.synthesize(text, syn_config=cfg))
        audio = np.concatenate([c.audio_float_array for c in chunks])
        w.add(audio, voice.config.sample_rate, f"piper:{vname}:{spk}", text)
        progress(label, k + 1, n)
    w.close()


# ---------------------------------------------------------------- Kokoro
def kokoro(texts, folder: Path, count: int, accent_list: list[str], which: str, seed: int, label: str):
    import torch
    from kokoro import KPipeline
    w = Writer(folder, "kokoro", count)
    n = w.needed
    if not n or not texts:
        return
    rng = np.random.default_rng(seed + w.i)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pipes = []
    for acc in accent_list:
        cfg = KOKORO[acc]
        pipe = KPipeline(lang_code=cfg["lang"], repo_id="hexgrad/Kokoro-82M", device=dev)
        pipes.append((pipe, cfg[which]))
    for k in range(n):
        pipe, names = pipes[k % len(pipes)]
        if which == "train" and len(names) > 1 and rng.random() < 0.6:
            a, b = rng.choice(names, 2, replace=False)      # blend two voices = a new, in-between voice
            mix = float(rng.uniform(0.25, 0.75))
            voice = mix * pipe.load_voice(str(a)) + (1 - mix) * pipe.load_voice(str(b))
            vname = f"{a}*{mix:.2f}+{b}"
        else:
            vname = str(rng.choice(names))
            voice = pipe.load_voice(vname)
        text = say_variants(texts, rng)
        speed = float(rng.uniform(0.85, 1.15))
        parts = [r.audio.cpu().numpy() for r in pipe(text, voice=voice, speed=speed) if r.audio is not None]
        if not parts:
            continue
        w.add(np.concatenate(parts), 24000, f"kokoro:{vname}", text)
        progress(label, k + 1, n)
    w.close()


# ---------------------------------------------------------------- OmniVoice
_omni = None


def _omnivoice():
    global _omni
    if _omni is None:
        import torch
        try:
            from omnivoice import OmniVoice
        except ImportError as e:
            raise RuntimeError("OmniVoice is not installed (re-run install.sh without --no-omnivoice)") from e
        cuda = torch.cuda.is_available()
        _omni = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0" if cuda else "cpu",
                                          dtype=torch.float16 if cuda else torch.float32)
    return _omni


def clone(p: Project, folder: Path, count: int, seed: int, label: str, texts=None):
    texts = texts or p.tts_texts
    w = Writer(folder, "clone", count)
    n = w.needed
    if not n:
        return
    refs = R.split(p)["reference"]
    if not refs:
        print("SKIP voice cloning: record a few 'Reading a sentence' clips first (Record tab).", flush=True)
        w.close()
        return
    model = _omnivoice()
    prompts = []
    for r in refs:
        try:
            txt = r.with_suffix(".txt")
            ref_text = txt.read_text().strip() if txt.exists() else None   # None: OmniVoice transcribes it
            prompts.append((r, model.create_voice_clone_prompt(ref_audio=str(r), ref_text=ref_text)))
        except Exception as e:  # a bad reference should not stop the run
            print(f"WARNING: could not use reference {r.name}: {e}", flush=True)
    if not prompts:
        raise RuntimeError("None of the reference recordings could be used for cloning")
    rng = np.random.default_rng(seed + w.i)
    for k in range(n):
        ref, prompt = prompts[k % len(prompts)]
        text = say_variants(texts, rng)
        audio = model.generate(text=text, voice_clone_prompt=prompt, speed=float(rng.uniform(0.85, 1.15)),
                               num_step=16)[0]
        w.add(np.asarray(audio), 24000, f"clone:{ref.parent.name}/{ref.stem}", text)
        progress(label, k + 1, n)
    w.close()


def design(p: Project, folder: Path, count: int, seed: int, label: str, texts=None):
    texts = texts or p.tts_texts
    w = Writer(folder, "design", count)
    n = w.needed
    if not n:
        return
    model = _omnivoice()
    rng = np.random.default_rng(seed + w.i)
    acc = DESIGN["accent"][p.accent]
    for k in range(n):
        parts = [rng.choice(DESIGN["gender"]), rng.choice(DESIGN["age"]), rng.choice(DESIGN["pitch"]),
                 rng.choice(acc)]
        if p.whisper_style and rng.random() < 0.25:
            parts.append("whisper")
        instruct = ", ".join(str(x) for x in parts)
        text = say_variants(texts, rng)
        audio = model.generate(text=text, instruct=instruct, speed=float(rng.uniform(0.85, 1.15)), num_step=16)[0]
        w.add(np.asarray(audio), 24000, f"design:{instruct}", text)
        progress(label, k + 1, n)
    w.close()


# ---------------------------------------------------------------- the whole step
ENGINES = ["piper", "kokoro", "clone", "design"]


def available() -> list[str]:
    import importlib.util
    have = [e for e, mod in (("piper", "piper"), ("kokoro", "kokoro")) if importlib.util.find_spec(mod)]
    if importlib.util.find_spec("omnivoice"):
        have += ["clone", "design"]
    return have


def generate(p: Project, engines: list[str], include_negatives: bool = True, include_tests: bool = True,
             seed: int = 1234) -> None:
    pos, neg = p.path("clips", "positive"), p.path("clips", "negative")
    acc = accents(p)
    piper_train = [v for a in acc for v in PIPER[a]["train"]]
    piper_test = [v for a in acc for v in PIPER[a]["test"]]
    if not p.tts_texts:
        raise RuntimeError("Add at least one 'what the voices say' line first")
    missing = [e for e in engines if e not in available()]
    if missing:
        print(f"WARNING: not installed, skipped: {', '.join(missing)}", flush=True)
        engines = [e for e in engines if e not in missing]
    # Cheap engines and the near-miss / test sets first, so a failure in the slow engines loses nothing.
    if "piper" in engines:
        piper(p.tts_texts, pos / "piper", p.piper_count, piper_train, seed, "piper")
    if "kokoro" in engines:
        kokoro(p.tts_texts, pos / "kokoro", p.kokoro_count, acc, "train", seed, "kokoro")
    if include_negatives and p.negatives:
        n_piper = int(p.negative_count * 0.7)
        if "piper" in engines:
            piper(p.negatives, neg / "piper", n_piper, piper_train, seed + 1, "near-miss piper")
        if "kokoro" in engines:
            kokoro(p.negatives, neg / "kokoro", p.negative_count - n_piper, acc, "train", seed + 1,
                   "near-miss kokoro")
    if include_tests:
        # Voices never used in training, so the Test tab measures how well it generalises.
        tp, tn = p.path("clips", "test_positive"), p.path("clips", "test_negative")
        if "piper" in engines:
            piper(p.tts_texts, tp / "piper", p.test_count, piper_test, seed + 2, "test voices piper")
        if "kokoro" in engines:
            kokoro(p.tts_texts, tp / "kokoro", p.test_count // 3, acc, "test", seed + 2, "test voices kokoro")
        if p.negatives:
            if "piper" in engines:
                piper(p.negatives, tn / "piper", p.test_count, piper_test, seed + 3, "test near-miss piper")
            if "kokoro" in engines:
                kokoro(p.negatives, tn / "kokoro", p.test_count // 3, acc, "test", seed + 3, "test near-miss kokoro")
    if "clone" in engines:
        clone(p, pos / "clone", p.clone_count, seed, "clone")
    if "design" in engines:
        design(p, pos / "design", p.design_count, seed, "design")
    print("Generation finished.", flush=True)


def clear(p: Project, which: str = "all") -> None:
    """Delete generated clips (and their rejected copies) so they are made again."""
    for root in ("clips", "rejected"):
        base = p.path(root)
        if which == "all":
            shutil.rmtree(base, ignore_errors=True)
        else:
            for sub in ("positive", "negative", "test_positive", "test_negative"):
                shutil.rmtree(base / sub / which, ignore_errors=True)
    shutil.rmtree(p.path("features"), ignore_errors=True)


def counts(p: Project) -> list[dict]:
    rows = []
    for sub in ("positive", "negative", "test_positive", "test_negative"):
        for root in (p.path("clips", sub),):
            if not root.exists():
                continue
            for eng in sorted(d.name for d in root.iterdir() if d.is_dir()):
                kept = len(list((root / eng).glob("*.wav")))
                rej = len(list(p.path("rejected", sub, eng).glob("*.wav")))
                rows.append({"set": sub, "engine": eng, "kept": kept, "rejected by Whisper": rej})
    return rows
