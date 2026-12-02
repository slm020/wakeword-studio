"""Paths, environments and project settings."""
from __future__ import annotations

import os
import re
import sys
import sysconfig
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
ENVS = Path(os.environ.get("WWSTUDIO_ENVS", REPO / ".envs"))
HOME = Path(os.environ.get("WWSTUDIO_HOME", Path.home() / "wakeword-studio-data")).expanduser()
DATA = HOME / "data"          # shared datasets (room echoes, background noise, negative speech)
PROJECTS = HOME / "projects"
CACHE = HOME / "cache"        # downloaded voices


def env_python(name: str) -> str:
    """Python of the 'train' or 'voice' environment (falls back to the current one)."""
    p = ENVS / name / "bin" / "python"
    return str(p) if p.exists() else sys.executable


def in_env(name: str) -> bool:
    return Path(sys.prefix).resolve() == (ENVS / name).resolve()


def child_env(target: str = "voice") -> dict:
    """Environment for worker processes. Only train-env processes get TensorFlow's pip CUDA libraries on
    LD_LIBRARY_PATH: PyTorch ships its own, and mixing cuDNN versions breaks it."""
    env = dict(os.environ)
    env.update(TF_CPP_MIN_LOG_LEVEL="2", TF_FORCE_GPU_ALLOW_GROWTH="true",
               PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    if target != "train":
        return env
    libs = [str(p) for p in (ENVS / "train" / "lib").glob("python3*/site-packages/nvidia/*/lib")]
    if libs:
        env["LD_LIBRARY_PATH"] = ":".join(libs + [env.get("LD_LIBRARY_PATH", "")]).strip(":")
    return env


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s or "wake_word"


@dataclass
class Project:
    """Everything that defines one wake word. Saved as project.yaml in the project folder."""
    name: str                                   # folder / model id, e.g. hello_claude
    display: str = ""                           # shown in ESPHome, e.g. "Hello Claude"
    tts_texts: list = field(default_factory=list)       # what the voices are asked to SAY (phonetic spellings welcome)
    accepted: list = field(default_factory=list)        # what Whisper may HEAR for a clip to count as the wake word
    negatives: list = field(default_factory=list)       # near-miss phrases that must NOT wake it (never exact sound-alikes)
    accent: str = "british"                     # british | american | mixed
    # how many synthetic clips to make
    piper_count: int = 3000
    kokoro_count: int = 1000
    clone_count: int = 1000                     # OmniVoice, cloned from your reference recordings
    design_count: int = 500                     # OmniVoice, invented voices from descriptions
    whisper_style: bool = False                 # OmniVoice also makes whispered versions
    negative_count: int = 1500
    test_count: int = 300                       # clips per test set, in voices never used for training
    # checking
    whisper_model: str = "openai/whisper-small"
    # training
    steps: int = 20000
    clip_ms: int = 1500
    real_weight: float = 3.0                    # sampling weight for your own recordings
    synthetic_weight: float = 2.0
    hard_negative_weight: float = 3.0
    real_repeat: int = 20                       # augmented copies made of each of your recordings
    tv: float = 0.0                             # sampling weight of TV / film dialogue negatives (0 = off, 2 = recommended)
    tv_bg: bool = False                         # also put TV dialogue behind the wake word clips (stops "deaf in noise")
    sounds_done: bool = False                   # the 'Sounds like' step was visited and confirmed
    extra_rounds: int = 0                       # extra recording rounds added after a first training
    adopted: str = ""                           # practice clips came from an earlier training (note shown to the user)
    # testing / export
    max_faph: float = 0.2                       # false wake-ups per hour you accept when choosing the cutoff
    sliding_window: int = 5
    author: str = ""

    @property
    def dir(self) -> Path:
        return PROJECTS / self.name

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "project.yaml").write_text(yaml.safe_dump(asdict(self), sort_keys=False, allow_unicode=True))

    @classmethod
    def load(cls, name: str) -> "Project":
        data = yaml.safe_load((PROJECTS / name / "project.yaml").read_text()) or {}
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    @classmethod
    def create(cls, phrase: str) -> "Project":
        phrase = phrase.strip()
        p = cls(name=slugify(phrase), display=phrase.title(), tts_texts=[phrase.lower()],
                accepted=[phrase.lower()])
        if (PROJECTS / p.name / "project.yaml").exists():
            return cls.load(p.name)
        p.save()
        return p

    # ---- folders ----
    def path(self, *parts) -> Path:
        return self.dir.joinpath(*parts)


def list_projects() -> list[str]:
    if not PROJECTS.exists():
        return []
    return sorted(p.name for p in PROJECTS.iterdir() if (p / "project.yaml").exists())


# Folder layout inside a project (documented here so every module agrees):
#   recordings/<kind>/<session>/*.wav   kind = wake | negative | reference ; session = "kitchen near" etc.
#   recordings/holdout.yaml             which sessions are kept back for testing
#   clips/positive/<engine>/*.wav       synthetic wake word clips (engine = piper, kokoro, clone, design)
#   clips/negative/<engine>/*.wav       synthetic near-miss clips
#   clips/test_positive/*.wav           wake word in voices never used for training
#   clips/test_negative/*.wav           near-misses in voices never used for training
#   rejected/...                        clips Whisper did not accept (same sub-paths)
#   features/<set>/{training,validation,testing}/wakeword_mmap
#   runs/<run>/                         training output, model.tflite, <name>.json, report.json
#   jobs/                               job logs and status
