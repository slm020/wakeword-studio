"""Bring an earlier microWakeWord notebook project (practice clips, held-out test voices) into a Studio project,
so you only add your own voice and the TV recipe. Nothing is copied: clips are linked."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from . import data as D
from .config import HOME, Project, slugify


def _words(nb: Path, word: str) -> dict:
    spec = importlib.util.spec_from_file_location("nb_train_word", nb / "train_word.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)          # only defines things; main() is guarded
    return m.WORDS[word]


def _link_files(src_dir: Path, dst_dir: Path, tsv: list | None = None, phrase: str = "") -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(src_dir.glob("*.wav")):
        d = dst_dir / f"{src_dir.parent.name}_{src_dir.name}_{f.name}"
        if not d.exists():
            d.symlink_to(f.resolve())
        if tsv is not None:
            tsv.append(f"{d.name}\t{f.stem.rsplit('_', 1)[0]}\t{phrase}")
        n += 1
    return n


def adopt(word: str, notebooks: str, note: str = "") -> Project:
    nb = Path(notebooks).expanduser()
    wd = nb / "words" / word
    if not (wd / "generated_samples").exists():
        raise SystemExit(f"{wd}/generated_samples not found: point --from at the notebooks folder")
    w = _words(nb, word)
    phrase = w["say"][1] if len(w["say"]) > 1 else w["say"][0]
    p = Project(name=slugify(word), display=word.replace("_", " ").title())
    p.tts_texts = list(dict.fromkeys(w["say"]))
    p.accepted = list(dict.fromkeys(["hey dobby" if word == "hey_dobby" else phrase] + [s for s in w["say"] if "bee" not in s]))
    p.negatives = list(dict.fromkeys(w["hard"]))
    p.accent, p.clone_count, p.design_count, p.steps = "british", 0, 0, 15000
    p.tv, p.tv_bg, p.hard_negative_weight = 2.0, True, 3.0
    p.adopted = note or f"earlier {word} training"
    p.save()
    for sub, src in (("positive", "generated_samples"), ("negative", "hard_negatives")):
        link = p.path("clips", sub, "piper")
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            link.unlink() if link.is_symlink() else None
        if not link.exists():
            link.symlink_to((wd / src).resolve(), target_is_directory=True)
    # held-out test voices from eval_compare.py: UK (alan, northern male) and US (6 voices), never trained on
    n_pos = n_neg = 0
    for group, root in (("uk_heldout", nb / "eval_clips" / f"{word}_uk_heldout"), ("us", nb / "eval_clips" / word)):
        if not root.exists():
            continue
        tsv: list[str] = []
        for d in sorted(root.glob("pos_*")):
            n_pos += _link_files(d, p.path("clips", "test_positive", group))
        for d in sorted(root.glob("neg_*")):
            n_neg += _link_files(d, p.path("clips", "test_negative", group), tsv, d.name[4:].replace("_", " "))
        if tsv:
            p.path("clips", "test_negative", group, "voices.tsv").write_text("\n".join(tsv) + "\n")
    HOME.mkdir(parents=True, exist_ok=True)
    (HOME / "last_project").write_text(p.name)
    D.link(str(nb))        # also picks up tv_bg and anything else missing
    print(f"Adopted {word}: {len(list(p.path('clips', 'positive', 'piper').glob('*.wav')))} practice clips, "
          f"{len(list(p.path('clips', 'negative', 'piper').glob('*.wav')))} look-alike clips, "
          f"{n_pos} + {n_neg} held-out test clips. TV recipe on (weight {p.tv}, TV behind clips {p.tv_bg}).")
    return p
