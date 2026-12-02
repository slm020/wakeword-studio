"""Ideas for the 'Sounds like' step, offline and British: pronunciations come from espeak-ng's British (RP) voice,
the same engine behind the British practice voices, so 'Claude' = 'clawed' and 'lord' = 'laud' as a Brit says them.
Works for names and made-up words too ('dobby'). Candidate words are the everyday ones (wordfreq)."""
from __future__ import annotations

import functools
import json
import re
import subprocess

from .config import DATA

VOICES = {"british": "en-gb-x-rp", "american": "en-us"}
COMMON = 3.0      # wordfreq zipf score: roughly "people actually say this"


def _cache(acc: str):
    return DATA.parent / "cache" / f"{acc}_sounds.json"


def _speak(words: list[str], acc: str = "british") -> list[tuple]:
    """British phoneme sequence for each word (one espeak call for the lot)."""
    out = subprocess.run(["espeak-ng", "-v", VOICES[acc], "-q", "--ipa"], input="\n".join(words) + "\n",
                         capture_output=True, text=True, check=True).stdout.splitlines()
    if len(out) != len(words):          # espeak merged or dropped a line: split the job in half
        if len(words) == 1:
            return [_units(" ".join(out))]
        h = len(words) // 2
        return _speak(words[:h], acc) + _speak(words[h:], acc)
    return [_units(l) for l in out]


def _one(word: str, acc: str = "british") -> tuple:
    r = subprocess.run(["espeak-ng", "-v", VOICES[acc], "-q", "--ipa", word], capture_output=True, text=True).stdout
    return _units(r.replace("\n", " "))


def _units(ipa: str) -> tuple:
    ipa = re.sub(r"[ˈˌ\s_]", "", ipa)
    units = []
    for ch in ipa:
        if ch in "ːˑ̃" and units:
            units[-1] += ch
        else:
            units.append(ch)
    return tuple(units)


@functools.lru_cache(maxsize=1)
def _lexicon(acc: str = "british") -> dict[str, tuple]:
    """Everyday words -> sound in that accent, built once and cached on disk."""
    CACHE = _cache(acc)
    if CACHE.exists():
        return {w: tuple(p) for w, p in json.loads(CACHE.read_text()).items()}
    from wordfreq import top_n_list
    words = [w for w in top_n_list("en", 40000) if w.isalpha() and len(w) > 1]
    lex = {}
    for i in range(0, len(words), 2000):
        chunk = words[i:i + 2000]
        for w, p in zip(chunk, _speak(chunk, acc)):
            if p:
                lex[w] = p
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({w: list(p) for w, p in lex.items()}))
    return lex


@functools.lru_cache(maxsize=1)
def _by_sound(acc: str = "british") -> dict[tuple, list[str]]:
    out: dict[tuple, list[str]] = {}
    for w, p in _lexicon(acc).items():
        out.setdefault(p, []).append(w)
    return out


def sound(word: str, acc: str = "british") -> tuple:
    lex = _lexicon(acc)
    return lex[word] if word in lex else _one(word, acc)


def _freq(w: str) -> float:
    from wordfreq import zipf_frequency
    return zipf_frequency(w, "en")


def _dist(a: tuple, b: tuple, cap: int = 2) -> int:
    """Number of sounds that differ (swap, add, drop), up to cap+1."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _variants(word: str) -> list[str]:
    """Other ways to spell a name-like ending: dobby, dobbie, dobbee."""
    w, out = word.lower(), []
    for old in ("y", "ie", "ee", "ey", "i"):
        if w.endswith(old) and len(w) > len(old) + 1:
            out += [w[: -len(old)] + end for end in ("y", "ie", "ee", "ey", "i")]
    return [x for x in dict.fromkeys(out) if x != w]


def _same(phrase: str, acc: str) -> list[tuple[str, bool]]:
    """Other spellings that say the same, word by word: 'hey clawed' for 'hey claude'. All ticked."""
    by = _by_sound(acc)
    words = phrase.lower().split()
    res = []
    for i, w in enumerate(words):
        me = sound(w, acc)
        alts = [x for x in by.get(me, []) if x != w and _freq(x) >= COMMON - 0.5]
        alts += [v for v in _variants(w) if sound(v, acc) == me and v not in alts]
        alts.sort(key=lambda x: -_freq(x))
        res += [" ".join(words[:i] + [a] + words[i + 1:]) for a in alts[:4]]
    return [(t, True) for t in dict.fromkeys(res)][:8]


def _close(phrase: str, limit: int, acc: str) -> list[tuple[float, str]]:
    """Phrases that sound a lot like it but are not it: one word swapped for a one-sound-different everyday word."""
    words = phrase.lower().split()
    lex = _lexicon(acc)
    scored = []
    for i, w in enumerate(words):
        if len(words) > 1 and len(w) < 4:       # greetings like 'hey' stay as they are
            continue
        me = sound(w, acc)
        for x, p in lex.items():
            if x == w or p == me or abs(len(p) - len(me)) > 2:
                continue
            d = _dist(p, me)
            if d <= (2 if len(me) >= 4 else 1):
                f = _freq(x)
                if f >= COMMON + (0.4 if d == 2 else 0):     # looser matches must be more everyday
                    scored.append((f - 1.2 * (d - 1) + (1.5 if i == len(words) - 1 else 0),
                                   " ".join(words[:i] + [x] + words[i + 1:])))
    return scored


def sounds_same(phrase: str, accents: list[str] | None = None) -> list[tuple[str, bool]]:
    """Spellings that say the same in any chosen accent, e.g. 'hey clawed' for 'hey claude'."""
    out: list[tuple[str, bool]] = []
    for acc in accents or ["british"]:
        out += _same(phrase, acc)
    return list(dict.fromkeys(out))[:8]


def sounds_close(phrase: str, limit: int = 30, accents: list[str] | None = None) -> list[str]:
    """Look-alike phrases in any chosen accent, nearest and most everyday first."""
    best: dict[str, float] = {}
    for acc in accents or ["british"]:
        for score, text in _close(phrase, limit, acc):
            best[text] = max(best.get(text, -99), score)
    return [t for t, _ in sorted(best.items(), key=lambda kv: -kv[1])][:limit]
