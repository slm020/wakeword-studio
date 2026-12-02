"""Ideas for the 'Sounds like' step, all offline: spellings that sound the same (should wake it) and words that sound
nearly the same (should not). Uses the CMU pronouncing dictionary plus word frequency to keep only everyday words."""
from __future__ import annotations

import difflib
import functools
import json
import re
import urllib.parse
import urllib.request

COMMON = 2.8     # wordfreq zipf score: roughly "people actually say this"


@functools.lru_cache(maxsize=1)
def _dict():
    import cmudict
    d = cmudict.dict()
    by_phones: dict[tuple, list[str]] = {}
    for w, prons in d.items():
        for pr in prons:
            by_phones.setdefault(tuple(re.sub(r"\d", "", x) for x in pr), []).append(w)
    return d, by_phones


def _freq(w: str) -> float:
    from wordfreq import zipf_frequency
    return zipf_frequency(w, "en")


def _phones(word: str):
    d, _ = _dict()
    prons = d.get(word.lower())
    return [tuple(re.sub(r"\d", "", x) for x in p) for p in prons] if prons else None


def _guess(word: str):
    """Unknown word (a name, a made-up word): borrow the sound of the closest-spelled known words ('dobby' ~ 'bobby')."""
    d, _ = _dict()
    w = word.lower()
    if len(w) < 3:
        return None
    best = []
    for cand in d:
        if cand[-2:] == w[-2:] and abs(len(cand) - len(w)) <= 1 and cand[1:3] == w[1:3] and cand != w:
            best.append(cand)
    best.sort(key=lambda c: -difflib.SequenceMatcher(None, c, w).ratio())
    if not best:
        return None
    first = _phones(best[0])[0]
    # swap the first sound for the one the new first letter usually makes
    onset = {"d": "D", "b": "B", "h": "HH", "t": "T", "k": "K", "c": "K", "g": "G", "p": "P", "m": "M", "n": "N",
             "l": "L", "r": "R", "s": "S", "f": "F", "v": "V", "j": "JH", "w": "W", "y": "Y", "z": "Z"}.get(w[0])
    return [(onset,) + first[1:]] if onset else [first]


def phones_of(word: str):
    return _phones(word) or _guess(word) or []


def _edit1(a: tuple, b: tuple) -> bool:
    """Differ by one sound: swap, add or drop."""
    if a == b:
        return False
    la, lb = len(a), len(b)
    if la == lb:
        return sum(x != y for x, y in zip(a, b)) == 1
    if abs(la - lb) == 1:
        s, l = (a, b) if la < lb else (b, a)
        return any(l[:i] + l[i + 1:] == s for i in range(len(l)))
    return False


def _variants(word: str) -> list[str]:
    """Other ways to spell the same sound, for made-up words and names."""
    w = word.lower()
    out = []
    for end in ("y", "ie", "ee", "ey", "i"):
        for old in ("y", "ie", "ee", "ey", "i"):
            if w.endswith(old) and len(w) > len(old) + 1:
                out.append(w[: -len(old)] + end)
    return [x for x in dict.fromkeys(out) if x != w]


def sounds_same(phrase: str) -> list[str]:
    """Other spellings of the phrase, word by word ('hey clawed' for 'hey claude')."""
    _, by = _dict()
    words = phrase.lower().split()
    alts = []
    for w in words:
        pr = phones_of(w)
        opts = {w}
        if _phones(w):
            for p in _phones(w):
                opts.update(x for x in by.get(p, []) if (_freq(x) >= 3.0 or x == w) and x.isalpha())
        else:
            opts.update(_variants(w))
        alts.append(sorted(opts, key=lambda x: (x != w, -_freq(x))))
    out = []
    for i, w in enumerate(words):
        for a in alts[i][1:4]:
            out.append(" ".join(words[:i] + [a] + words[i + 1:]))
    return [o for o in dict.fromkeys(out) if o != phrase.lower()][:8]


def sounds_close(phrase: str, limit: int = 30) -> list[str]:
    """Phrases that sound a lot like it but are not it: change one word to a near-sounding everyday word."""
    _, by = _dict()
    words = phrase.lower().split()
    same = {p for w in words for p in (phones_of(w) or [])}
    scored = []
    for i, w in enumerate(words):
        mine = phones_of(w)
        if not mine or (len(words) > 1 and len(w) < 4):     # greetings like 'hey' stay as they are
            continue
        seen = set()
        for p, ws in by.items():
            if not any(_edit1(p, m) for m in mine) or p in mine:
                continue
            for x in ws:
                f = _freq(x)
                if f >= COMMON and x.isalpha() and x not in seen and x != w:
                    seen.add(x)
                    scored.append((f + (1.5 if i == len(words) - 1 else 0), " ".join(words[:i] + [x] + words[i + 1:])))
    scored.sort(reverse=True)
    out = [s for _, s in scored]
    return list(dict.fromkeys(out))[:limit]


def online(phrase: str) -> dict:
    """Optional: ask Datamuse (free, no key) for words that sound alike. Only the wake word's own words are sent."""
    res = {"same": [], "close": []}
    words = phrase.lower().split()
    for i, w in enumerate(words):
        if len(words) > 1 and len(w) < 4:
            continue
        url = "https://api.datamuse.com/words?max=20&sl=" + urllib.parse.quote(w)
        try:
            data = json.loads(urllib.request.urlopen(url, timeout=8).read())
        except Exception:
            continue
        for r in data:
            x = r["word"]
            if x == w or " " in x:
                continue
            cand = " ".join(words[:i] + [x] + words[i + 1:])
            (res["same"] if r.get("score", 0) >= 100 else res["close"]).append(cand)
    return res
