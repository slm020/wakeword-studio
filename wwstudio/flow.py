"""The guided flow's logic, with no UI toolkit in it: what is done, what comes next, what to say, what the results mean.
Both the desktop app and the web UI describe the same five steps."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from . import data as D
from . import jobs as J
from . import recordings as R
from . import tts as T
from .config import HOME, Project, list_projects, slugify

STEP_NAMES = ["Wake word", "Sounds like", "Your voice", "Practice voices", "Training", "Try it"]
MIN_WAKE = 20
ROUND_SIZE = 25
N_SENTENCES = 3
STEPS_PER_MIN = 780          # measured on an RTX A2000 laptop GPU
PHASES = [("wake", "round 1", ROUND_SIZE), ("wake", "round 2", ROUND_SIZE), ("reference", "sentences", N_SENTENCES)]
EXAMPLES = ["hey computer", "okay computer", "hello assistant", "hey jarvis"]


# ------------------------------------------------------------------ machine
def on_battery() -> bool:
    """True only on a machine with a real system battery that is discharging / unplugged."""
    supplies = []
    for ps in Path("/sys/class/power_supply").glob("*"):
        def rd(name):
            try:
                return (ps / name).read_text().strip()
            except OSError:
                return ""
        supplies.append({"type": rd("type"), "online": rd("online"), "status": rd("status"), "scope": rd("scope")})
    batteries = [s for s in supplies if s["type"] == "Battery" and s["scope"] != "Device"]
    if not batteries:
        return False
    if any(b["status"] == "Discharging" for b in batteries):
        return True
    mains = [s for s in supplies if s["type"] == "Mains"]
    return bool(mains) and all(m["online"] == "0" for m in mains)


def gpu_name() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return ""


# ------------------------------------------------------------------ projects
def current_project(preferred: str | None = None) -> Project | None:
    names = list_projects()
    if not names:
        return None
    if preferred is None:
        try:
            preferred = (HOME / "last_project").read_text().strip()
        except OSError:
            preferred = None
    return Project.load(preferred if preferred in names else names[0])


def remember_project(name: str) -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    (HOME / "last_project").write_text(name)


def create_project(phrase: str) -> Project:
    phrase = (phrase or "").strip()
    if len(phrase) < 3:
        raise ValueError("Type the words you want to say to wake it, for example “hello computer”.")
    return Project.create(phrase)


def phrase_warning(phrase: str) -> str:
    letters = re.sub(r"[^a-z]", "", (phrase or "").lower())
    if letters and len(letters) < 8:
        return "That's quite short. Short wake words get set off by other words; two words work better."
    return ""


# ------------------------------------------------------------------ what's done
def runs(p: Project) -> list[str]:
    return sorted((d.name for d in p.path("runs").glob("*") if (d / f"{p.name}.tflite").exists()), reverse=True)


def _wavs(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.wav")) if folder.exists() else []


def n_rec(p: Project, kind: str, session: str) -> int:
    return len(_wavs(R.rec_dir(p) / kind / slugify(session)))


def n_wake(p: Project) -> int:
    base = R.rec_dir(p) / "wake"
    return sum(len(_wavs(d)) for d in base.iterdir() if d.is_dir()) if base.exists() else 0


def n_voices(p: Project) -> tuple[int, int, bool]:
    """(kept practice clips, thrown away, has the quality check run)."""
    rows = [r for r in T.counts(p) if r["set"] == "positive"]
    kept = sum(r["kept"] for r in rows)
    rej = sum(r["rejected by Whisper"] for r in rows)
    checked = any((d / "whisper.json").exists() for d in p.path("clips", "positive").glob("*")) if kept or rej else False
    return kept, rej, checked


def latest_report(p: Project):
    for r in runs(p):
        f = p.path("runs", r, "report.json")
        if f.exists():
            return r, json.loads(f.read_text())
    return None, None


def done_flags(p: Project | None) -> list[bool]:
    """[wake word chosen, sound-alikes confirmed, enough recordings, practice voices ready, trained and tested]"""
    if p is None:
        return [False] * 5
    kept, _, checked = n_voices(p)
    _, rep = latest_report(p)
    return [True, bool(p.sounds_done or p.adopted), n_wake(p) >= MIN_WAKE, kept >= 100 and (checked or bool(p.adopted)), rep is not None]


def reach_of(flags: list[bool]) -> int:
    n = 0
    for f in flags:
        if not f:
            break
        n += 1
    return n


def job_step(job: dict | None) -> int | None:
    if job and job["running"]:
        return 3 if "practice" in job["title"].lower() else 4
    return None


# ------------------------------------------------------------------ recording
def phases(p: Project):
    """Round 1, round 2, and (only when your voice will be cloned) three sentences."""
    base = [x for x in PHASES if x[0] != "reference" or (p.clone_count > 0 and not p.adopted)]
    extra = [("wake", f"round {3 + i}", ROUND_SIZE) for i in range(p.extra_rounds)]
    wake = [x for x in base if x[0] == "wake"]
    return wake + extra + [x for x in base if x[0] != "wake"]


def current_phase(p: Project):
    for kind, sess, target in phases(p):
        if n_rec(p, kind, sess) < target:
            return kind, sess, target
    return None


def prompt_for(p: Project, kind: str, sess: str) -> tuple[str, str]:
    """(big text, hint) for the next recording of this phase; deterministic so saving matches what's shown."""
    done = n_rec(p, kind, sess)
    if kind == "wake":
        phrase = (p.display or (p.accepted[0] if p.accepted else "your wake word"))
        intro = ""
        if done == 0:
            intro = ("Where you'd normally talk to it. " if sess == "round 1" else
                     "Somewhere different: another room, or further away. ")
        return phrase, intro + R.WAKE_PROMPTS[done % len(R.WAKE_PROMPTS)]
    return R.REFERENCE_SENTENCES[done % len(R.REFERENCE_SENTENCES)], "Read this sentence out loud, in your normal voice"


def phase_title(sess: str) -> str:
    if sess == "sentences":
        return "Last bit: read 3 sentences"
    return {"round 1": "Round 1", "round 2": "Round 2"}.get(sess, sess.capitalize()) + (
        " (kept back for testing)" if sess == "round 2" else "")


TIPS = {"too short": "That was too short.", "very quiet": "That was too quiet: move closer.",
        "clipping (too loud)": "That was too loud: move back a little.",
        "long: say just the phrase": "Say only the phrase, then stop."}


def save_clip(p: Project, audio_16k: np.ndarray) -> tuple[bool, str]:
    """Save one captured clip for the current phase. (ok, message). Bad clips are removed again with a reason."""
    ph = current_phase(p)
    if ph is None:
        return False, "Everything is recorded."
    kind, sess, _ = ph
    big, _ = prompt_for(p, kind, sess)
    q = R.save_recording(p, kind, sess, audio_16k, 16000, "me", big if kind == "reference" else "")
    problems = [x for x in q["problems"] if not (kind == "reference" and x.startswith("long"))]
    print(f"clip: {q['seconds']}s peak {q['peak']} rms {q['rms_db']} dB problems {problems}", flush=True)
    if problems:
        f = Path(q["path"])
        f.unlink(missing_ok=True)
        f.with_suffix(".txt").unlink(missing_ok=True)
        return False, " ".join(TIPS.get(x, x) for x in problems)
    return True, ""


def undo_rec(p: Project) -> bool:
    best = None
    for kind, sess, _ in phases(p):
        for f in _wavs(R.rec_dir(p) / kind / slugify(sess)):
            if best is None or f.stat().st_mtime > best.stat().st_mtime:
                best = f
    if best is None:
        return False
    best.unlink()
    best.with_suffix(".txt").unlink(missing_ok=True)
    return True


def redo_phase(p: Project, sess: str) -> int:
    """Delete one round / the sentences so they can be recorded again."""
    n = 0
    for kind, name, _ in phases(p):
        if name == sess:
            d = R.rec_dir(p) / kind / slugify(name)
            for f in list(d.glob("*.wav")) + list(d.glob("*.txt")):
                f.unlink()
                n += f.suffix == ".wav"
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
    (R.rec_dir(p) / "holdout.yaml").unlink(missing_ok=True)
    return n


def phase_label(sess: str) -> str:
    return "the three sentences" if sess == "sentences" else sess


def clear_recs(p: Project) -> int:
    base = R.rec_dir(p)
    n = 0
    for f in list(base.glob("*/*/*.wav")) + list(base.glob("*/*/*.txt")):
        f.unlink()
        n += f.suffix == ".wav"
    for d in list(base.glob("*/*")) + list(base.glob("*")):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    (base / "holdout.yaml").unlink(missing_ok=True)
    return n


def mic_verdict(noise_db: float, speech_db: float) -> tuple[bool, str]:
    """From a few seconds of 'say anything': noise floor and loudest speech, both dBFS."""
    if speech_db < -50:
        return False, "I can't hear you. The microphone may be muted, or the wrong one is selected."
    if noise_db > -42:
        return False, "It's quite noisy here. Try somewhere quieter, with the TV and fans off."
    if speech_db - noise_db < 18:
        return False, "You're a bit quiet compared with the room. Move closer to the microphone."
    return True, "Sounds good."


# ------------------------------------------------------------------ practice voices / training
def voices_args(p: Project) -> list[str]:
    engines = [e for e in T.available() if not (e == "clone" and not R.split(p)["reference"])]
    if not engines:
        raise RuntimeError("No voice engine is installed. Run ./studio doctor.")
    return ["pipeline", p.name, "--from", "generate", "--stop", "check", "--engines", ",".join(engines)]


def training_args(p: Project) -> list[str]:
    return ["pipeline", p.name, "--from", "features"]


def voices_text(p: Project) -> str:
    kept, rej, checked = n_voices(p)
    if p.adopted and kept:
        return f"Using the {kept:,} practice voices from your earlier training ({p.adopted}). Nothing to do here."
    if kept == 0 and not rej:
        return ("Other voices will say your wake word thousands of times, so it learns it isn't only you. "
                "Each one is checked by listening, and poor ones are thrown away. This can take up to an hour. "
                "You can close the app; it keeps going.")
    if not checked:
        return "The voices are made. One more press finishes the quality check."
    return f"{kept:,} good practice clips kept. {rej:,} were thrown away for not clearly saying the wake word."


def training_info(p: Project) -> tuple[list[str], bool]:
    """(lines to show, can start)"""
    lines, can = [], True
    missing = D.ready()
    if missing:
        can = False
        lines.append("A one-time download is needed first (about 20 GB of background sounds): " + ", ".join(missing) + ".")
    if on_battery():
        can = False
        lines.append("Plug the computer in first. Training works the graphics card hard.")
    gpu = gpu_name()
    lines.append(f"{gpu}: expect about {max(1, round(p.steps / STEPS_PER_MIN))} minutes." if gpu else
                 "No graphics card found: this will take many hours.")
    sp = R.split(p)
    if p.tv:
        lines.append("TV and film dialogue is mixed into training, so it learns to ignore TV.")
    lines.append(f"Learning from {len(sp['train_wake'])} recordings of you; {len(sp['test_wake'])} are kept back to test it fairly.")
    if sp["note"]:
        lines.append(sp["note"].strip())
    return lines, can


# ------------------------------------------------------------------ results
def explain(p: Project, r: dict) -> tuple[str, str, list[str], float]:
    """(verdict level 'good'|'ok'|'bad', headline, detail lines, cutoff)"""
    rec = r["recommended"]
    c = rec["cutoff"]
    i = min(range(len(r["cutoffs"])), key=lambda k: abs(r["cutoffs"][k] - c))
    lines, yours = [], None
    for name, v in r["positive"].items():
        pct = v["recall"][i] * 100
        if name.startswith("your voice"):
            yours = pct
        lines.append(f"{name}: woke {pct:.0f}% of the time")
    faph = None
    if r.get("ambient"):
        faph = r["ambient"]["faph"][i]
        lines.append(f"Background chatter: about one false wake-up every {1 / faph:.0f} hours" if faph > 0 else
                     f"Background chatter: no false wake-ups in {r['ambient']['hours']} hours")
    if r.get("tv"):
        tf = r["tv"]["faph"][i]
        lines.append(f"TV and films: about one false wake-up every {1 / tf:.0f} hours" if tf > 0 else
                     f"TV and films: no false wake-ups in {r['tv']['hours']} hours")
    worst = sorted(r["near_miss_phrases"].items(), key=lambda kv: -kv[1]["false_rate"][i])
    for phrase, v in [(k, v) for k, v in worst if v["false_rate"][i] > 0.05][:3]:
        lines.append(f"It sometimes wakes for “{phrase}” ({v['false_rate'][i] * 100:.0f}%)")
    score = yours if yours is not None else (min(v["recall"][i] for v in r["positive"].values()) * 100 if r["positive"] else 0)
    ok_faph = faph is None or faph <= max(p.max_faph * 1.5, 0.3)
    if score >= 85 and ok_faph:
        return "good", f"It should work well: it woke for you {score:.0f}% of the time.", lines, c
    if score >= 85:
        return "ok", f"It wakes well ({score:.0f}%) but sets itself off too often.", lines, c
    if score >= 60:
        return "ok", f"It works, but not reliably ({score:.0f}%). Another round of recordings in a new place usually helps most.", lines, c
    return "bad", f"Not good enough yet ({score:.0f}%). Record more of your voice, in different places, then train again.", lines, c


ESPHOME_SNIPPET = """micro_wake_word:
  models:
    - model: wake_words/{name}.json   # put both files in your ESPHome config folder under wake_words/
"""


# ------------------------------------------------------------------ comparing models
def _at(r: dict, i: int) -> dict:
    out = {"pos": {k: v["recall"][i] for k, v in r["positive"].items()},
           "tv": r["tv"]["faph"][i] if r.get("tv") else None,
           "chatter": r["ambient"]["faph"][i] if r.get("ambient") else None}
    nm = [v["false_rate"][i] for v in r.get("near_miss_phrases", {}).values()]
    out["near"] = sum(nm) / len(nm) if nm else None
    return out


def compare_rows(p: Project) -> tuple[list[dict], str]:
    """One row per tested model, each at the cutoff where it wakes about as often as the others do for the same
    test voices, so false wake-ups can be compared fairly. Returns (rows, which test voices were used)."""
    reports = [json.loads(f.read_text()) for f in list(p.path("runs").glob("*/report.json")) +
               list(p.path("comparisons").glob("*.json"))]
    if not reports:
        return [], ""
    keys = [k for r in reports for k in r["positive"] if k.endswith("— clean")]
    yours = [k for k in keys if k.startswith("your voice")]
    key = yours[0] if yours else next((k for k in keys if k.startswith("British")), keys[0] if keys else None)
    if key is None:
        return [], ""
    best = [max(r["positive"][key]["recall"]) for r in reports if key in r["positive"]]
    target = min(0.9, min(best)) if best else 0.9
    rows = []
    for r in reports:
        rec = r["positive"].get(key)
        if rec is None:
            continue
        ok = [i for i, x in enumerate(rec["recall"]) if x >= target]
        i = ok[-1] if ok else max(range(len(rec["recall"])), key=lambda k: rec["recall"][k])
        m = _at(r, i)
        rows.append({"model": r["label"], "cutoff": r["cutoffs"][i], "pos": m["pos"], "tv": m["tv"],
                     "chatter": m["chatter"], "near": m["near"]})
    rows.sort(key=lambda x: (x["tv"] if x["tv"] is not None else 9e9))
    return rows, f"{key.split(' — ')[0]}, matched at about {target * 100:.0f}% wake rate"


# ------------------------------------------------------------------ sounds like
def accent_list(p: Project) -> list[str]:
    return ["british", "american"] if p.accent == "mixed" else [p.accent]


def set_accents(p: Project, british: bool, american: bool) -> None:
    p.accent = "mixed" if british and american else ("american" if american else "british")
    p.save()


def sound_ideas(p: Project) -> dict:
    """Lists for the 'Sounds like' step: [(text, ticked)] for spellings that should wake it and for words to ignore."""
    from . import suggest as S
    phrase = (p.display or p.accepted[0]).lower()
    mine = [a for a in p.accepted if a.lower() != phrase]
    mine += [t for t in p.tts_texts if t.lower() != phrase and t not in mine]
    same = [(t, True) for t in dict.fromkeys(mine)]
    have = {t for t, _ in same} | {phrase}
    same += [(t, us and len(same) < 3) for t, us in S.sounds_same(phrase, accent_list(p)) if t not in have]
    ign = [(t, True) for t in p.negatives]
    have = {t for t, _ in ign}
    new = [t for t in S.sounds_close(phrase, 60, accent_list(p)) if t not in have and t not in {s for s, _ in same}]
    ign += [(t, i < 10) for i, t in enumerate(new[:36])]
    return {"phrase": phrase, "same": same, "ignore": ign}


def save_sounds(p: Project, same: list[str], ignore: list[str]) -> None:
    phrase = (p.display or p.accepted[0]).lower()
    same = [s for s in dict.fromkeys(x.strip().lower() for x in same) if s and s != phrase]
    p.accepted = [phrase] + same
    p.tts_texts = list(dict.fromkeys([phrase] + same))
    p.negatives = list(dict.fromkeys(x.strip().lower() for x in ignore if x.strip()))
    p.sounds_done = True
    p.save()
