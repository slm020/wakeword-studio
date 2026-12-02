"""Web UI (Gradio): a guided, one-step-at-a-time wizard.

Design rules (from usability research on wizards, onboarding and voice enrolment, see docs/UX.md):
  * one task per screen, one obvious primary button, plain words (no engine / model jargon up front);
  * a stepper that always shows where you are and what is done; you can't skip ahead of what's finished;
  * the app opens on the step the project is actually at (worked out from the files on disk);
  * everything optional lives under "Advanced"; empty states always say what to do next;
  * recording copies the familiar "say it N times" voice-assistant set-up: a big prompt, a progress bar,
    each clip saved the moment you stop talking.
Every long job still runs in the background through the same CLI commands.
"""
from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

from . import check as C
from . import data as D
from . import jobs as J
from . import recordings as R
from . import tts as T
from .config import HOME, Project, list_projects, slugify

WHISPER_MODELS = ["openai/whisper-tiny", "openai/whisper-base", "openai/whisper-small", "openai/whisper-medium",
                  "openai/whisper-large-v3-turbo"]

STEP_NAMES = ["Wake word", "Your voice", "Practice voices", "Training", "Try it & install"]
STEP_ICONS = ["✏️", "🎤", "🗣️", "🧠", "🎉"]
EXAMPLES = ["hey computer", "okay computer", "hello assistant", "hey jarvis"]
MIN_WAKE = 20          # fewest recordings of you that we let you move on with
ROUND_SIZE = 25        # recordings per round
N_SENTENCES = 3        # sentences read aloud so a voice clone can be made
STEPS_PER_MIN = 780    # measured on an RTX A2000 laptop GPU

CSS = """
.ws-big {font-size: 2.2rem; font-weight: 700; text-align: center; margin: .4em 0 .1em; line-height: 1.2}
.ws-hint {font-size: 1.15rem; text-align: center; opacity: .8; margin-bottom: .6em}
.ws-bar {height: 14px; background: var(--border-color-primary); border-radius: 7px; overflow: hidden; margin: .4em 0}
.ws-bar > div {height: 100%; background: var(--color-accent); transition: width .4s}
.ws-card {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 1em 1.2em; margin: .5em 0}
.ws-small {font-size: .9rem; opacity: .75; text-align: center}
.ws-lead {font-size: 1.1rem}
.ws-prompt {min-height: 9.5rem}
.ws-prompt-wrap {min-height: 9.5rem}
#rec-mic, #try-mic {min-height: 190px}
/* keep Record/Stop in exactly the same place: controls first, level meter and timer underneath */
#rec-mic .component-wrapper, #try-mic .component-wrapper {display:flex !important; flex-direction:column}
#rec-mic .controls, #try-mic .controls {order:-1}
.ws-msg {min-height: 3.2rem}
.ws-head {display:flex; align-items:center; gap:.8em; margin:.2em 0 .6em}
.ws-head .ic {font-size:2.4rem; background:var(--color-accent-soft); border-radius:16px; width:3.6rem; height:3.6rem; display:flex; align-items:center; justify-content:center}
.ws-head h2 {margin:0; font-size:1.6rem} .ws-head p {margin:0; opacity:.75}
.ws-cards {display:flex; gap:.8em; flex-wrap:wrap; margin:.6em 0}
.ws-cards > div {flex:1; min-width:180px; border:1px solid var(--border-color-primary); border-radius:12px; padding:.8em 1em}
.ws-cards .ic {font-size:1.8rem; display:block; margin-bottom:.2em}
"""


# ------------------------------------------------------------------ small helpers
def _lines(text: str) -> list[str]:
    return [l.strip() for l in (text or "").splitlines() if l.strip()]


def _proj(name: str) -> Project:
    if not name:
        raise gr.Error("Start by typing your wake word on the first step")
    return Project.load(name)


def _start(title: str, args: list[str]) -> str:
    try:
        J.start(title, args)
        return f"Started: {title}"
    except RuntimeError as e:
        raise gr.Error(str(e))


def _gpu() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return f"{torch.cuda.get_device_name(0)}"
    except Exception:
        pass
    return ""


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
        return False   # desktops, servers, containers: an odd 'Mains offline' entry means nothing
    if any(b["status"] == "Discharging" for b in batteries):
        return True
    mains = [s for s in supplies if s["type"] == "Mains"]
    return bool(mains) and all(m["online"] == "0" for m in mains)


def runs(p: Project) -> list[str]:
    return sorted((d.name for d in p.path("runs").glob("*") if (d / f"{p.name}.tflite").exists()), reverse=True)


def hdr(icon: str, title: str, sub: str = "") -> str:
    return (f"<div class='ws-head'><div class='ic'>{icon}</div><div><h2>{html.escape(title)}</h2>"
            f"<p>{html.escape(sub)}</p></div></div>")


def cards(items: list[tuple[str, str, str]]) -> str:
    return "<div class='ws-cards'>" + "".join(
        f"<div><span class='ic'>{i}</span><b>{html.escape(t)}</b><br>{html.escape(d)}</div>" for i, t, d in items) + "</div>"


def bar(frac: float, label: str = "") -> str:
    frac = max(0.0, min(1.0, frac))
    return (f"<div class='ws-bar'><div style='width:{frac * 100:.0f}%'></div></div>"
            + (f"<div class='ws-small'>{html.escape(label)}</div>" if label else ""))


def _wavs(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.wav")) if folder.exists() else []


# ------------------------------------------------------------------ what has been done (read from disk)
PHASES = [("wake", "round 1", ROUND_SIZE), ("wake", "round 2", ROUND_SIZE), ("reference", "sentences", N_SENTENCES)]


def n_rec(p: Project, kind: str, session: str) -> int:
    return len(_wavs(R.rec_dir(p) / kind / slugify(session)))


def n_wake(p: Project) -> int:
    base = R.rec_dir(p) / "wake"
    return sum(len(_wavs(d)) for d in base.iterdir() if d.is_dir()) if base.exists() else 0


def n_voices(p: Project) -> tuple[int, int, bool]:
    """(kept positive clips, rejected positive clips, has the Whisper check run)."""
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
    """[wake word chosen, enough recordings, practice voices ready, trained and tested]"""
    if p is None:
        return [False] * 4
    kept, _, checked = n_voices(p)
    run, rep = latest_report(p)
    return [True, n_wake(p) >= MIN_WAKE, kept >= 100 and checked, rep is not None]


def reach_of(flags: list[bool]) -> int:
    n = 0
    for f in flags:
        if not f:
            break
        n += 1
    return n          # highest step that may be opened (0-4)


def current_phase(p: Project):
    for kind, sess, target in PHASES:
        if n_rec(p, kind, sess) < target:
            return kind, sess, target
    return None


def prompt_for(p: Project, kind: str, sess: str) -> tuple[str, str]:
    """(big text, small hint) for the next recording of this phase: deterministic, so saving matches display."""
    done = n_rec(p, kind, sess)
    if kind == "wake":
        phrase = (p.display or p.accepted[0] if p.accepted else "your wake word")
        intro = ""
        if done == 0:
            intro = ("Stand or sit where you'd normally talk to it. " if sess == "round 1" else
                     "Move to a different spot (another room, or further away). ")
        return f"Say “{phrase}”", intro + R.WAKE_PROMPTS[done % len(R.WAKE_PROMPTS)]
    return R.REFERENCE_SENTENCES[done % len(R.REFERENCE_SENTENCES)], "Read this sentence out loud, in your normal voice"


# ------------------------------------------------------------------ step 1: project
def project_fields(name):
    p = _proj(name)
    return (p.display, "\n".join(p.tts_texts), "\n".join(p.accepted), "\n".join(p.negatives), p.accent,
            p.piper_count, p.kokoro_count, p.clone_count, p.design_count, p.whisper_style, p.negative_count,
            p.test_count, p.whisper_model, p.steps, p.clip_ms, p.real_weight, p.real_repeat, p.max_faph,
            p.sliding_window, p.author)


def save_project(name, display, tts, acc, neg, accent, piper, kokoro, clone, design, whisper_style, negn, testn,
                 wmodel, steps, clip_ms, real_w, real_rep, max_faph, window, author):
    p = _proj(name)
    if not _lines(tts) or not _lines(acc):
        raise gr.Error("Fill in both 'what the voices say' and 'what Whisper should hear'")
    p.display, p.tts_texts, p.accepted, p.negatives = display.strip(), _lines(tts), _lines(acc), _lines(neg)
    hits = [n for n in p.negatives if C.contains(n, p.accepted)]
    p.accent, p.whisper_style, p.whisper_model, p.author = accent, bool(whisper_style), wmodel, author.strip()
    p.piper_count, p.kokoro_count, p.clone_count, p.design_count = int(piper), int(kokoro), int(clone), int(design)
    p.negative_count, p.test_count, p.steps, p.clip_ms = int(negn), int(testn), int(steps), int(clip_ms)
    p.real_weight, p.real_repeat, p.max_faph, p.sliding_window = float(real_w), int(real_rep), float(max_faph), int(window)
    p.save()
    msg = f"✅ Saved."
    if hits:
        msg += f" ⚠️ These near-misses contain the wake word itself and will be dropped by the check: {hits}"
    return msg


def start_project(phrase):
    phrase = (phrase or "").strip()
    if len(phrase) < 3:
        raise gr.Error("Type the words you want to say to wake it, for example “hello computer”")
    p = Project.create(phrase)
    return gr.update(choices=list_projects(), value=p.name), 1


def phrase_warning(phrase: str) -> str:
    letters = re.sub(r"[^a-z]", "", (phrase or "").lower())
    if not letters:
        return ""
    if len(letters) < 8:
        return ("⚠️ That's quite short. Short wake words get set off by other words. Two or three words of "
                "about 8+ letters in total (like “hey computer”) work much better.")
    return ""


# ------------------------------------------------------------------ step 2: record
def save_rec(name, audio):
    p = _proj(name)
    ph = current_phase(p)
    if ph is None:
        return "You've recorded everything: press **Next**."
    if audio is None:
        return ""
    kind, sess, _ = ph
    sr, data = audio
    big, _ = prompt_for(p, kind, sess)
    q = R.save_recording(p, kind, sess, np.asarray(data), int(sr), "me", big if kind == "reference" else "")
    problems = [x for x in q["problems"] if not (kind == "reference" and x.startswith("long"))]
    if problems:
        f = Path(q["path"])
        f.unlink(missing_ok=True)
        f.with_suffix(".txt").unlink(missing_ok=True)
        tips = {"too short": "that was too short, so say the whole phrase",
                "very quiet": "that was too quiet, so move closer or speak up",
                "clipping (too loud)": "that was too loud, so move back a little",
                "long: say just the phrase": "say only the phrase, then stop"}
        why = "; ".join(tips.get(x, x) for x in problems)
        return f"🔁 Not saved: {why}. Try that one again."
    return "✅ Got it."


def undo_rec(name):
    p = _proj(name)
    best = None
    for kind, sess, _ in PHASES:
        for f in _wavs(R.rec_dir(p) / kind / slugify(sess)):
            if best is None or f.stat().st_mtime > best.stat().st_mtime:
                best = f
    if best is None:
        return "Nothing to undo."
    best.unlink()
    best.with_suffix(".txt").unlink(missing_ok=True)
    return "Removed your last recording."


def clear_recs(name):
    """Delete every recording of the user's voice for this project (files only; practice voices are untouched)."""
    p = _proj(name)
    base = R.rec_dir(p)
    n = 0
    for f in list(base.glob("*/*/*.wav")) + list(base.glob("*/*/*.txt")):
        f.unlink()
        n += f.suffix == ".wav"
    for d in list(base.glob("*/*")) + list(base.glob("*")):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    (base / "holdout.yaml").unlink(missing_ok=True)
    return f"🗑️ Deleted {n} recordings. You're back at the start of round 1."


def import_recs(name, files):
    p = _proj(name)
    if not files:
        raise gr.Error("Choose audio files first")
    res = R.import_files(p, "wake", "imported", [f if isinstance(f, str) else f.name for f in files], "me", "")
    bad = sum(1 for r in res if r["problems"])
    return f"Imported {len(res)} files" + (f" ({bad} with warnings)" if bad else "")


def record_view(name):
    """(prompt html, progress html, summary md)"""
    if not name:
        return "", "", ""
    p = Project.load(name)
    ph = current_phase(p)
    total = n_wake(p)
    if ph is None:
        return ("<div class='ws-prompt'><div class='ws-big'>🎉 All recorded</div><div class='ws-hint'>Press <b>Next</b> "
                "to make practice voices.</div></div>", bar(1, "Finished"), "")
    kind, sess, target = ph
    big, hint = prompt_for(p, kind, sess)
    done = n_rec(p, kind, sess)
    title = {"round 1": "Round 1 of 2", "round 2": "Round 2 of 2: new spot, new distance",
             "sentences": "Last bit: read 3 sentences (so I can make copies of your voice)"}[sess]
    prog = bar(done / target, f"{title}  ·  {done} of {target}")
    prompt = (f"<div class='ws-prompt'><div class='ws-big'>{html.escape(big)}</div>"
              f"<div class='ws-hint'>{html.escape(hint)}</div></div>")
    note = ""
    if total >= MIN_WAKE and kind == "wake":
        note = f"You can already press **Next** ({total} recordings), but more is better."
    elif kind == "wake":
        note = f"Keep going: I need at least {MIN_WAKE} recordings ({total} so far)."
    return prompt, prog, note


# ------------------------------------------------------------------ step 3: practice voices
def make_voices(name):
    p = _proj(name)
    if on_battery():
        raise gr.Error("This computer is on battery: plug it in first (voice making is heavy).")
    engines = [e for e in T.available() if not (e == "clone" and not R.split(p)["reference"])]
    if not engines:
        raise gr.Error("No voice engine is installed: run ./studio doctor")
    args = ["pipeline", p.name, "--from", "generate", "--stop", "check", "--engines", ",".join(engines)]
    return _start("Making practice voices", args)


def voices_view(name):
    if not name:
        return "", pd.DataFrame(), "No wake word yet."
    p = Project.load(name)
    kept, rej, checked = n_voices(p)
    if kept == 0 and not rej:
        md = ("I'll now make thousands of practice recordings of other voices saying your wake word, plus "
              "similar-sounding phrases it must ignore. Then each one is **checked by listening to it** (speech "
              "recognition) so that badly pronounced ones are thrown away.\n\nThis can take a while "
              "(up to an hour or so): press the button, then leave it. You can close this page; it keeps going.")
    elif not checked:
        md = "Voices made. Press the button again to finish the quality check."
    else:
        md = (f"✅ **{kept:,} good practice clips kept**, {rej:,} thrown away because they didn't clearly say "
              f"“{(p.accepted or [''])[0]}”.")
    rows = T.counts(p)
    tbl = pd.DataFrame(rows or [{"set": "nothing yet", "engine": "", "kept": 0, "rejected by Whisper": 0}])
    return md, tbl, ""


def sample_sets(name):
    if not name:
        return gr.update(choices=[])
    p = Project.load(name)
    sets = [f"{r['set']}/{r['engine']}" for r in T.counts(p)]
    sets += [f"rejected/{r['set']}/{r['engine']}" for r in T.counts(p) if r["rejected by Whisper"]]
    return gr.update(choices=sets, value=sets[0] if sets else None)


def samples(name, which):
    import random
    outs = [gr.update(value=None, label="")] * 6
    if not name or not which:
        return outs
    p = Project.load(name)
    folder = p.path("rejected", *which.split("/")[1:]) if which.startswith("rejected/") else p.path("clips", *which.split("/"))
    files = sorted(folder.glob("*.wav"))
    meta, heard = {}, {}
    for tsv in [folder / "voices.tsv", Path(str(folder).replace("/rejected/", "/clips/")) / "voices.tsv"]:
        if tsv.exists():
            for line in tsv.read_text().splitlines():
                parts = line.split("\t")
                if len(parts) >= 3:
                    meta[parts[0]] = f"{parts[1]} · \"{parts[2]}\""
    if (folder / "whisper.json").exists():
        heard = json.loads((folder / "whisper.json").read_text())
    pick = random.sample(files, min(6, len(files)))
    for i, f in enumerate(pick):
        label = meta.get(f.name, f.name) + (f" · heard: \"{heard[f.name]}\"" if f.name in heard else "")
        outs[i] = gr.update(value=str(f), label=label)
    return outs


def clear_voices(name):
    p = _proj(name)
    T.clear(p, "all")
    return "Cleared: press the button to make them again."


# ------------------------------------------------------------------ step 4: training
def train_view(name):
    """(markdown, can_start, show_datasets)"""
    if not name:
        return "", False, False
    p = Project.load(name)
    lines = []
    missing = D.ready()
    can = True
    if missing:
        can = False
        lines.append("📥 **One-time download needed** (the shared background sounds, about 20 GB): "
                     "press **Download** below. Missing: " + ", ".join(missing) + ".")
    if on_battery():
        can = False
        lines.append("🔌 **Plug the computer in first.** Training works the graphics card hard and a battery "
                     "won't last. This button unlocks as soon as it's plugged in.")
    gpu = _gpu()
    eta = max(1, round(p.steps / STEPS_PER_MIN)) if gpu else None
    if gpu:
        lines.append(f"Graphics card: **{gpu}**. Expect roughly **{eta} minutes**.")
    else:
        lines.append("⚠️ No graphics card found, so this will take many hours.")
    sp = R.split(p)
    lines.append(f"Learning from {len(sp['train_wake'])} recordings of you and thousands of practice clips. "
                 f"{len(sp['test_wake'])} of your recordings are kept back to test it fairly."
                 + (f"\n\nℹ️ {sp['note']}" if sp["note"] else ""))
    run, rep = latest_report(p)
    if rep is not None:
        lines.append("✅ You already have a trained and tested model: press **Next** to see how it did. "
                     "You can also train again.")
    return "\n\n".join(lines), can, bool(missing)


def start_training(name):
    p = _proj(name)
    if on_battery():
        raise gr.Error("Plug the computer in first.")
    return _start("Training and testing", ["pipeline", p.name, "--from", "features"])


# ------------------------------------------------------------------ step 5: results, try it, install
def explain(p: Project, run: str, r: dict) -> tuple[str, str]:
    """Plain-language verdict + details for a test report."""
    rec = r["recommended"]
    c = rec["cutoff"]
    i = min(range(len(r["cutoffs"])), key=lambda k: abs(r["cutoffs"][k] - c))
    lines, yours = [], None
    for name, v in r["positive"].items():
        pct = v["recall"][i] * 100
        if name.startswith("your voice"):
            yours = pct
        lines.append(f"- **{name}**: woke up **{pct:.0f}%** of the time ({v['n']} clips)")
    faph = None
    if r.get("ambient"):
        faph = r["ambient"]["faph"][i]
        if faph > 0:
            lines.append(f"- **Background chatter**: about **one false wake-up every {1 / faph:.0f} hours**")
        else:
            lines.append(f"- **Background chatter**: **no false wake-ups** in {r['ambient']['hours']} hours")
    worst = sorted(r["near_miss_phrases"].items(), key=lambda kv: -kv[1]["false_rate"][i])
    worst = [(k, v) for k, v in worst if v["false_rate"][i] > 0.05][:3]
    for phrase, v in worst:
        lines.append(f"- It sometimes wakes for **“{phrase}”** ({v['false_rate'][i] * 100:.0f}% of the time)")
    score = yours if yours is not None else (min(v["recall"][i] for v in r["positive"].values()) * 100
                                             if r["positive"] else 0)
    ok_faph = faph is None or faph <= max(p.max_faph * 1.5, 0.3)
    if score >= 85 and not ok_faph:
        head = (f"## 🟡 Wakes well, but sets itself off too often\nIt woke for you {score:.0f}% of the time, but "
                "it also woke by mistake on background talk. Recording more of your voice, or adding more "
                "near-miss phrases under Advanced in step 1, usually fixes this.")
    elif score >= 85:
        head = f"## ✅ Good: it should work well\nIt woke for you {score:.0f}% of the time."
    elif score >= 60:
        head = (f"## 🟡 It works, but not reliably\nIt woke for you {score:.0f}% of the time. "
                "Going back and recording another round or two in different places usually helps most.")
    else:
        head = (f"## 🔴 It isn't good enough yet\nIt woke for you only {score:.0f}% of the time. "
                "Go back to step 2 and record more of your voice (different places and moods), then train again.")
    if r.get("note"):
        lines.append(f"\nℹ️ {r['note']}")
    return head + "\n\n" + "\n".join(lines), f"{c}"


def try_it(name, run, audio, cutoff):
    from . import evaluate as E
    from . import audio as A
    p = _proj(name)
    if audio is None or not run:
        return "", None
    sr, data = audio
    a = A.to_mono_16k(np.asarray(data), int(sr))
    t, prob = E.trace(str(p.path("runs", run, f"{p.name}.tflite")), a, p.sliding_window)
    c = float(cutoff or 0.97)
    peak = float(prob.max()) if len(prob) else 0.0
    df = pd.DataFrame({"seconds": np.round(t, 2), "probability": prob})
    verdict = ("### ✅ That would have woken it" if peak > c else "### ❌ That would **not** have woken it") + \
              f"  \n(score {peak:.2f}; it needs more than {c})"
    return verdict, df


def do_export(name, run, cutoff, to):
    from .cli import export
    p = _proj(name)
    out = export(p, run, float(cutoff) if cutoff else None, (to or "").strip() or None)
    z = p.path("runs", run, f"{p.name}_{run}.zip")
    man = (out / f"{p.name}.json").read_text()
    yaml = f"""micro_wake_word:
  models:
    - model: wake_words/{p.name}.json   # put both files in your ESPHome config folder under wake_words/
"""
    return str(z), man, yaml


# ------------------------------------------------------------------ background job banner
def job_banner(name):
    """(html, visible, log text, stop-button visible)"""
    job = J.current()
    if not job:
        return "", False, "", False
    running = job["running"]
    failed = (not running) and job.get("exit") not in (0, 143)
    if not running and not failed:
        return "", False, "", False
    p = None
    try:
        p = Project.load(name) if name else None
    except Exception:
        pass
    prog = J.progress(job)
    frac, label = 0.0, ""
    m = re.search(r"training step (\d+)", prog)
    if m and p:
        n = int(m.group(1))
        frac = n / max(1, p.steps)
        el = (time.time() - job["started"]) / 60
        label = f"training step {n:,} of {p.steps:,}" + (f" · about {max(0, el / max(frac, .01) - el):.0f} min left"
                                                         if frac > .03 and running else "")
    else:
        m2 = re.search(r"([\w ]+?) (\d+)/(\d+)$", prog)
        if m2:
            frac = int(m2.group(2)) / max(1, int(m2.group(3)))
            label = f"{m2.group(1).strip()} {m2.group(2)} of {m2.group(3)}"
    title = html.escape(job["title"])
    if running:
        body = f"<b>⏳ {title}…</b> (you can close this page; it keeps going)" + \
               (bar(frac, label) if label else "<div class='ws-bar'><div style='width:100%;opacity:.25'></div></div>")
    else:
        body = f"<b>⚠️ {title} didn't finish.</b> Open “Details” below and send me the last lines."
    return f"<div class='ws-card'>{body}</div>", True, J.tail(job), running


# ------------------------------------------------------------------ layout
def build() -> gr.Blocks:
    projects = list_projects()
    with gr.Blocks(title="Wakeword Studio") as ui:
        gr.Markdown("# 🎙️ Wakeword Studio\nMake your own wake word, using your own voice.")
        step = gr.State(0)
        with gr.Row():
            proj = gr.Dropdown(projects, value=projects[0] if projects else None, label="Wake word project",
                               visible=len(projects) > 1)
        with gr.Row():
            stepper = [gr.Button(f"{STEP_ICONS[i]} {n}", size="sm") for i, n in enumerate(STEP_NAMES)]

        # ---- background job banner (only visible while something runs or failed)
        with gr.Group(visible=False) as job_box:
            job_html = gr.HTML()
            with gr.Row():
                with gr.Accordion("Details", open=False):
                    job_log = gr.Textbox(lines=10, max_lines=10, show_label=False, autoscroll=True)
                stop_btn = gr.Button("Stop", variant="stop", size="sm", scale=0)
        timer = gr.Timer(2.0)

        cols, back_btns, next_btns = [], [], []

        def nav(i):
            with gr.Row():
                if i > 0:
                    b = gr.Button("← Back", scale=1)
                    back_btns.append((i, b))
                else:
                    gr.Markdown("")
                if i < 4:
                    nb = gr.Button("Next →", variant="primary", scale=3, interactive=False)
                    next_btns.append((i, nb))

        # ================= STEP 1: wake word
        with gr.Column(visible=True) as c1:
            cols.append(c1)
            with gr.Column(visible=True) as welcome:
                gr.HTML(hdr("👋", "Welcome", "Make your own wake word, trained on your own voice.")
                        + cards([("✏️", "1. Pick the words", "Choose what you'll say."),
                                 ("🎤", "2. Say them", "About 50 times, in two spots."),
                                 ("🧠", "3. It learns", "The computer does the work (mostly waiting)."),
                                 ("🎉", "4. Use it", "Try it, then install it.")]))
                gr.Markdown("### What do you want to say to wake it?\nTap one, or type your own:")
                with gr.Row():
                    chips = [gr.Button(e, size="sm") for e in EXAMPLES]
                phrase_in = gr.Textbox(show_label=False, placeholder="or type your own, e.g. hello kitchen", max_lines=1)
                phrase_warn = gr.Markdown()
                start_btn = gr.Button("Let's go →", variant="primary", size="lg")
            with gr.Column(visible=False) as have_proj:
                have_md = gr.Markdown()
                with gr.Accordion("Start a different wake word", open=False):
                    phrase2 = gr.Textbox(show_label=False, placeholder="another wake word", max_lines=1)
                    start2_btn = gr.Button("Create it")
                with gr.Accordion("Advanced: pronunciation, near-misses and every setting", open=False):
                    gr.Markdown("Most people never need this. **Near-misses** are phrases that sound a bit like "
                                "the wake word but must *not* wake it. Never add exact sound-alikes.")
                    with gr.Row():
                        display = gr.Textbox(label="Name shown in ESPHome")
                        accent = gr.Radio(["british", "american", "mixed"], label="Accent of the practice voices")
                    with gr.Row():
                        tts_t = gr.Textbox(lines=4, label="How the practice voices spell it (one per line)")
                        acc_t = gr.Textbox(lines=4, label="What counts as correct when checking (real spelling)")
                        neg_t = gr.Textbox(lines=4, label="Near-misses that must NOT wake it")
                    with gr.Row():
                        n_piper = gr.Number(label="Piper clips", precision=0)
                        n_kokoro = gr.Number(label="Kokoro clips", precision=0)
                        n_clone = gr.Number(label="Clones of your voice", precision=0)
                        n_design = gr.Number(label="Invented voices", precision=0)
                        whisper_style = gr.Checkbox(label="Also whispered voices")
                    with gr.Row():
                        n_neg = gr.Number(label="Near-miss clips", precision=0)
                        n_test = gr.Number(label="Test clips per set", precision=0)
                        wmodel = gr.Dropdown(WHISPER_MODELS, label="Checking model")
                    with gr.Row():
                        steps = gr.Number(label="Training steps", precision=0)
                        clip_ms = gr.Number(label="Clip length ms (2000 for long phrases)", precision=0)
                        real_w = gr.Number(label="Weight of your recordings")
                        real_rep = gr.Number(label="Copies of each recording", precision=0)
                    with gr.Row():
                        max_faph = gr.Number(label="Accepted false wake-ups per hour")
                        window = gr.Number(label="ESPHome sliding window", precision=0)
                        author = gr.Textbox(label="Author (goes in the .json)")
                    save_btn = gr.Button("Save settings")
                    save_msg = gr.Markdown()
                nav(0)
        fields = [display, tts_t, acc_t, neg_t, accent, n_piper, n_kokoro, n_clone, n_design, whisper_style,
                  n_neg, n_test, wmodel, steps, clip_ms, real_w, real_rep, max_faph, window, author]

        # ================= STEP 2: your voice
        with gr.Column(visible=False) as c2:
            cols.append(c2)
            gr.HTML(hdr("🎤", "Say it out loud", "Press record, say the words, press stop. It saves by itself."))
            rec_prog = gr.HTML()
            rec_prompt = gr.HTML()
            mic = gr.Audio(sources=["microphone"], type="numpy", show_label=False, format="wav", elem_id="rec-mic")
            rec_msg = gr.Markdown(elem_classes="ws-msg")
            rec_note = gr.Markdown(elem_classes="ws-msg")
            with gr.Row():
                undo_btn = gr.Button("↩ Undo my last recording", size="sm")
            with gr.Row():
                clear_btn_rec = gr.Button("🗑️ Clear all my recordings…", size="sm", variant="stop")
            with gr.Row(visible=False) as clear_confirm:
                gr.Markdown("**Delete every recording of your voice for this wake word?** (Can't be undone.)")
                clear_yes = gr.Button("Yes, delete them all", variant="stop", size="sm")
                clear_no = gr.Button("No, keep them", size="sm")
            gr.Markdown("Round 2 is automatically kept back to test the finished model fairly, "
                        "so don't skip it if you can.", elem_classes="ws-small")
            with gr.Accordion("Advanced: use my phone, or upload recordings", open=False):
                gr.Markdown("**Phone:** close this and run `./studio ui --https`, then open `https://<this computer's "
                            "address>:7860` on the phone and accept the certificate warning once.\n\n"
                            "**Files:** drop audio files of you saying the wake word, one phrase per file.")
                files = gr.File(file_count="multiple", label="Audio files")
                imp_btn = gr.Button("Import them")
            nav(1)

        # ================= STEP 3: practice voices
        with gr.Column(visible=False) as c3:
            cols.append(c3)
            gr.HTML(hdr("🗣️", "Make the practice voices", "Other voices say your wake word so it learns it isn't only you.")
                    + cards([("🗣️", "Many voices", "Thousands of recordings of other people."),
                             ("👂", "Quality check", "Bad ones are thrown away automatically."),
                             ("🎯", "Look-alikes", "It also learns what NOT to wake for.")]))
            voices_md = gr.Markdown(elem_classes="ws-lead")
            gen_btn = gr.Button("Make practice voices", variant="primary", size="lg")
            gen_msg = gr.Markdown()
            with gr.Accordion("Advanced: listen to some, see the numbers, start again", open=False):
                cnt_tbl = gr.Dataframe(interactive=False)
                with gr.Row():
                    sample_set = gr.Dropdown(label="Listen to a set")
                    sample_btn = gr.Button("Random clips")
                players = [gr.Audio(interactive=False) for _ in range(6)]
                clear_btn = gr.Button("Delete all practice voices and start again", variant="stop")
            nav(2)

        # ================= STEP 4: training
        with gr.Column(visible=False) as c4:
            cols.append(c4)
            gr.HTML(hdr("🧠", "Train it", "The computer learns your wake word. You just wait."))
            train_md = gr.Markdown(elem_classes="ws-lead")
            with gr.Column(visible=False) as data_box:
                gr.Markdown("### One-time download")
                dl_parts = gr.CheckboxGroup([("Room echoes (30 MB)", "rirs"),
                                             ("Background music + sounds (~1.6 GB)", "background"),
                                             ("Everyday speech, chatter and noise (~20 GB)", "negatives")],
                                            value=["rirs", "background", "negatives"], label="Download")
                dl_btn = gr.Button("Download")
                link_dir = gr.Textbox(label="…or point at folders you already have (mit_rirs, fma_16k, negative_datasets)")
                link_btn = gr.Button("Use those folders")
            with gr.Row():
                train_btn = gr.Button("Train and test it", variant="primary", size="lg", scale=3)
                recheck_btn = gr.Button("🔌 I've plugged in: check again", scale=1)
            train_msg = gr.Markdown()
            nav(3)

        # ================= STEP 5: results, try, install
        with gr.Column(visible=False) as c5:
            cols.append(c5)
            res_md = gr.Markdown()
            gr.Markdown("### Try it yourself\nPress the microphone, say the wake word, press stop.")
            try_audio = gr.Audio(sources=["microphone"], type="numpy", show_label=False, format="wav", elem_id="try-mic")
            try_md = gr.Markdown()
            gr.Markdown("### Install it")
            gr.Markdown("Download the two files, put them in your ESPHome config folder under `wake_words/`, "
                        "and add this to the speaker's YAML:")
            ex_yaml = gr.Code(language="yaml", show_label=False)
            ex_file = gr.File(label="Download both files (.zip)")
            with gr.Accordion("Advanced: details, cutoff, other runs", open=False):
                run_dd = gr.Dropdown(label="Which training run")
                rep_tbl = gr.Dataframe(interactive=False, wrap=True)
                try_plot = gr.LinePlot(x="seconds", y="probability", y_lim=[0, 1], height=220)
                ex_cut = gr.Number(label="Cutoff (blank = the tested recommendation)")
                ex_to = gr.Textbox(label="Also copy the files to this folder (optional)")
                ex_btn = gr.Button("Export again")
                ex_json = gr.Code(language="json", label="Manifest")
            nav(4)
            cut_state = gr.State(None)

        # ------------------------------------------------------------ refresh: everything that depends on disk state
        def refresh(name, st, seen):
            out = {}
            names = list_projects()
            out[proj] = gr.update(choices=names, visible=len(names) > 1)
            p = Project.load(name) if name and name in names else None
            flags = done_flags(p)
            reach = reach_of(flags)
            st = max(0, min(int(st or 0), reach))
            out[step] = st
            for i, b in enumerate(stepper):
                mark = "✔ " if i < 4 and flags[i] and i < reach else ""
                out[b] = gr.update(value=f"{mark or STEP_ICONS[i] + " "}{STEP_NAMES[i]}", variant="primary" if i == st else "secondary",
                                   interactive=i <= reach)
            for i, c in enumerate(cols):
                out[c] = gr.update(visible=i == st)
            for i, b in next_btns:
                out[b] = gr.update(interactive=flags[i])
            out[welcome] = gr.update(visible=p is None)
            out[have_proj] = gr.update(visible=p is not None)
            if p is not None:
                out[have_md] = (f"## Your wake word: **“{p.display or p.accepted[0]}”**\nHappy with it? Press **Next**. "
                                f"{phrase_warning(p.accepted[0] if p.accepted else '')}")
                prompt, prog, note = record_view(name)
                out[rec_prompt], out[rec_prog], out[rec_note] = prompt, prog, note
                md3, tbl3, _ = voices_view(name)
                out[voices_md], out[cnt_tbl] = md3, tbl3
                out[sample_set] = sample_sets(name)
                busy = bool((J.current() or {}).get("running"))
                kept, rej, checked = n_voices(p)
                out[gen_btn] = gr.update(interactive=not busy,
                                         value="Make practice voices" if not kept else
                                         ("Finish the check" if not checked else "Make them again"))
                md4, can, show_data = train_view(name)
                out[train_md] = md4
                out[train_btn] = gr.update(interactive=can and not busy)
                out[data_box] = gr.update(visible=show_data)
                rs = runs(p)
                run, rep = latest_report(p)
                out[run_dd] = gr.update(choices=rs, value=run or (rs[0] if rs else None))
                if rep is not None:
                    md5, cut = explain(p, run, rep)
                    out[res_md], out[cut_state] = md5, float(cut)
                    from . import evaluate as E
                    out[rep_tbl] = pd.DataFrame(E.summary_rows(rep))
                    try:
                        z, man, yaml = do_export(name, run, None, None)
                        out[ex_file], out[ex_json], out[ex_yaml] = z, man, yaml
                    except SystemExit:
                        pass
                else:
                    out[res_md] = ("## Nothing to show yet\nTrain the model first (step 4): this page then tells you, "
                                   "in plain words, how well it works.")
            else:
                out[rec_prompt] = out[rec_prog] = out[rec_note] = ""
            return out

        def load_fields(name):
            if not name or name not in list_projects():
                return [gr.update()] * len(fields)
            return list(project_fields(name))

        def auto_step(name):
            p = Project.load(name) if name and name in list_projects() else None
            job = J.current()
            if job and job["running"] and p:
                t = job["title"].lower()
                return 2 if "practice" in t else 3
            return reach_of(done_flags(p))

        seen = gr.State("")
        all_outs = ([proj, step] + stepper + cols + [b for _, b in next_btns] +
                    [welcome, have_proj, have_md, rec_prompt, rec_prog, rec_note, voices_md, cnt_tbl, sample_set,
                     gen_btn, train_md, train_btn, data_box, run_dd, res_md, cut_state, rep_tbl, ex_file, ex_json,
                     ex_yaml])
        ins = [proj, step, seen]

        # load / project change
        def init(n):
            names = list_projects()
            n = n if n in names else (names[0] if names else None)
            return gr.update(choices=names, value=n, visible=len(names) > 1), auto_step(n)

        ui.load(init, proj, [proj, step]).then(refresh, ins, all_outs).then(load_fields, proj, fields)
        proj.change(load_fields, proj, fields).then(refresh, ins, all_outs)

        # stepper + back/next
        for i, b in enumerate(stepper):
            b.click(lambda i=i: i, None, step).then(refresh, ins, all_outs)
        for i, b in back_btns:
            b.click(lambda s: s - 1, step, step).then(refresh, ins, all_outs)
        for i, b in next_btns:
            b.click(lambda s: s + 1, step, step).then(refresh, ins, all_outs)

        # step 1
        for c_, e_ in zip(chips, EXAMPLES):
            c_.click(lambda e=e_: e, None, phrase_in)
        phrase_in.change(phrase_warning, phrase_in, phrase_warn)
        for b, box in ((start_btn, phrase_in), (start2_btn, phrase2)):
            b.click(start_project, box, [proj, step]).then(load_fields, proj, fields).then(refresh, ins, all_outs)
        phrase_in.submit(start_project, phrase_in, [proj, step]).then(load_fields, proj, fields).then(refresh, ins, all_outs)
        save_btn.click(save_project, [proj] + fields, save_msg).then(refresh, ins, all_outs)

        # step 2
        mic.stop_recording(save_rec, [proj, mic], rec_msg).then(lambda: None, None, mic).then(refresh, ins, all_outs)
        undo_btn.click(undo_rec, proj, rec_msg).then(refresh, ins, all_outs)
        clear_btn_rec.click(lambda: (gr.update(visible=True), gr.update(visible=False)), None,
                            [clear_confirm, clear_btn_rec])
        clear_no.click(lambda: (gr.update(visible=False), gr.update(visible=True)), None, [clear_confirm, clear_btn_rec])
        clear_yes.click(clear_recs, proj, rec_msg).then(
            lambda: (gr.update(visible=False), gr.update(visible=True)), None, [clear_confirm, clear_btn_rec]
        ).then(refresh, ins, all_outs)
        imp_btn.click(import_recs, [proj, files], rec_msg).then(refresh, ins, all_outs)

        # step 3
        gen_btn.click(make_voices, proj, gen_msg).then(refresh, ins, all_outs)
        sample_btn.click(samples, [proj, sample_set], players)
        clear_btn.click(clear_voices, proj, gen_msg).then(refresh, ins, all_outs)

        # step 4
        train_btn.click(start_training, proj, train_msg).then(refresh, ins, all_outs)
        recheck_btn.click(lambda: None, None, None).then(refresh, ins, all_outs)
        dl_btn.click(lambda parts: _start("Downloading datasets", ["data", "--download", ",".join(parts)]),
                     dl_parts, train_msg)
        link_btn.click(lambda d: _start("Linking datasets", ["data", "--link", d]), link_dir, train_msg)

        # step 5
        try_audio.stop_recording(try_it, [proj, run_dd, try_audio, cut_state], [try_md, try_plot])
        ex_btn.click(do_export, [proj, run_dd, ex_cut, ex_to], [ex_file, ex_json, ex_yaml])

        # background job banner + refresh when a job finishes
        def tick_banner(name):
            h, vis, log, running = job_banner(name)
            return h, gr.update(visible=vis), log

        def tick_refresh(name, st, sn):
            job = J.current()
            key = f"{job['log']}:{job.get('exit')}" if job and not job["running"] else sn
            if key == sn:
                return {seen: sn}
            out = refresh(name, st, sn)
            out[seen] = key
            return out

        timer.tick(tick_banner, proj, [job_html, job_box, job_log])
        timer.tick(tick_refresh, ins, all_outs + [seen])
        stop_btn.click(lambda: J.stop(), None, None)
    return ui


def _tls() -> tuple[str, str]:
    d = HOME / "tls"
    cert, key = d / "cert.pem", d / "key.pem"
    if not cert.exists():
        d.mkdir(parents=True, exist_ok=True)
        if not shutil.which("openssl"):
            raise SystemExit("--https needs openssl installed")
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "3650",
                        "-subj", "/CN=wakeword-studio", "-keyout", str(key), "-out", str(cert)],
                       check=True, capture_output=True)
    return str(cert), str(key)


def launch(host: str = "127.0.0.1", port: int = 7860, https: bool = False) -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    kw = {}
    if https:
        cert, key = _tls()
        kw = {"ssl_certfile": cert, "ssl_keyfile": key, "ssl_verify": False}
        if host == "127.0.0.1":
            host = "0.0.0.0"
        print("HTTPS on: phones will warn about the self-signed certificate once; accept it to use the microphone.")
    build().queue().launch(server_name=host, server_port=port, allowed_paths=[str(HOME)], css=CSS,
                           theme=gr.themes.Soft(), **kw)
