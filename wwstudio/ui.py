"""Web UI (Gradio). Every long step runs as a background job through the same CLI commands."""
from __future__ import annotations

import json
import random
import shutil
import subprocess
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

from . import check as C
from . import data as D
from . import jobs as J
from . import recordings as R
from . import tts as T
from .config import HOME, Project, list_projects

WHISPER_MODELS = ["openai/whisper-tiny", "openai/whisper-base", "openai/whisper-small", "openai/whisper-medium",
                  "openai/whisper-large-v3-turbo"]

HELP = """
### How it works
1. **Wake word**: type the phrase. *What the voices say* can use phonetic spellings (e.g. `hey dobbee`);
   *what Whisper should hear* is the real spelling (`hey dobby`). Add **near-misses**: phrases that sound
   *close* but are clearly different words (`hello clara`, `hello clive`). Never add exact sound-alikes
   (`hey clawed` for `hey claude`): the model can't tell them apart and goes deaf.
2. **Record** yourself (and anyone else who will use it): 50-100 wake words across **several sessions**
   (different rooms, distances, moods). Whole sessions can be kept back for an honest test.
   Read 3-5 sentences as **voice-cloning references** so OmniVoice can make thousands of clips in your voice.
3. **Voices**: Piper (hundreds of speakers), Kokoro (natural), OmniVoice (clones of your references, and
   invented voices from descriptions, optionally whispered).
4. **Whisper check** drops synthetic clips that don't really say the wake word (and near-misses that do).
5. **Train** (needs the shared datasets once: ~20 GB).
6. **Test** the way an ESPHome speaker listens: your held-out voice, unseen synthetic voices, noise,
   near-misses and hours of background chatter. It recommends a cutoff.
7. **Export** the `.tflite` + `.json` for ESPHome `micro_wake_word`.
"""


# ------------------------------------------------------------------ helpers
def _lines(text: str) -> list[str]:
    return [l.strip() for l in (text or "").splitlines() if l.strip()]


def _proj(name: str) -> Project:
    if not name:
        raise gr.Error("Create or choose a project first")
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
            return f"GPU: {torch.cuda.get_device_name(0)}"
    except Exception:
        pass
    return "GPU: none found (CPU only: training will be slow)"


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


# ------------------------------------------------------------------ project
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
    msg = f"Saved {p.name}."
    if hits:
        msg += f" ⚠️ These near-misses contain the wake word itself and will be dropped by the check: {hits}"
    return msg


def create_project(phrase):
    if not (phrase or "").strip():
        raise gr.Error("Type the wake phrase, e.g. 'hello claude'")
    p = Project.create(phrase)
    return gr.update(choices=list_projects(), value=p.name), ""


# ------------------------------------------------------------------ record
def next_prompt(kind, name):
    if kind == "reference":
        return random.choice(R.REFERENCE_SENTENCES)
    if kind == "negative":
        p = Project.load(name) if name else None
        options = (p.negatives if p and p.negatives else []) + ["(say anything ordinary, e.g. 'hello, how are you')"]
        return random.choice(options)
    p = Project.load(name) if name else None
    phrase = (p.accepted[0] if p and p.accepted else "your wake word")
    return f"**{phrase}**: {random.choice(R.WAKE_PROMPTS)}"


def save_rec(name, kind, session, speaker, prompt, audio):
    p = _proj(name)
    if audio is None:
        raise gr.Error("Record something first")
    sr, data = audio
    text = prompt if kind == "reference" else ""
    q = R.save_recording(p, kind, session, np.asarray(data), int(sr), speaker, text)
    msg = f"Saved ({q['seconds']} s)." + (f" ⚠️ {', '.join(q['problems'])}" if q["problems"] else " ✅")
    return msg, None, next_prompt(kind, name), sessions_table(name), q["path"]


def import_recs(name, kind, session, speaker, prompt, files):
    p = _proj(name)
    if not files:
        raise gr.Error("Choose audio files first")
    text = ""  # imported references get transcribed by OmniVoice; the on-screen prompt is not what they say
    res = R.import_files(p, kind, session, [f if isinstance(f, str) else f.name for f in files], speaker, text)
    bad = sum(1 for r in res if r["problems"])
    return f"Imported {len(res)} files" + (f" ({bad} with warnings)" if bad else ""), sessions_table(name)


def sessions_table(name):
    if not name:
        return pd.DataFrame()
    rows = R.sessions(Project.load(name))
    return pd.DataFrame(rows or [{"kind": "", "session": "no recordings yet", "clips": 0, "testing": False}])


def holdout_choices(name):
    if not name:
        return gr.update(choices=[], value=[])
    rows = R.sessions(Project.load(name))
    keys = [f"{r['kind']}/{r['session']}" for r in rows if r["kind"] in ("wake", "negative")]
    return gr.update(choices=keys, value=[f"{r['kind']}/{r['session']}" for r in rows if r["testing"]])


def save_holdout(name, keys):
    p = _proj(name)
    R.set_holdout(p, keys or [])
    sp = R.split(p)
    return (f"Training on {len(sp['train_wake'])} of your wake words, testing on {len(sp['test_wake'])}. "
            + sp["note"]), sessions_table(name)


def flags_table(name):
    if not name:
        return pd.DataFrame()
    rows = C.recording_flags(Project.load(name))
    return pd.DataFrame(rows or [{"file": "", "kind": "", "session": "",
                                  "heard": "nothing flagged (run the Whisper check to transcribe recordings)"}])


def delete_rec(name, path):
    p = _proj(name)
    f = Path(path or "").resolve()
    if not str(f).startswith(str(R.rec_dir(p).resolve())) or not f.exists():
        raise gr.Error("Paste the full path of one of this project's recordings")
    f.unlink()
    f.with_suffix(".txt").unlink(missing_ok=True)
    return f"Deleted {f.name}", sessions_table(name), flags_table(name)


# ------------------------------------------------------------------ voices / check
def counts_table(name):
    if not name:
        return pd.DataFrame()
    rows = T.counts(Project.load(name))
    return pd.DataFrame(rows or [{"set": "nothing generated yet", "engine": "", "kept": 0, "rejected by Whisper": 0}])


def sample_sets(name):
    if not name:
        return gr.update(choices=[])
    p = Project.load(name)
    sets = [f"{r['set']}/{r['engine']}" for r in T.counts(p)]
    sets += [f"rejected/{r['set']}/{r['engine']}" for r in T.counts(p) if r["rejected by Whisper"]]
    return gr.update(choices=sets, value=sets[0] if sets else None)


def samples(name, which):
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


def generate(name, engines, negs, tests):
    _proj(name)
    if not engines:
        raise gr.Error("Pick at least one voice engine")
    args = ["generate", name, "--engines", ",".join(engines)]
    if not negs:
        args.append("--no-negatives")
    if not tests:
        args.append("--no-tests")
    return _start(f"Generate voices ({', '.join(engines)})", args)


def clear_clips(name, which):
    p = _proj(name)
    T.clear(p, "all" if which == "everything" else which)
    return f"Cleared {which}.", counts_table(name)


def rejected_table(name):
    if not name:
        return pd.DataFrame()
    rows = C.rejected_examples(Project.load(name))
    return pd.DataFrame(rows or [{"file": "", "set": "", "heard": "nothing rejected yet"}])


# ------------------------------------------------------------------ data / train
def data_status():
    st = D.status()
    missing = D.ready()
    demo = (Path(st["folder"]) / ".demo").exists()
    md = "\n".join(f"- **{k}**: {v}" for k, v in st.items())
    if demo:
        md += "\n\n⚠️ **This data folder holds fake demo datasets.** Models trained on it are useless."
    md += "\n\n" + ("✅ Ready to train." if not missing else "Missing: " + ", ".join(missing))
    return md


def train_status(name):
    lines = []
    if on_battery():
        lines.append("⚠️ **This computer is on battery.** Training takes a while: plug in first.")
    lines.append(_gpu())
    if name:
        p = Project.load(name)
        sp = R.split(p)
        n_syn = len(list(p.path("clips", "positive").glob("*/*.wav")))
        lines.append(f"Wake word clips: {n_syn} synthetic (after Whisper check), {len(sp['train_wake'])} of yours "
                     f"for training, {len(sp['test_wake'])} of yours kept for testing.")
        if sp["note"]:
            lines.append("ℹ️ " + sp["note"])
    return "\n\n".join(lines)


def runs_table(name):
    if not name:
        return pd.DataFrame()
    p = Project.load(name)
    rows = []
    for f in sorted(p.path("runs").glob("*/run.json"), reverse=True):
        info = json.loads(f.read_text())
        rep = f.parent / "report.json"
        rec = json.loads(rep.read_text())["recommended"]["cutoff"] if rep.exists() else ""
        rows.append({"run": info["run"], "status": info.get("status"), "steps": info.get("steps"),
                     "started": info.get("started"), "tested cutoff": rec})
    return pd.DataFrame(rows or [{"run": "no runs yet"}])


# ------------------------------------------------------------------ test / export
def _report(name, run):
    p = _proj(name)
    f = p.path("runs", run or "", "report.json")
    if not run or not f.exists():
        return p, None
    return p, json.loads(f.read_text())


def report_view(name, run, cutoff):
    from . import evaluate as E
    p, r = _report(name, run)
    if r is None:
        return "No test results for this run yet: press **Test**.", pd.DataFrame(), pd.DataFrame(), gr.update()
    rec = r["recommended"]
    c = cutoff if cutoff else rec["cutoff"]
    md = (f"**Recommended cutoff: {rec['cutoff']}** ({rec['why']})." +
          ("" if rec["met_budget"] else " ⚠️ The false wake-up budget could not be met.") +
          (f"\n\nℹ️ {r['note']}" if r.get("note") else "") + f"\n\nShowing results at cutoff **{c}**.")
    table = pd.DataFrame(E.summary_rows(r, c))
    curve = []
    for name_, v in r["positive"].items():
        curve += [{"cutoff": x, "value": y * 100, "series": "wakes % · " + name_} for x, y in zip(r["cutoffs"], v["recall"])]
    if r.get("ambient"):
        curve += [{"cutoff": x, "value": y * 10, "series": "false wakes/hour ×10"} for x, y in
                  zip(r["cutoffs"], r["ambient"]["faph"])]
    return md, table, pd.DataFrame(curve), gr.update(value=rec["cutoff"]) if not cutoff else gr.update()


def compare_table(name):
    from . import evaluate as E
    if not name:
        return pd.DataFrame()
    p = Project.load(name)
    reports = [f for f in p.path("runs").glob("*/report.json")] + list(p.path("comparisons").glob("*.json"))
    rows = []
    for f in sorted(reports, key=lambda x: x.stat().st_mtime, reverse=True):
        r = json.loads(f.read_text())
        row = {"model": r["label"], "cutoff": r["recommended"]["cutoff"]}
        for s in E.summary_rows(r):
            row[s["test"].strip()] = s["result"]
        rows.append(row)
    return pd.DataFrame(rows or [{"model": "nothing tested yet"}])


def try_it(name, run, audio, cutoff):
    from . import evaluate as E
    p = _proj(name)
    if audio is None or not run:
        raise gr.Error("Choose a run and record or upload a clip")
    sr, data = audio
    from . import audio as A
    a = A.to_mono_16k(np.asarray(data), int(sr))
    t, prob = E.trace(str(p.path("runs", run, f"{p.name}.tflite")), a, p.sliding_window)
    c = float(cutoff or 0.97)
    peak = float(prob.max()) if len(prob) else 0.0
    df = pd.DataFrame({"seconds": np.round(t, 2), "probability": prob})
    verdict = ("✅ **Would wake**" if peak > c else "❌ **Would not wake**") + f" (peak {peak:.2f}, cutoff {c})"
    return verdict, df


def start_test(name, run):
    _proj(name)
    if not run:
        raise gr.Error("Choose a run")
    return _start(f"Test {run}", ["test", name, "--run", run])


def do_export(name, run, cutoff, to):
    from .cli import export
    p = _proj(name)
    if not run:
        raise gr.Error("Choose a run")
    out = export(p, run, float(cutoff) if cutoff else None, to.strip() or None)
    z = p.path("runs", run, f"{p.name}_{run}.zip")
    man = (out / f"{p.name}.json").read_text()
    yaml = f"""micro_wake_word:
  models:
    - model: wake_words/{p.name}.json   # put both files in your ESPHome config folder under wake_words/
"""
    return str(z), man, yaml


# ------------------------------------------------------------------ job panel
def job_panel():
    job = J.current()
    return J.progress(job), J.tail(job)


# ------------------------------------------------------------------ layout
def build() -> gr.Blocks:
    projects = list_projects()
    with gr.Blocks(title="Wakeword Studio") as ui:
        gr.Markdown("# 🎙️ Wakeword Studio\nTrain ESPHome wake words from your own voice plus synthetic voices.")
        with gr.Row():
            proj = gr.Dropdown(projects, value=projects[0] if projects else None, label="Project", scale=2)
            new_phrase = gr.Textbox(label="New wake word", placeholder="hello claude", scale=2)
            new_btn = gr.Button("Create", scale=1)
        with gr.Accordion("Background job", open=True):
            job_status = gr.Markdown()
            with gr.Row():
                job_log = gr.Textbox(lines=10, max_lines=10, label="Log (last lines)", autoscroll=True, scale=5)
                stop_btn = gr.Button("Stop job", variant="stop", scale=1)
        timer = gr.Timer(2.0)
        timer.tick(job_panel, outputs=[job_status, job_log])
        stop_btn.click(lambda: J.stop(), outputs=job_status)

        with gr.Tabs():
            # ---------------- 1
            with gr.Tab("1 · Wake word"):
                with gr.Row():
                    display = gr.Textbox(label="Name shown in ESPHome")
                    accent = gr.Radio(["british", "american", "mixed"], label="Accent of the synthetic voices")
                with gr.Row():
                    tts_t = gr.Textbox(lines=4, label="What the voices SAY (one per line; phonetic spellings OK)")
                    acc_t = gr.Textbox(lines=4, label="What Whisper should HEAR (real spellings, one per line)")
                    neg_t = gr.Textbox(lines=4, label="Near-misses that must NOT wake it (never exact sound-alikes)")
                with gr.Accordion("Amounts and training settings", open=False):
                    with gr.Row():
                        n_piper = gr.Number(label="Piper clips", precision=0)
                        n_kokoro = gr.Number(label="Kokoro clips", precision=0)
                        n_clone = gr.Number(label="Cloned-voice clips (OmniVoice)", precision=0)
                        n_design = gr.Number(label="Designed-voice clips (OmniVoice)", precision=0)
                        whisper_style = gr.Checkbox(label="Also whispered voices")
                    with gr.Row():
                        n_neg = gr.Number(label="Near-miss clips", precision=0)
                        n_test = gr.Number(label="Test clips per set", precision=0)
                        wmodel = gr.Dropdown(WHISPER_MODELS, label="Whisper model for checking")
                    with gr.Row():
                        steps = gr.Number(label="Training steps", precision=0)
                        clip_ms = gr.Number(label="Clip length ms (raise to 2000 for long phrases)", precision=0)
                        real_w = gr.Number(label="Weight of your recordings")
                        real_rep = gr.Number(label="Augmented copies of each recording", precision=0)
                    with gr.Row():
                        max_faph = gr.Number(label="Accepted false wake-ups per hour")
                        window = gr.Number(label="ESPHome sliding window", precision=0)
                        author = gr.Textbox(label="Author (goes in the .json)")
                save_btn = gr.Button("Save", variant="primary")
                save_msg = gr.Markdown()
                fields = [display, tts_t, acc_t, neg_t, accent, n_piper, n_kokoro, n_clone, n_design, whisper_style,
                          n_neg, n_test, wmodel, steps, clip_ms, real_w, real_rep, max_faph, window, author]
                save_btn.click(save_project, [proj] + fields, save_msg)
                gr.Markdown(HELP)

            # ---------------- 2
            with gr.Tab("2 · Record"):
                gr.Markdown("Use a browser on this computer, or open the HTTPS address on your phone "
                            "(start with `--https`). Record **sessions**: one room/distance/mood per session name.")
                with gr.Row():
                    kind = gr.Radio([(v, k) for k, v in R.KINDS.items()], value="wake", label="What are you recording?")
                    session = gr.Textbox(value="living room near", label="Session (room, distance...)")
                    speaker = gr.Textbox(value="me", label="Who is speaking")
                prompt = gr.Markdown()
                next_btn = gr.Button("Another prompt", size="sm")
                mic = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Record")
                with gr.Row():
                    save_rec_btn = gr.Button("Save recording", variant="primary")
                    rec_msg = gr.Markdown()
                last = gr.Audio(label="Last saved (trimmed)", interactive=False)
                with gr.Accordion("Import many files", open=False):
                    files = gr.File(file_count="multiple", label="Audio files (any format)")
                    imp_btn = gr.Button("Import")
                gr.Markdown("### Sessions\nTick the sessions to **keep for testing** (never trained on).")
                sess_tbl = gr.Dataframe(interactive=False)
                holdout = gr.CheckboxGroup(label="Kept for testing")
                hold_btn = gr.Button("Save test sessions")
                hold_msg = gr.Markdown()
                with gr.Accordion("Recordings Whisper thinks are wrong", open=False):
                    flags = gr.Dataframe(interactive=False, wrap=True)
                    with gr.Row():
                        del_path = gr.Textbox(label="Recording to delete (full path from the table)", scale=4)
                        del_btn = gr.Button("Delete", variant="stop", scale=1)
                    del_msg = gr.Markdown()
                next_btn.click(next_prompt, [kind, proj], prompt)
                kind.change(next_prompt, [kind, proj], prompt)
                save_rec_btn.click(save_rec, [proj, kind, session, speaker, prompt, mic],
                                   [rec_msg, mic, prompt, sess_tbl, last]).then(holdout_choices, proj, holdout)
                imp_btn.click(import_recs, [proj, kind, session, speaker, prompt, files],
                              [rec_msg, sess_tbl]).then(holdout_choices, proj, holdout)
                hold_btn.click(save_holdout, [proj, holdout], [hold_msg, sess_tbl])
                del_btn.click(delete_rec, [proj, del_path], [del_msg, sess_tbl, flags])

            # ---------------- 3
            with gr.Tab("3 · Voices"):
                with gr.Row():
                    engines = gr.CheckboxGroup([("Piper (many speakers)", "piper"), ("Kokoro (natural)", "kokoro"),
                                                ("OmniVoice: clones of your reference recordings", "clone"),
                                                ("OmniVoice: invented voices", "design")],
                                               value=T.available(), label="Engines (unticked ones may not be installed)")
                    with gr.Column():
                        gen_negs = gr.Checkbox(value=True, label="Near-miss clips too")
                        gen_tests = gr.Checkbox(value=True, label="Test clips (voices kept out of training)")
                gen_btn = gr.Button("Generate", variant="primary")
                gen_msg = gr.Markdown()
                gr.Markdown("Generating continues where it stopped. To start a set again, clear it first.")
                cnt_tbl = gr.Dataframe(interactive=False)
                with gr.Row():
                    clear_which = gr.Dropdown(["everything"] + T.ENGINES, value="everything", label="Clear")
                    clear_btn = gr.Button("Clear clips", variant="stop")
                gr.Markdown("### Listen")
                with gr.Row():
                    sample_set = gr.Dropdown(label="Set")
                    sample_btn = gr.Button("Random clips")
                players = [gr.Audio(interactive=False) for _ in range(6)]
                gen_btn.click(generate, [proj, engines, gen_negs, gen_tests], gen_msg)
                clear_btn.click(clear_clips, [proj, clear_which], [gen_msg, cnt_tbl])
                sample_btn.click(samples, [proj, sample_set], players)

            # ---------------- 4
            with gr.Tab("4 · Whisper check"):
                gr.Markdown("Transcribes every clip. Wake word clips that don't clearly say an accepted phrase, and "
                            "near-misses that do, are moved to `rejected/` and not trained on. Your own recordings "
                            "are only flagged (see Record).")
                recheck = gr.Checkbox(label="Re-check rejected clips too (after changing accepted phrases)")
                chk_btn = gr.Button("Run Whisper check", variant="primary")
                chk_msg = gr.Markdown()
                cnt_tbl2 = gr.Dataframe(interactive=False)
                gr.Markdown("### Some rejected clips")
                rej_tbl = gr.Dataframe(interactive=False, wrap=True)
                chk_btn.click(lambda n, r: _start("Whisper check", ["check", n] + (["--recheck"] if r else [])),
                              [proj, recheck], chk_msg)

            # ---------------- 5
            with gr.Tab("5 · Train"):
                tr_status = gr.Markdown()
                with gr.Accordion("Shared datasets (download once)", open=False):
                    data_md = gr.Markdown()
                    with gr.Row():
                        dl_parts = gr.CheckboxGroup([("Room echoes (30 MB)", "rirs"),
                                                     ("Background music + sounds (~1.6 GB)", "background"),
                                                     ("Negative speech/chatter/noise (~20 GB)", "negatives")],
                                                    value=["rirs", "background", "negatives"], label="Download")
                        dl_btn = gr.Button("Download")
                    with gr.Row():
                        link_dir = gr.Textbox(label="...or use folders you already have (e.g. an old microWakeWord "
                                                    "notebooks folder with mit_rirs, fma_16k, negative_datasets)")
                        link_btn = gr.Button("Link")
                with gr.Row():
                    all_btn = gr.Button("Features → Train → Test → Export", variant="primary")
                    train_btn = gr.Button("Train only (features first)")
                    resume_btn = gr.Button("Resume last run")
                tr_msg = gr.Markdown()
                runs_tbl = gr.Dataframe(interactive=False)
                dl_btn.click(lambda parts: _start("Download datasets", ["data", "--download", ",".join(parts)]),
                             dl_parts, tr_msg)
                link_btn.click(lambda d: _start("Link datasets", ["data", "--link", d]), link_dir, tr_msg)
                all_btn.click(lambda n: _start("Features, train, test, export",
                                               ["pipeline", _proj(n).name, "--from", "features"]), proj, tr_msg)
                train_btn.click(lambda n: _start("Features and training",
                                                 ["pipeline", _proj(n).name, "--from", "features", "--stop", "train"]),
                                proj, tr_msg)
                resume_btn.click(lambda n: _start("Resume training", ["train", _proj(n).name, "--resume"]), proj, tr_msg)

            # ---------------- 6
            with gr.Tab("6 · Test"):
                with gr.Row():
                    run_dd = gr.Dropdown(label="Run")
                    test_btn = gr.Button("Test this run", variant="primary")
                    cutoff = gr.Slider(0.5, 0.99, step=0.01, label="Cutoff to show")
                test_msg = gr.Markdown()
                rep_md = gr.Markdown()
                rep_tbl = gr.Dataframe(interactive=False, wrap=True)
                curve = gr.LinePlot(x="cutoff", y="value", color="series", title="Wake rate (%) and false wakes",
                                    height=320)
                with gr.Accordion("Compare with other models", open=False):
                    other = gr.Textbox(lines=3, label="Other .tflite files to test (full paths, one per line)")
                    cmp_btn = gr.Button("Test them")
                    cmp_tbl = gr.Dataframe(interactive=False, wrap=True)
                with gr.Accordion("Try it", open=True):
                    try_audio = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Say something")
                    try_btn = gr.Button("Check")
                    try_md = gr.Markdown()
                    try_plot = gr.LinePlot(x="seconds", y="probability", y_lim=[0, 1], height=240)
                test_btn.click(start_test, [proj, run_dd], test_msg)
                run_dd.change(report_view, [proj, run_dd, gr.State(None)], [rep_md, rep_tbl, curve, cutoff])
                cutoff.release(report_view, [proj, run_dd, cutoff], [rep_md, rep_tbl, curve, cutoff])
                cmp_btn.click(lambda n, o: _start("Compare models", ["test", n, "--model", *_lines(o)]),
                              [proj, other], test_msg)
                try_btn.click(try_it, [proj, run_dd, try_audio, cutoff], [try_md, try_plot])

            # ---------------- 7
            with gr.Tab("7 · Export"):
                with gr.Row():
                    ex_run = gr.Dropdown(label="Run")
                    ex_cut = gr.Number(label="Cutoff (empty = the tested recommendation)")
                    ex_to = gr.Textbox(label="Also copy to folder (optional, e.g. a mounted ESPHome config/wake_words)")
                ex_btn = gr.Button("Export", variant="primary")
                ex_file = gr.File(label="Download")
                ex_json = gr.Code(language="json", label="Manifest")
                ex_yaml = gr.Code(language="yaml", label="ESPHome")
                ex_btn.click(do_export, [proj, ex_run, ex_cut, ex_to], [ex_file, ex_json, ex_yaml])

        # ---------------- refreshes
        def refresh_all(name):
            if not name:
                return [gr.update()] * len(fields) + [""] * 3 + [pd.DataFrame()] * 7 + [gr.update()] * 4 + [""]
            p = Project.load(name)
            r = runs(p)
            return (list(project_fields(name)) + [next_prompt("wake", name), train_status(name), data_status()] +
                    [sessions_table(name), flags_table(name), counts_table(name), counts_table(name),
                     rejected_table(name), runs_table(name), compare_table(name)] +
                    [holdout_choices(name), sample_sets(name),
                     gr.update(choices=r, value=r[0] if r else None), gr.update(choices=r, value=r[0] if r else None)] +
                    [""])
        outs = fields + [prompt, tr_status, data_md, sess_tbl, flags, cnt_tbl, cnt_tbl2, rej_tbl, runs_tbl, cmp_tbl,
                         holdout, sample_set, run_dd, ex_run, save_msg]
        proj.change(refresh_all, proj, outs)
        ui.load(refresh_all, proj, outs)
        new_btn.click(create_project, new_phrase, [proj, new_phrase])
        # when a job finishes, refresh the tables it changes
        done_state = gr.State("")

        def maybe_refresh(name, seen):
            job = J.current()
            key = f"{job['log']}:{job.get('exit')}" if job and not job["running"] else seen
            if key == seen or not name:
                return [seen] + [gr.update()] * 8
            p = Project.load(name)
            r = runs(p)
            return [key, counts_table(name), counts_table(name), rejected_table(name), runs_table(name),
                    compare_table(name), gr.update(choices=r, value=r[0] if r else None),
                    gr.update(choices=r, value=r[0] if r else None), data_status()]
        timer.tick(maybe_refresh, [proj, done_state],
                   [done_state, cnt_tbl, cnt_tbl2, rej_tbl, runs_tbl, cmp_tbl, run_dd, ex_run, data_md])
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
    build().queue().launch(server_name=host, server_port=port, allowed_paths=[str(HOME)], **kw)
