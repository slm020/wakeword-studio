"""Command line. Every UI button runs one of these, so anything the UI does can be scripted.

  studio ui [--host 0.0.0.0] [--port 7860] [--https]
  studio doctor                       GPU / install check
  studio new "hello claude"           create a project
  studio data --download rirs,background,negatives | --link ~/old/notebooks
  studio generate NAME [--engines piper,kokoro,clone,design]
  studio check NAME                   Whisper filter
  studio features NAME
  studio train NAME [--resume]
  studio test NAME [--run RUN] [--model x.tflite ...]
  studio export NAME [--run RUN] [--cutoff 0.9] [--to DIR]
  studio pipeline NAME [--from check]  everything in order
  studio demo                          tiny end-to-end run on fake data (checks the install works)
  studio tv --videos ~/Videos [--project NAME]   optional: learn to ignore TV/films from videos you own
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from .config import DATA, HOME, Project, child_env, env_python, in_env, list_projects

TRAIN_ENV_COMMANDS = {"data", "features", "train", "tv", "_demo_negatives"}
PIPELINE = ["generate", "check", "features", "train", "test", "export"]


def run_in_train_env(argv: list[str]) -> int:
    """Re-run a command with the training environment's Python (TensorFlow lives there)."""
    env = child_env("train")
    env.pop("WWSTUDIO_JOB_EXIT", None)
    return subprocess.call([env_python("train"), "-u", "-m", "wwstudio.cli", *argv], env=env)


def step(argv: list[str]) -> None:
    """Run one sub-command in whichever environment it needs; raise if it fails."""
    if argv[0] in TRAIN_ENV_COMMANDS and not in_env("train"):
        code = run_in_train_env(argv)
    else:
        env = child_env("train" if in_env("train") else "voice")
        env.pop("WWSTUDIO_JOB_EXIT", None)
        code = subprocess.call([sys.executable, "-u", "-m", "wwstudio.cli", *argv], env=env)
    if code != 0:
        raise SystemExit(code)


# ------------------------------------------------------------------ commands
def cmd_doctor(a):
    print(f"Data folder: {HOME}")
    for name in ("voice", "train"):
        py = env_python(name)
        code = {"voice": "import torch\nok=torch.cuda.is_available()\n"
                         "if ok: torch.nn.functional.conv1d(torch.randn(1,4,64,device='cuda'),torch.randn(8,4,3,device='cuda')).sum().item()\n"
                         "print('PyTorch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0)+' (conv OK)' if ok else 'none (CPU)')",
                "train": "import tensorflow as tf\ng=tf.config.list_physical_devices('GPU')\n"
                         "if g:\n  with tf.device('/GPU:0'): float(tf.reduce_sum(tf.nn.conv2d(tf.random.normal([1,8,8,4]),tf.random.normal([3,3,4,8]),1,'SAME')))\n"
                         "print('TensorFlow', tf.__version__, '| GPU:', g[0].name+' (conv OK)' if g else 'none (CPU)')"}[name]
        r = subprocess.run([py, "-c", code], capture_output=True, text=True, env=child_env(name))
        out = (r.stdout.strip() or r.stderr.strip().splitlines()[-1:] or ["?"])
        print(f"{name:5s} env: {out if isinstance(out, str) else out[0]}")
    from . import data as D
    print("Datasets:", json.dumps(D.status(), indent=1))


def cmd_new(a):
    p = Project.create(a.phrase)
    print(f"Project '{p.name}' at {p.dir}")


def cmd_data(a):
    from . import data as D
    if a.link:
        D.link(a.link)
    if a.download:
        D.download([x.strip() for x in a.download.split(",") if x.strip()])
    print(json.dumps(D.status(), indent=1))


def cmd_generate(a):
    from . import tts
    p = Project.load(a.name)
    engines = [e.strip() for e in a.engines.split(",") if e.strip()]
    tts.generate(p, engines, include_negatives=not a.no_negatives, include_tests=not a.no_tests)


def cmd_check(a):
    from . import check
    check.check(Project.load(a.name), recheck=a.recheck)


def cmd_features(a):
    from . import features
    features.build(Project.load(a.name))


def cmd_train(a):
    from . import train
    train.train(Project.load(a.name), run=a.run, resume=a.resume)


def _run_name(p: Project, run: str | None) -> str:
    from .train import latest_run
    run = run or latest_run(p)
    if not run:
        raise SystemExit("No trained run yet")
    return run


def cmd_test(a):
    from . import evaluate as E
    p = Project.load(a.name)
    models = a.model or []
    if not models:
        run = _run_name(p, a.run)
        models = [str(p.path("runs", run, f"{p.name}.tflite"))]
    for m in models:
        r = E.evaluate(p, m, max_ambient_hours=a.hours)
        rows = E.summary_rows(r)
        print(f"\n== {r['label']}  (recommended cutoff {r['recommended']['cutoff']}: {r['recommended']['why']})")
        for row in rows:
            print(f"  {row['test']:<55} {str(row['clips']):>7}  {row['result']}")
        run_dir = Path(m).parent
        if run_dir.parent == p.path("runs"):
            E.save(p, run_dir.name, r)
        else:
            out = p.path("comparisons")
            out.mkdir(exist_ok=True)
            (out / (Path(m).stem + ".json")).write_text(json.dumps(r))


def manifest(p: Project, cutoff: float, model_file: str) -> dict:
    return {
        "type": "micro",
        "wake_word": p.display or p.name.replace("_", " ").title(),
        "author": p.author or "wakeword-studio",
        "website": "https://github.com/slm020/wakeword-studio",
        "model": model_file,
        "trained_languages": ["en"],
        "version": 2,
        "micro": {"probability_cutoff": round(float(cutoff), 2), "sliding_window_size": int(p.sliding_window),
                  "feature_step_size": 10, "tensor_arena_size": 22860, "minimum_esphome_version": "2024.7.0"},
    }


def export(p: Project, run: str, cutoff: float | None = None, to: str | None = None) -> Path:
    run_dir = p.path("runs", run)
    tfl = run_dir / f"{p.name}.tflite"
    if not tfl.exists():
        raise SystemExit(f"No model in {run_dir}")
    if cutoff is None:
        rep = run_dir / "report.json"
        cutoff = json.loads(rep.read_text())["recommended"]["cutoff"] if rep.exists() else 0.97
    out = run_dir / "export"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    shutil.copy2(tfl, out / tfl.name)
    (out / f"{p.name}.json").write_text(json.dumps(manifest(p, cutoff, tfl.name), indent=2) + "\n")
    z = run_dir / f"{p.name}_{run}.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for f in out.iterdir():
            zf.write(f, f.name)
    if to:
        dest = Path(to).expanduser()
        dest.mkdir(parents=True, exist_ok=True)
        for f in out.iterdir():
            shutil.copy2(f, dest / f.name)
        print(f"Copied to {dest}")
    print(f"Exported {p.name} (cutoff {cutoff}) -> {out}  and {z}")
    return out


def cmd_export(a):
    p = Project.load(a.name)
    export(p, _run_name(p, a.run), a.cutoff, a.to)


def cmd_pipeline(a):
    p = Project.load(a.name)
    steps = PIPELINE[PIPELINE.index(a.start):]
    if a.stop:
        steps = steps[:steps.index(a.stop) + 1]
    for s in steps:
        print(f"\n######## {s} ########", flush=True)
        argv = [s, p.name]
        if s == "generate":
            argv += ["--engines", a.engines]
        step(argv)


def cmd_tv(a):
    from . import tv
    tv.prepare(a.videos, a.titles)
    if a.project:
        p = Project.load(a.project)
        p.tv, p.tv_bg = 2.0, True
        p.save()
        print(f"TV recipe switched on for '{p.name}': run features + train again to use it", flush=True)


def cmd_adopt(a):
    from .adopt import adopt
    adopt(a.word, a.src, a.note)


def cmd_app(a):
    from .app import main
    main()


def cmd_ui(a):
    from .ui import launch
    launch(host=a.host, port=a.port, https=a.https)


# ------------------------------------------------------------------ demo (install self-test)
def cmd_demo(a):
    """Tiny end-to-end run with fake background data and a few hundred training steps. Proves the install works;
    the model it makes is useless. Uses its own data folder unless WWSTUDIO_HOME is set."""
    from . import tts
    if not os.environ.get("WWSTUDIO_HOME"):
        raise SystemExit("Run the demo with its own data folder, e.g.  WWSTUDIO_HOME=~/wwstudio-demo ./studio demo")
    demo_speech = DATA / "demo_speech"
    if not (DATA / ".demo").exists():
        print("Making demo speech for the negative sets...", flush=True)
        from .recordings import REFERENCE_SENTENCES
        tts.piper(REFERENCE_SENTENCES, demo_speech, 60, ["en_GB-vctk-medium"], 5, "demo speech")
        step(["_demo_negatives"])
    p = Project.create(a.phrase)
    p.negatives = p.negatives or ["hello there", "yellow cloud", "hello paul"]
    p.piper_count, p.kokoro_count, p.negative_count, p.test_count = 60, 15, 40, 15
    p.steps, p.whisper_model = a.steps, "openai/whisper-tiny"
    p.save()
    step(["generate", p.name, "--engines", "piper,kokoro"])
    for s in ["check", "features", "train", "test", "export"]:
        print(f"\n######## {s} ########", flush=True)
        step([s, p.name] + (["--hours", "0.2"] if s == "test" else []))
    print("\nDEMO OK: every step ran.", flush=True)


def cmd_demo_negatives(a):
    """Fake shared datasets for the demo (train env): noise backgrounds, synthetic room echoes, speech features."""
    import numpy as np
    from mmap_ninja.ragged import RaggedMmap
    from . import audio as A
    from .evaluate import features
    rng = np.random.default_rng(0)
    for i in range(8):
        t = np.arange(A.SR * 2) / A.SR
        decay = np.exp(-t * rng.uniform(8, 30)) * rng.normal(0, 1, len(t))
        decay[0] = 1.0
        A.save(DATA / "mit_rirs" / f"rir_{i}.wav", decay / np.abs(decay).max() * 0.9)
    for i in range(10):
        n = np.cumsum(rng.normal(0, 1, A.SR * 10)) if i % 2 else rng.normal(0, 1, A.SR * 10)
        n = n - n.mean()
        A.save(DATA / "background" / f"noise_{i}.wav", n / np.abs(n).max() * 0.5)
    clips = [A.load(f) for f in sorted((DATA / "demo_speech").rglob("*.wav"))]
    specs = [features(c) for c in clips]
    neg = DATA / "negative_datasets"
    for split, part in (("training", specs[:40]), ("validation", specs[40:50]), ("testing", specs[50:])):
        (neg / "speech" / split).mkdir(parents=True, exist_ok=True)
        RaggedMmap.from_lists(str(neg / "speech" / split / "speech_mmap"), part)
    long = np.concatenate(clips + [rng.normal(0, 0.02, A.SR * 30).astype(np.float32)])
    spec = features(long)
    for split in ("testing_ambient", "validation_ambient"):
        (neg / "dinner_party_eval" / split).mkdir(parents=True, exist_ok=True)
        RaggedMmap.from_lists(str(neg / "dinner_party_eval" / split / "dinner_party_eval_mmap"), [spec])
    (DATA / ".demo").write_text("fake datasets for the install self-test\n")
    print("Demo datasets ready.", flush=True)


# ------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="studio", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("adopt"); s.add_argument("word"); s.add_argument("--from", dest="src", required=True)
    s.add_argument("--note", default="")
    sub.add_parser("app")
    s = sub.add_parser("ui"); s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=7860)
    s.add_argument("--https", action="store_true", help="self-signed HTTPS so phones can use their microphone")
    sub.add_parser("doctor")
    s = sub.add_parser("new"); s.add_argument("phrase")
    s = sub.add_parser("data"); s.add_argument("--download", default=""); s.add_argument("--link", default="")
    s = sub.add_parser("generate"); s.add_argument("name"); s.add_argument("--engines", default="piper,kokoro,clone,design")
    s.add_argument("--no-negatives", action="store_true"); s.add_argument("--no-tests", action="store_true")
    s = sub.add_parser("check"); s.add_argument("name"); s.add_argument("--recheck", action="store_true")
    s = sub.add_parser("features"); s.add_argument("name")
    s = sub.add_parser("train"); s.add_argument("name"); s.add_argument("--run"); s.add_argument("--resume", action="store_true")
    s = sub.add_parser("test"); s.add_argument("name"); s.add_argument("--run"); s.add_argument("--model", nargs="*")
    s.add_argument("--hours", type=float, default=None, help="limit the background-chatter test")
    s = sub.add_parser("export"); s.add_argument("name"); s.add_argument("--run"); s.add_argument("--cutoff", type=float)
    s.add_argument("--to")
    s = sub.add_parser("pipeline"); s.add_argument("name"); s.add_argument("--from", dest="start", default="generate",
                                                                           choices=PIPELINE)
    s.add_argument("--stop", choices=PIPELINE); s.add_argument("--engines", default="piper,kokoro,clone,design")
    s = sub.add_parser("demo"); s.add_argument("--phrase", default="hello computer"); s.add_argument("--steps", type=int, default=300)
    s = sub.add_parser("tv"); s.add_argument("--videos", required=True); s.add_argument("--titles", type=int, default=90)
    s.add_argument("--project", default="")
    sub.add_parser("_demo_negatives")
    a = ap.parse_args(argv)

    exit_file = os.environ.pop("WWSTUDIO_JOB_EXIT", None)
    code = 0
    try:
        if a.cmd in TRAIN_ENV_COMMANDS and not in_env("train") and Path(env_python("train")).exists() \
                and env_python("train") != sys.executable:
            code = run_in_train_env(argv)
        else:
            globals()["cmd_" + a.cmd.lstrip("_")](a)
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\nERROR: {e}", flush=True)
        code = 1
    finally:
        if exit_file:
            Path(exit_file).write_text(str(code))
    sys.exit(code)


if __name__ == "__main__":
    main()
