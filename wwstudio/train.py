"""Write the microWakeWord training config and train. Train environment."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

from .config import DATA, Project, child_env

NEG = DATA / "negative_datasets"


def training_config(p: Project, run_dir: Path) -> dict:
    sets = json.loads(p.path("features", "sets.json").read_text())
    feats = []
    if sets.get("synthetic"):
        feats.append({"features_dir": str(p.path("features", "synthetic")), "sampling_weight": p.synthetic_weight,
                      "penalty_weight": 1.0, "truth": True, "truncation_strategy": "truncate_start", "type": "mmap"})
    if sets.get("real"):
        feats.append({"features_dir": str(p.path("features", "real")), "sampling_weight": p.real_weight,
                      "penalty_weight": 1.0, "truth": True, "truncation_strategy": "truncate_start", "type": "mmap"})
    if sets.get("near_miss"):
        feats.append({"features_dir": str(p.path("features", "near_miss")),
                      "sampling_weight": p.hard_negative_weight, "penalty_weight": 1.0, "truth": False,
                      "truncation_strategy": "truncate_start", "type": "mmap"})
    for name, weight, strategy in [("speech", 10.0, "random"), ("dinner_party", 10.0, "random"),
                                   ("no_speech", 5.0, "random"), ("dinner_party_eval", 0.0, "split")]:
        if (NEG / name).exists():
            feats.append({"features_dir": str(NEG / name), "sampling_weight": weight, "penalty_weight": 1.0,
                          "truth": False, "truncation_strategy": strategy, "type": "mmap"})
    if p.tv and (NEG / "tv").exists():
        feats.append({"features_dir": str(NEG / "tv"), "sampling_weight": float(p.tv), "penalty_weight": 1.0,
                      "truth": False, "truncation_strategy": "random", "type": "mmap"})
    if not (NEG / "dinner_party_eval").exists():
        raise RuntimeError("negative_datasets/dinner_party_eval is missing: download the negative datasets (Data tab)")
    return {
        "window_step_ms": 10,
        "train_dir": str(run_dir / "model"),
        "features": feats,
        "training_steps": [int(p.steps)],
        "positive_class_weight": [1],
        "negative_class_weight": [20],
        "learning_rates": [0.001],
        "batch_size": 128,
        "time_mask_max_size": [0], "time_mask_count": [0],
        "freq_mask_max_size": [0], "freq_mask_count": [0],
        "eval_step_interval": 500 if p.steps >= 2000 else max(50, p.steps // 4),
        "clip_duration_ms": int(p.clip_ms),
        "target_minimization": 0.9,
        "minimization_metric": None,
        "maximization_metric": "average_viable_recall",
    }


MODEL_ARGS = ["mixednet", "--pointwise_filters", "64,64,64,64", "--repeat_in_block", "1, 1, 1, 1",
              "--mixconv_kernel_sizes", "[5], [7,11], [9,15], [23]", "--residual_connection", "0,0,0,0",
              "--first_conv_filters", "32", "--first_conv_kernel_size", "5", "--stride", "3"]


def latest_run(p: Project) -> str | None:
    runs = sorted(p.path("runs").glob("*/run.json"), key=lambda f: f.stat().st_mtime)
    return runs[-1].parent.name if runs else None


def train(p: Project, run: str | None = None, resume: bool = False) -> str:
    if resume:
        run = run or latest_run(p)
        if not run:
            raise RuntimeError("Nothing to resume")
    run = run or time.strftime("%Y%m%d-%H%M")
    run_dir = p.path("runs", run)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = run_dir / "training_parameters.yaml"
    if not resume:
        shutil.rmtree(run_dir / "model", ignore_errors=True)
        cfg_file.write_text(yaml.safe_dump(training_config(p, run_dir), sort_keys=False))
    info = {"run": run, "project": p.name, "steps": p.steps, "started": time.strftime("%Y-%m-%d %H:%M"),
            "resumed": resume, "status": "training"}
    (run_dir / "run.json").write_text(json.dumps(info, indent=1))
    cmd = [sys.executable, "-m", "microwakeword.model_train_eval", f"--training_config={cfg_file}",
           "--train", "1", "--restore_checkpoint", "1" if resume else "0",
           "--test_tf_nonstreaming", "0", "--test_tflite_nonstreaming", "0",
           "--test_tflite_nonstreaming_quantized", "0", "--test_tflite_streaming", "0",
           "--test_tflite_streaming_quantized", "1", "--use_weights", "best_weights", *MODEL_ARGS]
    print("$", " ".join(cmd), flush=True)
    log = run_dir / "train.log"
    rows = []
    pat = re.compile(r"Cutoff ([\d.]+): frr=([\d.na]+); faph=([\d.na]+)")
    with open(log, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=child_env("train"),
                                bufsize=1)
        for line in proc.stdout:
            lf.write(line)
            if "Validation Batch" in line or "Testing Batch" in line:
                continue  # very chatty progress lines
            print(line, end="", flush=True)
            m = pat.search(line)
            if m:
                rows.append([float(m.group(1)), m.group(2), m.group(3)])
        proc.wait()
    if proc.returncode != 0:
        info["status"] = "failed"
        (run_dir / "run.json").write_text(json.dumps(info, indent=1))
        raise RuntimeError(f"Training failed (exit {proc.returncode}); see {log}")
    src = run_dir / "model" / "tflite_stream_state_internal_quant" / "stream_state_internal_quant.tflite"
    if not src.exists():
        raise RuntimeError(f"Training finished but no model at {src}")
    shutil.copy2(src, run_dir / f"{p.name}.tflite")
    info.update(status="trained", finished=time.strftime("%Y-%m-%d %H:%M"), training_roc=rows)
    (run_dir / "run.json").write_text(json.dumps(info, indent=1))
    print(f"Model saved: {run_dir / (p.name + '.tflite')}", flush=True)
    return run
