"""Test a trained model the way an ESPHome device runs it.

Same front end (pymicro-features, 10 ms steps), the quantised streaming model fed 3 feature frames at a time with
its internal state carried over, and ESPHome's rule: the sum of the last N uint8 probabilities must be greater
than cutoff*255*N. Needs only ai-edge-litert, pymicro-features and mmap_ninja (works in either environment).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

from . import audio as A
from . import data as D
from . import recordings as R
from .config import DATA, Project

CUTOFFS = [round(x, 2) for x in np.arange(0.50, 0.995, 0.01)]
SNRS = [None, 10, 3]           # clean, then background noise at 10 dB and 3 dB
REFRACTORY_S = 1.0


def features(audio_f32: np.ndarray) -> np.ndarray:
    """Identical to microWakeWord's generate_features_for_clip(use_c=True): 40 features per 10 ms."""
    from pymicro_features import MicroFrontend
    pcm = np.clip(audio_f32 * 32768, -32768, 32767).astype(np.int16).tobytes()
    fe = MicroFrontend()
    out, i = [], 0
    while i + 320 < len(pcm):
        r = fe.process_samples(pcm[i:i + 320])
        i += r.samples_read * 2
        if r.features:
            out.append(r.features)
    return np.array(out, dtype=np.float32).reshape(-1, 40)


class Streaming:
    def __init__(self, tflite: str):
        from ai_edge_litert.interpreter import Interpreter
        self.path = tflite
        self.it = Interpreter(model_path=tflite)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.stride = int(self.inp["shape"][1])
        self.quant = self.inp["dtype"] == np.int8
        self.step_s = self.stride * 0.01

    def reset(self):
        try:
            self.it.reset_all_variables()
        except Exception:
            self.__init__(self.path)

    def probs_u8(self, spec: np.ndarray) -> np.ndarray:
        """One uint8 probability per stride (30 ms), state carried across the whole spectrogram."""
        self.reset()
        if np.issubdtype(spec.dtype, np.uint16):
            spec = spec.astype(np.float32) * 0.0390625
        spec = spec.astype(np.float32)
        n = len(spec) // self.stride
        out = np.zeros(n, dtype=np.int32)
        if self.quant:
            s, z = self.inp["quantization_parameters"]["scales"][0], self.inp["quantization_parameters"]["zero_points"][0]
        for k in range(n):
            chunk = spec[k * self.stride:(k + 1) * self.stride]
            if self.quant:
                chunk = np.clip(np.round(chunk / s + z), -128, 127).astype(np.int8)
            self.it.set_tensor(self.inp["index"], chunk.reshape(self.inp["shape"]))
            self.it.invoke()
            q = self.it.get_tensor(self.out["index"]).reshape(-1)[0]
            if self.out["dtype"] == np.int8:
                q = int(q) - int(self.out["quantization_parameters"]["zero_points"][0])
            out[k] = int(q)
        return np.clip(out, 0, 255)

    def window_sums(self, spec: np.ndarray, window: int) -> np.ndarray:
        p = self.probs_u8(spec)
        if len(p) == 0:
            return p
        c = np.cumsum(np.concatenate([np.zeros(window, dtype=np.int64), p]))
        return c[window:] - c[:-window]          # sum of the last `window` probabilities (zeros before start)


def _pad(clip: np.ndarray, rng) -> np.ndarray:
    pre = rng.normal(0, 1e-4, int(1.0 * A.SR)).astype(np.float32)
    post = rng.normal(0, 1e-4, int(0.5 * A.SR)).astype(np.float32)
    return np.concatenate([pre, clip, post])


def _noise_bank(rng, n: int = 40) -> list[np.ndarray]:
    files = [f for d in D.background_dirs() for f in Path(d).glob("*.wav")]
    if not files:
        return []
    pick = rng.choice(len(files), size=min(n, len(files)), replace=False)
    return [A.load(files[i]) for i in pick]


def _texts(folder: Path) -> dict:
    t = {}
    for tsv in folder.rglob("voices.tsv"):
        for line in tsv.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                t[str(tsv.parent / parts[0])] = re.sub(r"[^a-z' ]+", "", parts[2].lower()).strip()
    return t


GROUP_NAMES = {"uk_heldout": "British voices (held out)", "us": "American voices (held out)"}


def _test_voice_sets(p: Project) -> dict:
    out = {}
    for d in sorted(x for x in p.path("clips", "test_positive").glob("*") if x.is_dir()):
        files = sorted(d.glob("*.wav"))
        if files:
            out[GROUP_NAMES.get(d.name, f"test voices ({d.name})")] = files
    return out


def test_sets(p: Project) -> dict:
    rec = R.split(p)
    return {
        "positive": {"your voice (held-out sessions)": rec["test_wake"],
                     **_test_voice_sets(p)},
        "negative": {"near-misses, test voices": sorted(p.path("clips", "test_negative").glob("*/*.wav")),
                     "your near-misses (held-out)": rec["test_negative"]},
        "note": rec["note"],
    }


def ambient_specs(max_hours: float | None = None, name: str = "dinner_party_eval"):
    from mmap_ninja.ragged import RaggedMmap
    root = DATA / "negative_datasets" / name
    # testing_ambient only: validation_ambient was used during training to pick the best weights
    paths = sorted((root / "testing_ambient").glob("**/*_mmap"))
    total = 0.0
    for path in paths:
        mm = RaggedMmap(str(path))
        for i in range(len(mm)):
            spec = mm[i]
            yield spec
            total += len(spec) * 0.01 / 3600
            if max_hours and total >= max_hours:
                return


def evaluate(p: Project, model: str, label: str = "", max_ambient_hours: float | None = None, seed: int = 7) -> dict:
    t0 = time.time()
    m = Streaming(model)
    N = p.sliding_window
    thresholds = {c: int(round(c * 255)) * N for c in CUTOFFS}
    rng = np.random.default_rng(seed)
    noise = _noise_bank(rng)
    sets = test_sets(p)
    mp = Path(model)
    default_label = mp.parent.name if mp.parent.parent.name == "runs" else mp.stem
    result = {"model": str(model), "label": label or default_label, "sliding_window": N,
              "cutoffs": CUTOFFS, "positive": {}, "negative": {}, "near_miss_phrases": {}, "ambient": None,
              "note": sets["note"]}

    for name, files in sets["positive"].items():
        if not files:
            continue
        clips = [A.load(f) for f in files]
        for snr in SNRS:
            if snr is not None and not noise:
                continue
            maxima = []
            for c in clips:
                x = c if snr is None else A.mix_at_snr(c, noise[rng.integers(len(noise))], snr, rng)
                s = m.window_sums(features(_pad(x, rng)), N)
                maxima.append(int(s.max()) if len(s) else 0)
            maxima = np.array(maxima)
            key = f"{name} — {'clean' if snr is None else f'noise {snr} dB'}"
            result["positive"][key] = {"n": len(clips),
                                       "recall": [float(np.mean(maxima > thresholds[c])) for c in CUTOFFS]}
            print(f"tested {key}: {len(clips)} clips", flush=True)

    for name, files in sets["negative"].items():
        if not files:
            continue
        texts = _texts(p.path("clips", "test_negative"))
        fired = {c: 0 for c in CUTOFFS}
        per_phrase = {}
        for f in files:
            s = m.window_sums(features(_pad(A.load(f), rng)), N)
            mx = int(s.max()) if len(s) else 0
            phrase = texts.get(str(f), "")
            if phrase:
                per_phrase.setdefault(phrase, []).append(mx)
            for c in CUTOFFS:
                fired[c] += mx > thresholds[c]
        result["negative"][name] = {"n": len(files), "false_rate": [fired[c] / len(files) for c in CUTOFFS]}
        for phrase, mxs in per_phrase.items():
            mxs = np.array(mxs)
            result["near_miss_phrases"][phrase] = {"n": len(mxs),
                                                   "false_rate": [float(np.mean(mxs > thresholds[c])) for c in CUTOFFS]}
        print(f"tested {name}: {len(files)} clips", flush=True)

    refractory = int(REFRACTORY_S / m.step_s)

    def faph(name):
        hours, events = 0.0, {c: 0 for c in CUTOFFS}
        for spec in ambient_specs(max_ambient_hours, name):
            s = m.window_sums(np.asarray(spec), N)
            hours += len(spec) * 0.01 / 3600
            for c in CUTOFFS:
                idx = np.flatnonzero(s > thresholds[c])
                last = -10 ** 9
                for i in idx:
                    if i - last > refractory:
                        events[c] += 1
                        last = i
        return hours, events

    hours, events = faph("dinner_party_eval")
    tv_hours, tv_events = faph("tv_eval")
    if tv_hours > 0:
        result["tv"] = {"hours": round(tv_hours, 2), "faph": [tv_events[c] / tv_hours for c in CUTOFFS]}
        print(f"tested TV and film dialogue: {tv_hours:.2f} h", flush=True)
    if hours > 0:
        result["ambient"] = {"hours": round(hours, 2), "faph": [events[c] / hours for c in CUTOFFS]}
        print(f"tested background chatter: {hours:.2f} h", flush=True)
    else:
        warn = ("⚠️ No background-chatter test set (negative_datasets/dinner_party_eval/testing_ambient), so false "
                "wake-ups per hour are unknown and the cutoff is chosen from near-misses only.")
        result["note"] = (result["note"] + " " + warn).strip()
        print("WARNING:", warn, flush=True)

    result["recommended"] = recommend(result, p.max_faph)
    result["seconds"] = round(time.time() - t0, 1)
    return result


def recommend(r: dict, max_faph: float) -> dict:
    """Lowest cutoff (= most sensitive) whose false wake-ups per hour of chatter stay within budget."""
    cut = None
    if r.get("ambient"):
        for i, c in enumerate(r["cutoffs"]):
            if r["ambient"]["faph"][i] <= max_faph:
                cut = i
                break
        why = f"lowest cutoff with at most {max_faph} false wake-ups per hour of chatter"
    else:
        rates = [max((v["false_rate"][i] for v in r["negative"].values()), default=0) for i in range(len(r["cutoffs"]))]
        cut = next((i for i, x in enumerate(rates) if x <= 0.05), None)
        why = "no chatter set available: lowest cutoff with at most 5% near-miss false wake-ups"
    if cut is None:
        return {"cutoff": 0.99, "why": "nothing met the false wake-up budget; 0.99 is the strictest setting",
                "met_budget": False}
    return {"cutoff": r["cutoffs"][cut], "why": why, "met_budget": True}


def summary_rows(r: dict, cutoff: float | None = None) -> list[dict]:
    """One row per test set at a cutoff (default: the recommended one)."""
    c = cutoff if cutoff is not None else r["recommended"]["cutoff"]
    i = min(range(len(r["cutoffs"])), key=lambda k: abs(r["cutoffs"][k] - c))
    rows = []
    for name, v in r["positive"].items():
        rows.append({"test": name, "clips": v["n"], "result": f"wakes {v['recall'][i] * 100:.0f}%"})
    for name, v in r["negative"].items():
        rows.append({"test": name, "clips": v["n"], "result": f"false wake {v['false_rate'][i] * 100:.1f}%"})
    worst = sorted(r["near_miss_phrases"].items(), key=lambda kv: -kv[1]["false_rate"][i])[:8]
    for phrase, v in worst:
        if v["false_rate"][i] > 0:
            rows.append({"test": f'  near-miss "{phrase}"', "clips": v["n"],
                         "result": f"false wake {v['false_rate'][i] * 100:.0f}%"})
    if r.get("ambient"):
        rows.append({"test": "background chatter", "clips": f"{r['ambient']['hours']} h",
                     "result": f"{r['ambient']['faph'][i]:.2f} false wakes / hour"})
    if r.get("tv"):
        rows.append({"test": "TV and film dialogue", "clips": f"{r['tv']['hours']} h",
                     "result": f"{r['tv']['faph'][i]:.2f} false wakes / hour"})
    return rows


def save(p: Project, run: str, result: dict) -> Path:
    out = p.path("runs", run, "report.json")
    out.write_text(json.dumps(result))
    return out


def trace(model: str, audio_f32: np.ndarray, window: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """For 'Try it': time (s) and windowed probability (0-1) over a recording."""
    m = Streaming(model)
    s = m.window_sums(features(_pad(audio_f32, np.random.default_rng(0))), window)
    t = np.arange(len(s)) * m.step_s - 1.0
    return t, s / (255.0 * window)
