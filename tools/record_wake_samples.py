"""Record 16 kHz wake-word datasets/noise, inventory, split holdout, package zip, and evaluate models."""
import argparse
import json
import os
import shutil
import sys
import time
import wave
import zipfile
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config_manager import (
    load_config,
    get_microphone,
    get_wake_model_path,
    get_wake_phrase,
    get_wake_threshold,
)
from voice_engine import VoiceEngine, select_input_device, SD_AVAILABLE, sd

SAMPLERATE = 16000
BLOCKSIZE = 1280
MODELS_TO_SCORE = ("hey_jarvis", "alexa", "hey_mycroft")
NEGATIVE_PHRASES = ("hey Harvey", "Jarvis", "hey", "hey Javis", "hey Charlie")
EVAL_THRESHOLDS = (0.3, 0.5, 0.7)

ENHANCEMENTS_INSTRUCTIONS = """
========================================================================
WINDOWS MIC ENHANCEMENTS INSTRUCTIONS
  1. Open Windows Settings -> System -> Sound -> Input
  2. Click "Microphone Array" (your active laptop input device)
  3. Open "Device properties" (or Additional device properties -> Advanced)
  4. Turn OFF "Audio enhancements" / "Signal Enhancements"
  5. Also open Realtek Audio Console / AMD Audio app (if installed) and
     disable noise suppression, acoustic echo cancellation, or AI mic FX.
========================================================================
""".strip()


def save_wav_16k_mono(path, audio_f32):
    """Write float32 [-1, 1] mono samples to a 16 kHz 16-bit PCM WAV file."""
    pcm = np.clip(np.asarray(audio_f32, dtype=np.float32) * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLERATE)
        wf.writeframes(pcm.tobytes())
    return pcm


def load_wav_16k_mono(path):
    """Read a 16 kHz mono 16-bit PCM WAV file as float32 [-1, 1] and int16."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        if sr != SAMPLERATE or ch != 1:
            raise ValueError(f"Expected {SAMPLERATE}Hz mono WAV, got {sr}Hz ch={ch}: {path}")
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32767.0, pcm


def inspect_wav(path):
    """Return duration, sample rate, int16 peak, RMS, and quality flags for one WAV clip."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        n = wf.getnframes()
        pcm = np.frombuffer(wf.readframes(n), dtype=np.int16)
    dur = n / float(sr) if sr else 0.0
    peak = int(np.max(np.abs(pcm))) if pcm.size else 0
    first_100 = pcm[: int(0.1 * sr * max(1, ch))]
    p100 = int(np.max(np.abs(first_100))) if first_100.size else 0
    rms_all = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32767.0) ** 2))) if pcm.size else 0.0
    rms_100 = float(np.sqrt(np.mean((first_100.astype(np.float32) / 32767.0) ** 2))) if first_100.size else 0.0

    flags = []
    if dur < 0.8:
        flags.append(f"SHORT(<0.8s: {dur:.2f}s)")
    if peak < 500:
        flags.append(f"SILENT(peak={peak}<500)")
    if first_100.size and peak >= 500 and (p100 > max(1200, int(0.35 * peak)) or rms_100 > 0.015):
        flags.append(f"CLIPPED_START(p100={p100}, rms100={rms_100:.4f})")

    return {
        "path": Path(path),
        "sample_rate": sr,
        "channels": ch,
        "duration": round(dur, 4),
        "peak": peak,
        "rms": rms_all,
        "flags": flags,
    }


def inventory_wake_samples(wake_root):
    """Scan wake_samples/ by category and speaker, printing counts, durations, sample rates, and flagged clips."""
    wake_root = Path(wake_root)
    flagged = []
    summary_rows = []

    def scan_group(label, group_dir):
        if not group_dir.exists():
            return
        wavs = sorted(group_dir.rglob("*.wav"))
        if not wavs:
            return
        by_speaker = {}
        for w in wavs:
            rel = w.relative_to(group_dir)
            speaker = rel.parts[0] if len(rel.parts) > 1 else group_dir.name
            info = inspect_wav(w)
            by_speaker.setdefault(speaker, []).append(info)
            if info["flags"] and label != "background_noise":
                flagged.append((str(w.relative_to(wake_root)), info["flags"], info))
        for spk, items in sorted(by_speaker.items()):
            tot_dur = sum(i["duration"] for i in items)
            srs = sorted({i["sample_rate"] for i in items})
            n_flag = sum(1 for i in items if i["flags"])
            summary_rows.append((label, spk, len(items), tot_dur, srs, n_flag))

    for sub in ("positives", "set1_current", "set2_enhancements_off", "negatives", "background_noise"):
        scan_group(sub, wake_root / sub)
    if (wake_root / "holdout").exists():
        scan_group("holdout/positives", wake_root / "holdout" / "positives")
        scan_group("holdout/negatives", wake_root / "holdout" / "negatives")

    print(f"\n=== Wake Samples Inventory ({wake_root}) ===")
    print(f"{'Group':<22} {'Speaker':<14} {'Clips':>6} {'Dur (s)':>9} {'SampleRates':>13} {'Flagged':>8}")
    print("-" * 78)
    for grp, spk, cnt, dur, srs, nf in summary_rows:
        print(f"{grp:<22} {spk:<14} {cnt:6d} {dur:9.1f} {str(srs):>13} {nf:8d}")

    if flagged:
        print("\n=== Flagged Clips (re-record recommended) ===")
        for rel_p, flgs, _info in flagged:
            print(f"  - {rel_p}: {', '.join(flgs)}")
    else:
        print("\nNo flagged clips found.")
    return summary_rows, flagged


def package_training_zip(wake_root, zip_path=None):
    """
    Package all non-holdout non-silent training positives, negatives, and background_noise
    into wake_training_data.zip with a manifest.json (file, label, speaker, duration).
    """
    wake_root = Path(wake_root)
    if zip_path is None:
        zip_path = PROJECT_ROOT / "wake_training_data.zip"
    zip_path = Path(zip_path)

    manifest = []
    skipped_silent = []
    entries = []

    def collect(dir_path, label, default_speaker):
        if not dir_path.exists():
            return
        for w in sorted(dir_path.rglob("*.wav")):
            rel_to_sub = w.relative_to(dir_path)
            speaker = rel_to_sub.parts[0] if len(rel_to_sub.parts) > 1 else default_speaker
            info = inspect_wav(w)
            if label != "noise" and info["peak"] < 500:
                skipped_silent.append(str(w.relative_to(wake_root)))
                continue
            arc_name = str(w.relative_to(wake_root)).replace("\\", "/")
            manifest.append({
                "file": arc_name,
                "label": label,
                "speaker": speaker,
                "duration": info["duration"],
            })
            entries.append((w, arc_name))

    collect(wake_root / "positives", "positive", "unknown")
    collect(wake_root / "set1_current", "positive", "mithun")
    collect(wake_root / "set2_enhancements_off", "positive", "mithun")
    collect(wake_root / "negatives", "negative", "unknown")
    collect(wake_root / "background_noise", "noise", "ambient")

    if not entries:
        print(f"No training WAV files found in '{wake_root}'.")
        return None, manifest, skipped_silent

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arc in entries:
            zf.write(src, arcname=arc)
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"Packaged {len(manifest)} training clips + manifest.json into '{zip_path}' ({size_mb:.2f} MB).")
    if skipped_silent:
        print(f"Excluded {len(skipped_silent)} silent clips (peak < 500): {skipped_silent}")
    return zip_path, manifest, skipped_silent


def score_clip_with_models(audio_f32, engines):
    """
    Score a float32 clip through VoiceEngine._score_wake_chunk using the exact same
    16 kHz contiguous 1280-sample chunk path + 0.5 s pre / 1.0 s post silence padding.
    """
    pad_pre = np.zeros(int(0.5 * SAMPLERATE), dtype=np.float32)
    pad_post = np.zeros(int(1.0 * SAMPLERATE), dtype=np.float32)
    padded = np.concatenate([pad_pre, np.asarray(audio_f32, dtype=np.float32), pad_post])

    peaks = {}
    for model_name, eng in engines.items():
        eng.oww_model.reset()
        scores = [
            eng._score_wake_chunk(padded[i : i + BLOCKSIZE])
            for i in range(0, len(padded) - BLOCKSIZE + 1, BLOCKSIZE)
        ]
        peaks[model_name] = float(max(scores)) if scores else 0.0
    return peaks


def load_scoring_engines(models=MODELS_TO_SCORE, threshold=0.6):
    engines = {}
    for m in models:
        eng = VoiceEngine(wake_phrase=m, wake_threshold=threshold)
        eng._load_openwakeword()
        engines[m] = eng
    return engines


def record_prompted_clips(dev_index, out_dir, prompts, prefix="clip", duration_s=2.0):
    """Prompt and record one 16 kHz mono clip per prompt string."""
    if not SD_AVAILABLE or sd is None:
        raise RuntimeError("sounddevice is required to record microphone samples.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    num_samples = int(round(duration_s * SAMPLERATE))
    recorded_files = []
    total = len(prompts)

    print(f"\nRecording {total} clips ({duration_s:.1f}s each, 16 kHz mono) into '{out_path}'...")
    for idx, prompt in enumerate(prompts, start=1):
        print(f"\nSay '{prompt}' now... {idx} of {total}", flush=True)
        time.sleep(0.25)
        rec = sd.rec(num_samples, samplerate=SAMPLERATE, channels=1, dtype="float32", device=dev_index)
        sd.wait()
        mono = rec[:, 0] if rec.ndim > 1 else rec.reshape(-1)
        wav_file = out_path / f"{prefix}_{idx:02d}.wav"
        pcm = save_wav_16k_mono(wav_file, mono)
        rms = float(np.sqrt(np.mean(mono ** 2)))
        print(
            f"  Saved {wav_file.name} | rms={rms:.5f} | int16=[{int(pcm.min())}, {int(pcm.max())}]",
            flush=True,
        )
        recorded_files.append(wav_file)
        if idx < total:
            time.sleep(0.45)
    return recorded_files


def record_one_set(dev_index, out_dir, count=10, duration_s=2.0):
    """Record `count` 'Hey Jarvis' clips into `out_dir`."""
    return record_prompted_clips(dev_index, out_dir, ["Hey Jarvis"] * int(count), prefix="clip", duration_s=duration_s)


def record_speaker_dataset(dev_index, wake_root, speaker_name, pos_count=30, neg_count=20, duration_s=2.0):
    """Record 30 positive 'Hey Jarvis' clips and 20 hard-negative clips for one team member."""
    safe_speaker = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in speaker_name.strip().lower()) or "speaker"
    pos_dir = Path(wake_root) / "positives" / safe_speaker
    neg_dir = Path(wake_root) / "negatives" / safe_speaker

    print(f"\n=== Speaker '{safe_speaker}': Positives ({pos_count} clips) ===")
    pos_files = record_prompted_clips(
        dev_index,
        pos_dir,
        ["Hey Jarvis"] * int(pos_count),
        prefix="pos",
        duration_s=duration_s,
    )

    neg_prompts = [NEGATIVE_PHRASES[i % len(NEGATIVE_PHRASES)] for i in range(int(neg_count))]
    print(f"\n=== Speaker '{safe_speaker}': Hard Negatives ({neg_count} clips) ===")
    neg_files = record_prompted_clips(
        dev_index,
        neg_dir,
        neg_prompts,
        prefix="neg",
        duration_s=duration_s,
    )
    return pos_files, neg_files


def record_background_noise(dev_index, wake_root, total_minutes=10.0, chunk_sec=10.0):
    """Record ambient campus/traffic noise split into chunk_sec 16 kHz mono WAVs."""
    if not SD_AVAILABLE or sd is None:
        raise RuntimeError("sounddevice is required to record ambient noise.")

    noise_dir = Path(wake_root) / "background_noise"
    noise_dir.mkdir(parents=True, exist_ok=True)

    total_sec = float(total_minutes) * 60.0
    n_chunks = max(1, int(round(total_sec / float(chunk_sec))))
    samples_per_chunk = int(round(float(chunk_sec) * SAMPLERATE))
    saved = []

    print(f"\nRecording {total_minutes:.1f} min ({n_chunks} x {chunk_sec:.0f}s chunks) of ambient noise into '{noise_dir}'...")
    for idx in range(1, n_chunks + 1):
        rec = sd.rec(samples_per_chunk, samplerate=SAMPLERATE, channels=1, dtype="float32", device=dev_index)
        sd.wait()
        mono = rec[:, 0] if rec.ndim > 1 else rec.reshape(-1)
        wav_file = noise_dir / f"noise_{idx:03d}.wav"
        save_wav_16k_mono(wav_file, mono)
        rms = float(np.sqrt(np.mean(mono ** 2)))
        print(f"  Noise chunk {idx}/{n_chunks} ({idx * chunk_sec / 60.0:.2f} min) -> {wav_file.name} | rms={rms:.5f}", flush=True)
        saved.append(wav_file)
    return saved


def score_wav_files(wav_files, engines=None, threshold=0.6, label="Results"):
    """Score a list of WAV files across engines and print per-clip + average scores."""
    if engines is None:
        engines = load_scoring_engines(threshold=threshold)

    results = []
    model_names = list(engines.keys())
    header_models = " ".join(f"{m:>12}" for m in model_names)
    print(f"\n=== {label} ({len(wav_files)} clips) ===")
    print(f"{'Clip':<24} {'RMS':>8} {'int16_peak':>10} {header_models}")
    print("-" * (45 + 13 * len(model_names)))

    for wf_path in sorted(wav_files):
        audio_f32, pcm = load_wav_16k_mono(wf_path)
        rms = float(np.sqrt(np.mean(audio_f32 ** 2)))
        peak_amp = int(max(abs(int(pcm.min())), abs(int(pcm.max())))) if pcm.size else 0
        peaks = score_clip_with_models(audio_f32, engines)
        results.append({"file": str(wf_path), "name": Path(wf_path).name, "rms": rms, "peak_amp": peak_amp, **peaks})
        scores_str = " ".join(f"{peaks[m]:12.4f}" for m in model_names)
        print(f"{Path(wf_path).name:<24} {rms:8.5f} {peak_amp:10d} {scores_str}")

    avgs = {}
    if results:
        avgs = {m: float(np.mean([r[m] for r in results])) for m in model_names}
        hits = {m: sum(1 for r in results if r[m] > threshold) for m in model_names}
        avg_str = " ".join(f"{avgs[m]:12.4f}" for m in model_names)
        print("-" * (45 + 13 * len(model_names)))
        print(f"{'AVERAGE':<24} {'':>8} {'':>10} {avg_str}")
        print(f"Hits (> {threshold:.2f}): " + ", ".join(f"{m}={hits[m]}/{len(results)}" for m in model_names))
    return results, avgs


def gather_eval_groups(wake_root):
    """
    Gather the 3 evaluation groups separately:
      - train_pos: positives outside holdout/ (positives/** + set1_current/ + set2_enhancements_off/)
      - holdout_pos: wake_samples/holdout/positives/**
      - negatives: wake_samples/holdout/negatives/** (falls back to negatives/** if no holdout negatives exist)
    """
    wake_root = Path(wake_root)
    train_pos = []
    for sub in ("positives", "set1_current", "set2_enhancements_off"):
        d = wake_root / sub
        if d.exists():
            train_pos.extend(sorted(d.rglob("*.wav")))

    holdout_pos = []
    hp_dir = wake_root / "holdout" / "positives"
    if hp_dir.exists():
        holdout_pos = sorted(hp_dir.rglob("*.wav"))

    negatives = []
    hn_dir = wake_root / "holdout" / "negatives"
    if hn_dir.exists():
        negatives = sorted(hn_dir.rglob("*.wav"))
    elif (wake_root / "negatives").exists():
        negatives = sorted((wake_root / "negatives").rglob("*.wav"))

    return train_pos, holdout_pos, negatives


def evaluate_models(train_pos, holdout_pos, negatives, engines, thresholds=EVAL_THRESHOLDS):
    """
    Score Training Positives, HOLD-OUT Positives, and Negatives separately across
    bundled vs custom models at thresholds 0.3 / 0.5 / 0.7 in one table.
    """
    groups = [
        ("Training Positives", sorted(train_pos)),
        ("HOLD-OUT Positives", sorted(holdout_pos)),
        ("Negatives (Holdout)", sorted(negatives)),
    ]

    summary = {}
    per_clip = {}

    for grp_name, files in groups:
        per_clip[grp_name] = {m: [] for m in engines}
        summary[grp_name] = {}
        for wf in files:
            audio_f32, _pcm = load_wav_16k_mono(wf)
            peaks = score_clip_with_models(audio_f32, engines)
            for m, val in peaks.items():
                per_clip[grp_name][m].append((Path(wf), val))

        for m in engines:
            vals = [v for _, v in per_clip[grp_name][m]]
            avg = float(np.mean(vals)) if vals else 0.0
            counts = {th: sum(1 for v in vals if v > th) for th in thresholds}
            summary[grp_name][m] = {"count": len(vals), "avg": avg, "counts": counts}

    print("\n" + "=" * 86)
    print("WAKE MODEL EVALUATION TABLE (Thresholds: 0.3 / 0.5 / 0.7)")
    print("=" * 86)
    print(f"{'Group':<20} {'Model':<26} {'Clips':>5} {'Avg':>7} {'@ 0.3':>11} {'@ 0.5':>11} {'@ 0.7':>11}")
    print("-" * 86)
    for grp_name, _files in groups:
        for m in engines:
            st = summary[grp_name][m]
            n = st["count"]
            c03, c05, c07 = st["counts"][0.3], st["counts"][0.5], st["counts"][0.7]
            f03 = f"{c03}/{n}" if n else "0/0"
            f05 = f"{c05}/{n}" if n else "0/0"
            f07 = f"{c07}/{n}" if n else "0/0"
            print(f"{grp_name:<20} {m:<26} {n:5d} {st['avg']:7.4f} {f03:>11} {f05:>11} {f07:>11}")
    print("=" * 86)

    # Diagnostic hold-out per-speaker breakdown + pass criteria check
    custom_keys = [m for m in engines if m.startswith("custom:")]
    check_key = custom_keys[0] if custom_keys else next(iter(engines))
    hp_items = per_clip["HOLD-OUT Positives"][check_key]
    neg_items = per_clip["Negatives (Holdout)"][check_key]
    if hp_items or neg_items:
        hp_hits = sum(1 for _, v in hp_items if v > 0.5)
        neg_fps = sum(1 for _, v in neg_items if v > 0.5)
        passed = (len(hp_items) > 0 and hp_hits >= 8 and neg_fps == 0)
        print(
            f"\nPass Criteria Check [{check_key} @ 0.5]: "
            f"hold-out positives = {hp_hits}/{len(hp_items)} (need >= 8/10), "
            f"negatives = {neg_fps}/{len(neg_items)} (need 0/10) -> "
            f"{'PASS' if passed else 'FAIL'}"
        )
        if not passed and hp_items:
            by_spk = {}
            for p, v in hp_items:
                spk = p.parent.name
                by_spk.setdefault(spk, []).append((p.name, v))
            print("  Hold-out breakdown by speaker:")
            for spk, items in sorted(by_spk.items()):
                s_hits = sum(1 for _, v in items if v > 0.5)
                s_avg = float(np.mean([v for _, v in items]))
                scores_s = ", ".join(f"{nm}:{val:.3f}" for nm, val in items)
                print(f"    {spk}: {s_hits}/{len(items)} hits @ 0.5, avg={s_avg:.3f} [{scores_s}]")
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Record, inventory, package, and evaluate 16 kHz Hey Jarvis datasets.")
    parser.add_argument("--mic", type=str, default=None, help="Mic index or substring (overrides config.json)")
    parser.add_argument("--count", type=int, default=10, help="Clips per quick-test set (default 10)")
    parser.add_argument("--duration", type=float, default=2.0, help="Seconds per clip (default 2.0)")
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "wake_samples"), help="Output folder")
    parser.add_argument("--tag", type=str, default="set1_current", help="Subfolder name for single/first set")
    parser.add_argument("--single", action="store_true", help="Record only one quick-test set (skip Set 2 prompt)")
    parser.add_argument("--score-dir", type=str, default=None, help="Score existing *.wav files without recording")
    parser.add_argument("--inventory", action="store_true", help="Inventory wake_samples/ counts, durations, and quality flags")
    parser.add_argument("--collect-dataset", action="store_true", help="Record 30 positive + 20 negative clips for a team member")
    parser.add_argument("--speaker", type=str, default=None, help="Speaker name for --collect-dataset")
    parser.add_argument("--positives-count", type=int, default=30, help="Positive clips per speaker (default 30)")
    parser.add_argument("--negatives-count", type=int, default=20, help="Negative clips per speaker (default 20)")
    parser.add_argument("--record-noise", action="store_true", help="Record ambient campus/traffic noise to background_noise/")
    parser.add_argument("--noise-minutes", type=float, default=10.0, help="Minutes of background noise to record (default 10)")
    parser.add_argument("--noise-chunk-sec", type=float, default=10.0, help="Seconds per noise WAV chunk (default 10)")
    parser.add_argument("--package-colab", action="store_true", help="Create wake_training_data.zip with manifest.json (excluding holdout/)")
    parser.add_argument("--eval", action="store_true", help="Evaluate bundled vs custom ONNX across training positives, hold-out positives, and negatives")
    parser.add_argument("--custom-model", type=str, default=None, help="Path to custom trained .onnx model (defaults to config wake_model_path)")
    return parser.parse_args(argv)


def _open_mic(args, cfg):
    pref_mic = args.mic if args.mic is not None else get_microphone(cfg)
    if isinstance(pref_mic, str) and pref_mic.lstrip("-").isdigit():
        pref_mic = int(pref_mic)
    dev, _fb, errs = select_input_device(preferred=pref_mic, samplerate=SAMPLERATE, blocksize=BLOCKSIZE, verbose=True)
    if dev is None:
        raise RuntimeError(f"No usable input device found: {errs}")
    return dev


def main():
    args = parse_args()
    cfg = load_config(str(PROJECT_ROOT / "config.json"))
    threshold = get_wake_threshold(cfg)

    if args.inventory:
        inventory_wake_samples(args.out_dir)
        return

    if args.package_colab:
        package_training_zip(args.out_dir)
        return

    if args.eval:
        train_pos, holdout_pos, negatives = gather_eval_groups(args.out_dir)
        if not train_pos and not holdout_pos and not negatives:
            print(f"No positive or negative clips found in {args.out_dir}")
            return

        bundled_phrase = get_wake_phrase(cfg)
        bundled_eng = VoiceEngine(wake_phrase=bundled_phrase, wake_threshold=threshold)
        bundled_eng._load_openwakeword()
        eval_engines = {f"bundled:{bundled_phrase}": bundled_eng}

        custom_path = args.custom_model or get_wake_model_path(cfg)
        if custom_path and os.path.exists(custom_path):
            custom_eng = VoiceEngine(
                wake_phrase=bundled_phrase,
                wake_model_path=custom_path,
                fallback_to_bundled=False,
                wake_threshold=threshold,
            )
            custom_eng._load_openwakeword()
            eval_engines[f"custom:{Path(custom_path).name}"] = custom_eng
        elif custom_path:
            print(f"[Eval] Custom model '{custom_path}' not present yet; evaluating bundled only.")

        evaluate_models(train_pos, holdout_pos, negatives, eval_engines, thresholds=EVAL_THRESHOLDS)
        return

    if args.score_dir:
        engines = load_scoring_engines(threshold=threshold)
        wavs = sorted(Path(args.score_dir).glob("*.wav"))
        if not wavs:
            print(f"No .wav files found in {args.score_dir}")
            return
        score_wav_files(wavs, engines=engines, threshold=threshold, label=f"Offline Score: {args.score_dir}")
        return

    dev = _open_mic(args, cfg)

    if args.record_noise:
        record_background_noise(
            dev["index"],
            args.out_dir,
            total_minutes=args.noise_minutes,
            chunk_sec=args.noise_chunk_sec,
        )
        return

    if args.collect_dataset or args.speaker:
        speaker = args.speaker or input("Enter team member name (e.g. mithun): ").strip() or "speaker1"
        record_speaker_dataset(
            dev["index"],
            args.out_dir,
            speaker,
            pos_count=args.positives_count,
            neg_count=args.negatives_count,
            duration_s=args.duration,
        )
        return

    engines = load_scoring_engines(threshold=threshold)
    print("\n" + ENHANCEMENTS_INSTRUCTIONS)
    if not args.single:
        print("\n[Phase 1] Recording Set 1 with your CURRENT Windows mic settings.")
        input("Press ENTER to start Set 1 (10 x 2s clips)...")

    set1_dir = Path(args.out_dir) / args.tag
    wavs1 = record_one_set(dev["index"], set1_dir, count=args.count, duration_s=args.duration)
    _res1, avgs1 = score_wav_files(wavs1, engines=engines, threshold=threshold, label=f"Set 1 ({args.tag})")

    if args.single:
        return

    print("\n" + ENHANCEMENTS_INSTRUCTIONS)
    resp = input("\nTurn OFF Windows mic enhancements as instructed above, then press ENTER to record Set 2 (or type 'skip'): ").strip().lower()
    if resp == "skip":
        print("Skipped Set 2.")
        return

    set2_dir = Path(args.out_dir) / "set2_enhancements_off"
    wavs2 = record_one_set(dev["index"], set2_dir, count=args.count, duration_s=args.duration)
    _res2, avgs2 = score_wav_files(wavs2, engines=engines, threshold=threshold, label="Set 2 (enhancements_off)")

    print("\n=== Comparison (Set 1 vs Set 2 Averages) ===")
    for m in MODELS_TO_SCORE:
        print(f"  {m:<12}: Set1={avgs1.get(m, 0.0):.4f} -> Set2={avgs2.get(m, 0.0):.4f}")


if __name__ == "__main__":
    main()
