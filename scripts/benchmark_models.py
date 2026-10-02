# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "pyarrow>=19,<24", "soundfile>=0.13,<1", "jiwer>=4,<5", "whisper-normalizer>=0.1.12,<0.2"]
# ///
"""Prepare a fixed public speech corpus and score model JSONL outputs.

Run with uv: uv run scripts/benchmark_models.py prepare --output <directory>
No private recordings or provider credentials are read by this script.
"""
import argparse
import concurrent.futures
import hashlib
import io
import json
import math
import platform
import random
import statistics
import urllib.request
from collections import Counter
from pathlib import Path

import jiwer
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from whisper_normalizer.english import EnglishTextNormalizer

DATASET = "openslr/librispeech_asr"
SEED = 20261002


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare(output, per_split):
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        raise SystemExit(f"Refusing to replace {manifest_path}")
    revision = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{DATASET}"))["sha"]
    audio_dir = output / "audio"
    audio_dir.mkdir(exist_ok=True)

    def fetch(split):
        destination = output / f"{split}-test.parquet"
        if not destination.exists():
            print(f"Downloading {split} public test split", flush=True)
            url = f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/{split}/test/0000.parquet"
            temporary = destination.with_suffix(".partial")
            urllib.request.urlretrieve(url, temporary)
            temporary.replace(destination)
        return split, destination

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        files = list(pool.map(fetch, ("clean", "other")))
    items, sources = [], []
    for split, path in files:
        rows = pq.read_table(path).to_pylist()
        # Order is independent of inference outcomes and spread across speakers.
        rows.sort(key=lambda row: hashlib.sha256(f"{SEED}:{split}:{row['id']}".encode()).hexdigest())
        speakers = Counter()
        count = 0
        for row in rows:
            speaker = str(row["speaker_id"])
            if speakers[speaker] >= 4:
                continue
            samples, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            duration = len(samples) / rate
            if samples.ndim != 1 or rate != 16000 or not 2 <= duration <= 20:
                continue
            if len(row["text"].split()) < 4:
                continue
            identifier = f"librispeech-{split}-{row['id']}"
            audio_path = audio_dir / f"{identifier}.wav"
            sf.write(audio_path, samples, rate, subtype="PCM_16")
            items.append({
                "id": identifier, "stratum": split, "speaker": speaker,
                "referenceText": row["text"], "audioPath": str(audio_path.resolve()),
                "durationSeconds": duration, "sha256": sha256(audio_path),
            })
            speakers[speaker] += 1
            count += 1
            if count == per_split:
                break
        if count != per_split:
            raise RuntimeError(f"Only found {count} eligible {split} samples")
        sources.append({"split": split, "revision": revision, "parquetSHA256": sha256(path), "speakers": len(speakers)})
        print(f"Selected {count} {split} clips from {len(speakers)} speakers", flush=True)

    rng = np.random.default_rng(SEED)
    for duration in (2, 8):
        for kind in ("silence", "quiet-noise"):
            samples = np.zeros(duration * 16000, dtype=np.float32)
            if kind == "quiet-noise":
                samples = rng.normal(0, 0.001, len(samples)).astype(np.float32)
            identifier = f"{kind}-{duration}s"
            audio_path = audio_dir / f"{identifier}.wav"
            sf.write(audio_path, samples, 16000, subtype="PCM_16")
            items.append({"id": identifier, "stratum": "no-speech", "speaker": None, "referenceText": "",
                          "audioPath": str(audio_path.resolve()), "durationSeconds": duration, "sha256": sha256(audio_path)})
    random.Random(SEED).shuffle(items)
    # Speech first supplies a consistent real-audio warmup to every backend.
    if items[0]["stratum"] == "no-speech":
        index = next(i for i, item in enumerate(items) if item["stratum"] != "no-speech")
        items[0], items[index] = items[index], items[0]
    manifest = {"version": 1, "seed": SEED, "dataset": DATASET, "sources": sources,
                "selection": f"{per_split} per split; max 4 clips per speaker; 2–20 seconds; hash order; no outcome-based selection",
                "referenceProvenance": "LibriSpeech aligned human audiobook transcripts, not app-generated transcripts",
                "limitations": "Read English speech; does not establish personal dictation, punctuation, or conversational accuracy.",
                "gate": {"minimumRelativeWERReduction": 0.10, "pairedSpeakerBootstrapUpperBoundBelowZero": True,
                         "maximumP95LatencyRatio": 1.25, "orMaximumP95Seconds": 1.0,
                         "noAdditionalNoSpeechHallucinations": True},
                "items": items}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"manifest": str(manifest_path.resolve()), "samples": len(items),
                      "audioMinutes": sum(i["durationSeconds"] for i in items) / 60}, indent=2))


def score(manifest_path, result_paths, output):
    manifest = json.loads(manifest_path.read_text())
    normalizer = EnglishTextNormalizer()
    references = {item["id"]: item for item in manifest["items"]}
    summary = {"manifestSHA256": sha256(manifest_path), "platform": platform.platform(),
               "normalization": "whisper-normalizer EnglishTextNormalizer; pooled word edit distance via jiwer",
               "models": [], "gate": manifest["gate"], "comparisons": []}
    scored_models = []
    for path in result_paths:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate sample IDs in {path}")
        if set(r["id"] for r in rows) != set(references):
            raise ValueError(f"Incomplete or mismatched samples in {path}")
        if len({r["model"] for r in rows}) != 1:
            raise ValueError(f"Mixed models in {path}")
        scored = []
        for row in rows:
            item = references[row["id"]]
            if row.get("audioWasTruncated") or row.get("error"):
                raise ValueError(f"Invalid inference result: {row['id']}")
            for field in ("elapsedSeconds", "finalizationSeconds"):
                if field in row and (not math.isfinite(row[field]) or row[field] < 0):
                    raise ValueError(f"Invalid {field}: {row['id']}")
            if item["stratum"] != "no-speech" and (
                row.get("generationLimitReached") or row.get("stopReason") == "maxNewTokens"
            ):
                raise ValueError(f"Speech generation reached its token limit: {row['id']}")
            ref, hyp = normalizer(item["referenceText"]), normalizer(row["transcript"])
            metric = jiwer.process_words(ref, hyp)
            scored.append({**row, "stratum": item["stratum"], "speaker": item["speaker"],
                           "normalizedReference": ref, "normalizedHypothesis": hyp,
                           "words": len(ref.split()), "errors": metric.substitutions + metric.deletions + metric.insertions})
        speech = [r for r in scored if r["stratum"] != "no-speech"]
        strata = {}
        for stratum in ("clean", "other"):
            subset = [r for r in speech if r["stratum"] == stratum]
            strata[stratum] = {"wordErrors": sum(r["errors"] for r in subset), "referenceWords": sum(r["words"] for r in subset)}
            strata[stratum]["wer"] = strata[stratum]["wordErrors"] / strata[stratum]["referenceWords"]
        errors, words = sum(r["errors"] for r in speech), sum(r["words"] for r in speech)
        latency = [r.get("finalizationSeconds", r["elapsedSeconds"]) for r in speech]
        result = {"model": rows[0]["model"], "samples": len(rows), "wordErrors": errors, "referenceWords": words,
                  "wer": errors / words, "strata": strata,
                  "medianSeconds": statistics.median(latency), "p95Seconds": float(np.percentile(latency, 95)),
                  "totalInferenceSeconds": sum(r["elapsedSeconds"] for r in rows),
                  "noSpeechHallucinations": sum(bool(r["normalizedHypothesis"]) for r in scored if r["stratum"] == "no-speech"),
                  "results": str(path.resolve())}
        summary["models"].append(result)
        scored_models.append({r["id"]: r for r in scored})
        path.with_suffix(".scored.json").write_text(json.dumps(scored, indent=2) + "\n")
    if len(scored_models) > 1:
        baseline = summary["models"][0]
        for index in range(1, len(scored_models)):
            candidate = summary["models"][index]
            clusters = {}
            for identifier, base in scored_models[0].items():
                if base["stratum"] == "no-speech":
                    continue
                key = (base["stratum"], base["speaker"])
                clusters.setdefault(key, [0, 0, 0])
                clusters[key][0] += base["errors"]
                clusters[key][1] += scored_models[index][identifier]["errors"]
                clusters[key][2] += base["words"]
            values = np.array(list(clusters.values()))
            rng = np.random.default_rng(SEED)
            draws = rng.integers(0, len(values), size=(10000, len(values)))
            totals = values[draws].sum(axis=1)
            differences = (totals[:, 1] - totals[:, 0]) / totals[:, 2]
            low, high = np.percentile(differences, [2.5, 97.5])
            reduction = 1 - candidate["wer"] / baseline["wer"] if baseline["wer"] else 0
            gate = manifest["gate"]
            latency_pass = candidate["p95Seconds"] <= max(
                gate["orMaximumP95Seconds"], baseline["p95Seconds"] * gate["maximumP95LatencyRatio"]
            )
            silence_pass = candidate["noSpeechHallucinations"] <= baseline["noSpeechHallucinations"]
            summary["comparisons"].append({"candidate": candidate["model"], "baseline": baseline["model"],
                "relativeWERReduction": reduction, "pairedSpeakerBootstrap95CIDifference": [float(low), float(high)],
                "latencyPass": latency_pass, "noSpeechPass": silence_pass,
                "passesGate": reduction >= gate["minimumRelativeWERReduction"]
                    and high < 0 and latency_pass and silence_pass})
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--per-split", type=int, default=100)
    scoring = commands.add_parser("score")
    scoring.add_argument("--manifest", type=Path, required=True)
    scoring.add_argument("--results", type=Path, nargs="+", required=True, help="Baseline first, then candidates")
    scoring.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        prepare(arguments.output.resolve(), arguments.per_split)
    else:
        score(arguments.manifest, arguments.results, arguments.output)
