"""Parity check: VoiceInk's native Swift Cohere Transcribe 2 runtime vs mlx-audio.

Both runtimes read the same weights and the same 16 kHz PCM, then their
transcripts are compared item by item. Development tool; see
model-benchmark.md ("Cohere Transcribe 2 native runtime").

  prepare    write parity manifests (FLEURS samples, LibriSpeech subset, long audio)
  reference  transcribe a manifest with mlx-audio's cohere_asr_v2 (run in the mlx-audio venv)
  swift      transcribe a manifest with the native runtime through the XCTest hook
  compare    report identical transcripts and list every mismatch

Timed GPU work holds an exclusive flock on --lock-file. Results are never overwritten.
"""
import argparse
import contextlib
import difflib
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path


@contextlib.contextmanager
def gpu_lock(path):
    if path is None:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Waiting for GPU lock {path}", flush=True)
            fcntl.flock(handle, fcntl.LOCK_EX)
        print(f"Acquired GPU lock {path}", flush=True)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_pcm16(path):
    with wave.open(str(path), "rb") as handle:
        if handle.getframerate() != 16000 or handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise ValueError(f"Expected 16 kHz mono PCM16: {path}")
        return handle.readframes(handle.getnframes())


def write_manifest(path, items, description):
    if path.exists():
        raise SystemExit(f"Refusing to overwrite {path}")
    path.write_text(json.dumps({"description": description, "items": items}, indent=1, ensure_ascii=False) + "\n")
    print(f"Wrote {len(items)} items to {path}")


def prepare(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    samples = json.loads((args.fleurs_dir / "samples.json").read_text())
    fleurs = []
    for sample in samples["samples"]:
        audio = (args.fleurs_dir / sample["audio"]).resolve()
        if sha256(audio) != sample["audio_sha256"]:
            raise SystemExit(f"Hash mismatch: {audio}")
        fleurs.append({"id": sample["sample_id"], "audioPath": str(audio), "language": sample["language"],
                       "durationSeconds": sample["duration_s"], "sha256": sample["audio_sha256"],
                       "referenceTranscripts": {mode: sample["outputs"][mode]["transcript"]
                                                for mode in ("verbatim", "clean")}})
    write_manifest(out / "fleurs.json", fleurs,
                   f"CohereLabs/cohere-transcribe-2.0 tests/audio at {args.fleurs_revision}; "
                   "referenceTranscripts are the repository's transformers float32 outputs for the 2B model")

    corpus = json.loads(args.librispeech_manifest.read_text())["items"]
    subset = [{k: item[k] for k in ("id", "audioPath", "durationSeconds", "sha256")} | {"language": "en"}
              for item in corpus[: args.librispeech_count]]
    write_manifest(out / "librispeech.json", subset,
                   f"First {args.librispeech_count} items of {args.librispeech_manifest}")

    # Long recordings: consecutive LibriSpeech clips joined into one file each,
    # so the >35 s chunking path is exercised.
    long_dir = out / "long-audio"
    long_dir.mkdir(exist_ok=True)
    long_items, cursor = [], 0
    for index in range(args.long_count):
        frames, members = b"", []
        while len(frames) / 32000 < args.long_seconds:
            item = corpus[cursor % len(corpus)]
            cursor += 1
            frames += read_pcm16(item["audioPath"])
            members.append(item["id"])
        path = long_dir / f"long-{index:02d}.wav"
        if path.exists():
            raise SystemExit(f"Refusing to overwrite {path}")
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16000)
            handle.writeframes(frames)
        long_items.append({"id": path.stem, "audioPath": str(path), "language": "en",
                           "durationSeconds": len(frames) / 32000, "sha256": sha256(path), "members": members})
    write_manifest(out / "long.json", long_items,
                   f"{args.long_count} concatenations of consecutive items of {args.librispeech_manifest}")


def reference(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import mlx.core as mx
    import soundfile as sf
    from importlib.metadata import version
    from mlx_audio.stt.utils import load_model

    items = json.loads(args.manifest.read_text())["items"][: args.limit]
    audio = []
    for item in items:
        samples, rate = sf.read(item["audioPath"], dtype="float32")
        if rate != 16000 or samples.ndim != 1:
            raise ValueError(f"Expected mono 16 kHz: {item['id']}")
        audio.append(mx.array(samples))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gpu_lock(args.lock_file), args.output.open("x") as output:
        model = load_model(str(args.model_dir.resolve()))
        for index, (item, samples) in enumerate(zip(items, audio)):
            language = item["language"] if args.language == "manifest" else args.language
            mx.synchronize()
            started = time.perf_counter()
            result = model.generate(samples, language=language, transcript_mode=args.transcript_mode,
                                    max_tokens=args.max_new_tokens, word_timestamps=False, verbose=False)
            mx.synchronize()
            elapsed = time.perf_counter() - started
            row = {"id": item["id"], "model": args.label, "modelReference": str(args.model_dir.resolve()),
                   "transcript": result.text.strip(), "elapsedSeconds": elapsed,
                   "audioSeconds": samples.shape[0] / 16000, "generationTokens": result.generation_tokens,
                   "segments": len(result.segments), "language": language,
                   "transcriptMode": args.transcript_mode, "mlxAudioVersion": version("mlx-audio"),
                   "mlxVersion": mx.__version__}
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            print(f"{index + 1}/{len(items)} {item['id']} {elapsed:.3f}s", flush=True)


def swift(args):
    """Runs ModelComparisonBenchmarkTests/benchmarkCohereTranscribe from a built test bundle."""
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    environment = dict(os.environ)
    settings = {
        "VOICEINK_COMPARISON_MANIFEST": str(args.manifest.resolve()),
        "VOICEINK_COMPARISON_OUTPUT": str(args.output.resolve()),
        "VOICEINK_COMPARISON_COHERE_MODEL": str(args.model_dir.resolve()),
        "VOICEINK_COMPARISON_LANGUAGE": args.language,
        "VOICEINK_COMPARISON_TRANSCRIPT_MODE": args.transcript_mode,
        "VOICEINK_COMPARISON_MODEL_LABEL": args.label,
    }
    if args.limit:
        settings["VOICEINK_COMPARISON_LIMIT"] = str(args.limit)
    # xcodebuild forwards TEST_RUNNER_-prefixed variables to the test process.
    environment.update({f"TEST_RUNNER_{key}": value for key, value in settings.items()})
    command = ["xcodebuild", "test-without-building", "-xctestrun", str(args.xctestrun),
               "-destination", "platform=macOS,arch=arm64", "-parallel-testing-enabled", "NO",
               "-only-testing:VoiceInkTests/ModelComparisonBenchmarkTests/benchmarkCohereTranscribe()"]
    with gpu_lock(args.lock_file):
        completed = subprocess.run(command, env=environment, capture_output=True, text=True)
    log = args.output.with_suffix(".xcodebuild.log")
    log.write_text(completed.stdout + completed.stderr)
    if completed.returncode != 0 or not args.output.exists():
        raise SystemExit(f"xcodebuild failed ({completed.returncode}); see {log}")
    print(f"Wrote {args.output}")


def load_rows(path):
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        rows[row["id"]] = row
    return rows


def word_errors(reference_text, hypothesis_text):
    ref, hyp = reference_text.split(), hypothesis_text.split()
    matcher = difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False)
    errors = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag != "equal")
    return errors, len(ref)


def compare(args):
    report = []
    for swift_path, reference_path in zip(args.swift, args.reference):
        swift_rows, reference_rows = load_rows(swift_path), load_rows(reference_path)
        if set(swift_rows) != set(reference_rows):
            raise SystemExit(f"Item sets differ: {swift_path} vs {reference_path}")
        mismatches = []
        for item_id, reference_row in reference_rows.items():
            swift_text, reference_text = swift_rows[item_id]["transcript"], reference_row["transcript"]
            if swift_text != reference_text:
                errors, words = word_errors(reference_text, swift_text)
                mismatches.append({"id": item_id, "reference": reference_text, "swift": swift_text,
                                   "wordDifferences": errors, "referenceWords": words,
                                   "swiftTokens": swift_rows[item_id].get("generationTokens"),
                                   "referenceTokens": reference_row.get("generationTokens")})
        entry = {"swift": str(swift_path), "reference": str(reference_path), "items": len(reference_rows),
                 "identical": len(reference_rows) - len(mismatches), "mismatches": mismatches}
        report.append(entry)
        print(f"{swift_path.name}: {entry['identical']}/{entry['items']} identical")
        for mismatch in mismatches:
            print(f"  {mismatch['id']} ({mismatch['wordDifferences']} word differences)")
            print(f"    mlx-audio: {mismatch['reference']}")
            print(f"    swift:     {mismatch['swift']}")
    if args.output:
        if args.output.exists():
            raise SystemExit(f"Refusing to overwrite {args.output}")
        args.output.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("prepare")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--fleurs-dir", type=Path, required=True, help="Directory with samples.json and audio/")
    p.add_argument("--fleurs-revision", required=True)
    p.add_argument("--librispeech-manifest", type=Path, required=True)
    p.add_argument("--librispeech-count", type=int, default=30)
    p.add_argument("--long-count", type=int, default=4)
    p.add_argument("--long-seconds", type=float, default=80)

    for name in ("reference", "swift"):
        p = commands.add_parser(name)
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--model-dir", type=Path, required=True)
        p.add_argument("--label", required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--language", default="en", help="ISO code, 'auto', or 'manifest' for per-item languages")
        p.add_argument("--transcript-mode", choices=["verbatim", "clean"], default="verbatim")
        p.add_argument("--limit", type=int)
        p.add_argument("--lock-file", type=Path)
        if name == "reference":
            # The Swift runtime caps a clip at generation_config max_length (512) minus the 6-token prompt.
            p.add_argument("--max-new-tokens", type=int, default=506)
        else:
            p.add_argument("--xctestrun", type=Path, required=True)

    p = commands.add_parser("compare")
    p.add_argument("--swift", type=Path, nargs="+", required=True)
    p.add_argument("--reference", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path)

    args = parser.parse_args()
    if args.command == "compare" and len(args.swift) != len(args.reference):
        parser.error("--swift and --reference need the same number of files")
    {"prepare": prepare, "reference": reference, "swift": swift, "compare": compare}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
