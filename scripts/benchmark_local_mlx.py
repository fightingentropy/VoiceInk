"""Run the fixed VoiceInk corpus through an installed local MLX backend.

Use the candidate's isolated Python environment; see model-benchmark.md.
Audio decoding and model loading are outside the measured inference time.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

# All weights and tokenizers must already be downloaded. No inference network I/O.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import mlx.core as mx
import soundfile as sf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["ark", "moss"], required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--runtime-revision", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Smoke run only; incomplete runs cannot be scored")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to replace {args.output}")
    items = json.loads(args.manifest.read_text())["items"]
    if args.limit:
        items = items[:args.limit]
    audio = []
    for item in items:
        path = Path(item["audioPath"])
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != item["sha256"]:
            raise ValueError(f"Audio hash mismatch: {item['id']}")
        samples, rate = sf.read(path, dtype="float32")
        if rate != 16000 or samples.ndim != 1:
            raise ValueError(f"Expected mono 16 kHz: {item['id']}")
        if abs(len(samples) / rate - item["durationSeconds"]) > 1 / rate:
            raise ValueError(f"Duration mismatch: {item['id']}")
        audio.append(samples)

    started = time.perf_counter()
    if args.backend == "ark":
        from ark_asr_mlx import ArkASR
        backend = ArkASR.from_pretrained(args.model_dir)

        def transcribe(samples):
            result = backend.transcribe(samples, sample_rate=16000, max_new_tokens=256)
            return result.text, result.generation_tokens, {}
    else:
        import torch
        from moss_mlx_conversion.backend.moss_transcribe import MossTranscribeBackend
        torch.set_num_threads(4)
        backend = MossTranscribeBackend.from_pretrained(args.model_dir, max_new_tokens=256)

        def transcribe(samples):
            result = backend.generate(samples, language="English", max_new_tokens=256)
            return result.text, result.generation_tokens, result.timings

    transcribe(audio[0])
    mx.synchronize()
    warmup = time.perf_counter() - started
    print(f"Loaded and warmed {args.model_label} in {warmup:.2f}s", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        for index, (item, samples) in enumerate(zip(items, audio)):
            mx.synchronize()
            started = time.perf_counter()
            text, tokens, timings = transcribe(samples)
            mx.synchronize()
            elapsed = time.perf_counter() - started
            row = {
                "id": item["id"], "model": args.model_label,
                "modelReference": str(args.model_dir.resolve()),
                "modelRevision": args.revision, "runtimeRevision": args.runtime_revision,
                "transcript": text, "elapsedSeconds": elapsed,
                "audioSeconds": len(samples) / 16000, "warmupSeconds": warmup,
                "generationTokens": tokens, "generationLimitReached": tokens >= 256,
                "audioWasTruncated": False, "timings": timings,
                "peakMLXMemoryBytes": mx.get_peak_memory(),
            }
            output.write(json.dumps(row) + "\n")
            output.flush()
            print(f"{index + 1}/{len(items)} {item['id']} {elapsed:.3f}s", flush=True)


if __name__ == "__main__":
    main()
