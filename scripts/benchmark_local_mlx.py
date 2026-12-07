"""Run the fixed VoiceInk corpus through an installed local MLX backend.

Use the candidate's isolated Python environment; see model-benchmark.md.
Audio decoding and model loading are outside the measured inference time.
"""
import argparse
import contextlib
import fcntl
import hashlib
import inspect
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


@contextlib.contextmanager
def gpu_lock(path):
    """Hold an exclusive advisory lock so timed GPU runs never overlap."""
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


def count_tokens(result):
    """Generated-token count from an mlx-audio result, or None when not reported."""
    tokens = getattr(result, "generation_tokens", None)
    if tokens:
        return int(tokens)
    segments = getattr(result, "segments", None) or []
    if segments and all(isinstance(s, dict) and "tokens" in s for s in segments):
        return sum(len(s["tokens"]) for s in segments)  # Whisper
    sentences = getattr(result, "sentences", None)
    if sentences is not None:
        return sum(len(s.tokens) for s in sentences)  # Transducer/CTC aligned result
    return tokens


def mlx_audio_backend(args):
    """Load any mlx-audio STT model and return (transcribe, audio_kind, description)."""
    from mlx_audio.stt.utils import MODEL_REMAPPING, load_model
    from mlx_audio.utils import load_config

    config_type = load_config(args.model_dir).get("model_type")
    model = load_model(str(args.model_dir.resolve()))
    module_family = type(model).__module__.split(".")[3]  # mlx_audio.stt.models.<family>.*
    family = MODEL_REMAPPING.get(config_type, module_family)
    if family != module_family:
        print(f"Config model_type {config_type!r} maps to {family}, loaded {module_family}; using loaded", flush=True)
        family = module_family
    language = None if args.language == "auto" else args.language
    limit = args.max_new_tokens
    audio_kind = "mlx"
    # Per-family generate kwargs. Greedy decoding, no streaming, no word timestamps.
    if family == "cohere_asr_v2":
        kwargs = {"language": args.language, "transcript_mode": args.transcript_mode,
                  "max_tokens": limit, "word_timestamps": False}
        limit_tokens = limit
    elif family == "cohere_asr":
        if language is None:
            raise SystemExit("Cohere Transcribe v1 requires an explicit --language")
        kwargs = {"language": language, "punctuation": True, "max_tokens": limit}
        limit_tokens = limit
    elif family == "whisper":
        # A single float temperature disables the sampled-temperature fallback.
        # Whisper keeps its own per-window cap (n_text_ctx // 2, 224 tokens);
        # max_tokens is not a Whisper generate parameter.
        kwargs = {"language": language, "temperature": 0.0, "word_timestamps": False}
        limit_tokens = min(limit, model.dims.n_text_ctx // 2)
    elif family in ("parakeet", "nemotron_asr", "phonon", "phonon2", "fluid_speech", "lasr_ctc", "wav2vec", "mms"):
        # Transducer/CTC models: no prompt, language, or token budget.
        if language not in (None, "en"):
            print(f"{family} has no language argument; ignoring --language {language}", flush=True)
        kwargs = {}
        limit_tokens = None
    elif family == "qwen3_asr":
        kwargs = {"language": language, "max_tokens": limit, "temperature": 0.0}  # ISO codes map to names
        limit_tokens = limit
    elif family == "granite_speech":
        # Granite's `language` selects translation; source_language marks the spoken
        # language, so English and auto pass neither. punctuate selects the Granite
        # Speech 5.0 card prompt ("transcribe the speech with proper punctuation and
        # capitalization."); the older default prompt returns mostly lowercase text.
        kwargs = {"max_tokens": limit, "temperature": 0.0, "task": "asr", "word_timestamps": False,
                  "punctuate": True}
        if language not in (None, "en"):
            kwargs["source_language"] = language
        limit_tokens = limit
    elif family == "canary":
        if language is None:
            raise SystemExit("Canary requires an explicit --language")
        kwargs = {"source_lang": language, "target_lang": language, "use_pnc": True,
                  "max_tokens": limit, "temperature": 0.0}
        limit_tokens = limit
    elif family == "nemotron_transcribe":
        kwargs = {"task": "asr", "max_tokens": limit, "temperature": 0.0, "word_timestamps": False,
                  "enable_thinking": False}
        limit_tokens = limit
    elif family == "voxtral":
        kwargs = {"language": language, "max_tokens": limit, "temperature": 0.0}
        audio_kind = "numpy"
        limit_tokens = limit
    elif family == "sovereignai_transcribe":
        # The language is interpolated into a natural-language instruction
        # ("The spoken language is {language}."), so pass a name, not an ISO code.
        names = {"en": "English", "fr": "French", "de": "German", "es": "Spanish",
                 "it": "Italian", "pt": "Portuguese", "nl": "Dutch"}
        kwargs = {"language": names.get(language, language), "max_tokens": limit, "temperature": 0.0}
        limit_tokens = limit
    else:
        kwargs = {"language": language, "max_tokens": limit, "temperature": 0.0, "word_timestamps": False}
        limit_tokens = limit
    parameters = inspect.signature(model.generate).parameters
    kwargs.update({k: False for k in ("verbose", "stream") if k in parameters})
    if family == "whisper":
        kwargs["verbose"] = None  # Whisper shows a progress bar for verbose=False
    dropped = sorted(k for k in kwargs if k not in parameters)
    kwargs = {k: v for k, v in kwargs.items() if k in parameters}
    if "max_tokens" not in kwargs and family not in ("whisper",):
        limit_tokens = None
    if dropped:
        print(f"{family}.generate does not accept {dropped}; not passed", flush=True)
    print(f"mlx-audio family {family}; generate kwargs {kwargs}", flush=True)

    def transcribe(samples):
        result = model.generate(samples, **kwargs)
        tokens = count_tokens(result)
        reached = limit_tokens is not None and tokens is not None and tokens >= limit_tokens
        if family == "sovereignai_transcribe":
            reached = result.finish_reason == "length"  # its token count includes the EOS token
        return result.text.strip(), tokens, {}, reached

    from importlib.metadata import version
    description = {"family": family, "configModelType": config_type, "generateKwargs": kwargs,
                   "droppedKwargs": dropped, "tokenLimit": limit_tokens,
                   "mlxAudioVersion": version("mlx-audio")}
    return transcribe, audio_kind, description


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["ark", "moss", "mlx-audio"], required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--runtime-revision", help="Defaults to mlx-audio==<version> for --backend mlx-audio")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Smoke run only; incomplete runs cannot be scored")
    parser.add_argument("--language", default="en", help="mlx-audio: ISO code, or 'auto' for model detection")
    parser.add_argument("--transcript-mode", choices=["verbatim", "clean"], default="verbatim",
                        help="mlx-audio Cohere Transcribe 2 only")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--lock-file", type=Path, help="Exclusive flock held for model load, warmup, and timed loop")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to replace {args.output}")
    run_path = args.output.with_suffix(".run.json")
    if args.backend == "mlx-audio" and run_path.exists():
        raise SystemExit(f"Refusing to replace {run_path}")
    if args.runtime_revision is None:
        if args.backend != "mlx-audio":
            raise SystemExit("--runtime-revision is required for this backend")
        from importlib.metadata import version
        args.runtime_revision = f"mlx-audio=={version('mlx-audio')}"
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

    with gpu_lock(args.lock_file):
        run(args, items, audio, run_path)


def run(args, items, audio, run_path):
    limit = args.max_new_tokens
    started = time.perf_counter()
    if args.backend == "ark":
        from ark_asr_mlx import ArkASR
        backend = ArkASR.from_pretrained(args.model_dir)

        def transcribe(samples):
            result = backend.transcribe(samples, sample_rate=16000, max_new_tokens=limit)
            return result.text, result.generation_tokens, {}, result.generation_tokens >= limit
    elif args.backend == "moss":
        import torch
        from moss_mlx_conversion.backend.moss_transcribe import MossTranscribeBackend
        torch.set_num_threads(4)
        backend = MossTranscribeBackend.from_pretrained(args.model_dir, max_new_tokens=limit)

        def transcribe(samples):
            result = backend.generate(samples, language="English", max_new_tokens=limit)
            return result.text, result.generation_tokens, result.timings, result.generation_tokens >= limit
    else:
        transcribe, audio_kind, description = mlx_audio_backend(args)
        if audio_kind == "mlx":
            audio = [mx.array(samples) for samples in audio]
            mx.eval(audio)
        description.update({"modelLabel": args.model_label, "modelDir": str(args.model_dir.resolve()),
                            "modelRevision": args.revision, "runtimeRevision": args.runtime_revision,
                            "language": args.language, "transcriptMode": args.transcript_mode,
                            "maxNewTokens": limit, "manifest": str(args.manifest.resolve()),
                            "limit": args.limit, "mlxVersion": mx.__version__,
                            "device": mx.device_info() if hasattr(mx, "device_info") else None})
        with run_path.open("x") as handle:
            handle.write(json.dumps(description, indent=2, default=str) + "\n")

    mx.random.seed(0)
    transcribe(audio[0])
    mx.synchronize()
    warmup = time.perf_counter() - started
    print(f"Loaded and warmed {args.model_label} in {warmup:.2f}s", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        for index, (item, samples) in enumerate(zip(items, audio)):
            mx.synchronize()
            started = time.perf_counter()
            text, tokens, timings, limit_reached = transcribe(samples)
            mx.synchronize()
            elapsed = time.perf_counter() - started
            row = {
                "id": item["id"], "model": args.model_label,
                "modelReference": str(args.model_dir.resolve()),
                "modelRevision": args.revision, "runtimeRevision": args.runtime_revision,
                "transcript": text, "elapsedSeconds": elapsed,
                "audioSeconds": len(samples) / 16000, "warmupSeconds": warmup,
                "generationTokens": tokens, "generationLimitReached": limit_reached,
                "audioWasTruncated": False, "timings": timings,
                "peakMLXMemoryBytes": mx.get_peak_memory(),
            }
            output.write(json.dumps(row) + "\n")
            output.flush()
            print(f"{index + 1}/{len(items)} {item['id']} {elapsed:.3f}s", flush=True)


if __name__ == "__main__":
    main()
