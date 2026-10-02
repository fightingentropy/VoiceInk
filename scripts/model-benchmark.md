# Model admission benchmark

The benchmark uses public human speech with independent references. It never uses saved VoiceInk transcripts as ground truth. Model providers are added to the app only after the candidate passes the comparison gate.

## Corpus and scoring

```sh
uv run scripts/benchmark_models.py prepare --output .codex-build/model-benchmark-YYYYMMDD
```

This selects 100 clean and 100 challenging LibriSpeech test clips deterministically, with at most four clips per speaker, and adds four synthetic no-speech checks. The manifest records the dataset revision, audio hashes, selection seed, references, and acceptance criteria. Existing manifests are never overwritten. The reference text must not be sent to the candidate.

The 2 October 2026 run is in `.codex-build/model-benchmark-20261002/`. It contains 200 speech clips from 67 speakers and 3,702 normalized reference words. Model/build provenance, raw results, scored results, and Xcode results are saved alongside the manifest.

## Result: 2 October 2026

No candidate passed the admission gate, so none was added to the app. All six configurations completed the same 204 cases: 1,224 measured results, with no missing, failed, or truncated generation.

- Cohere native MLX 8-bit baseline: **2.03% WER**, 131 ms median / 298 ms p95 warm inference, text on 2 of 4 no-speech inputs.
- ARK-ASR-3B MLX BF16: **2.13% WER**, 769 ms / 2,000 ms, text on 3 of 4 no-speech inputs. Accuracy was statistically indistinguishable from Cohere; the speaker-bootstrap 95% interval for the WER difference was −0.34 to +0.55 percentage points. It demonstrated no accuracy gain and was substantially slower.
- MOSS 2B MLX BF16: **2.81% WER**, 507 ms / 1,157 ms, text on all 4 no-speech inputs.
- MOSS 2B MLX 4-bit decoder: **3.35% WER**, 308 ms / 656 ms, text on all 4 no-speech inputs.
- Nemotron English, FluidAudio Core ML INT8 / 1,120 ms: **3.70% WER**, 84 ms / 240 ms, no text on the 4 no-speech inputs. It was faster than Cohere and better on these silence checks, but made 137 word errors versus Cohere's 75, so it failed the accuracy requirement.
- Nemotron English, speech-swift Core ML INT8 / 160 ms: **17.80% WER**, 876 ms / 2,520 ms, no text on the 4 no-speech inputs. Treat this as a poor conversion/runtime configuration, not a model-family verdict. The alternative implementation above was measured because this result was unexpectedly weak.

The scorer's known-answer checks verified exact word errors, improvement/tie decisions, speed and silence gates, and rejection of missing/duplicate samples, truncated audio, token-limit failures, mixed model labels, and invalid timings. Native benchmark executables built in Release. Full details are in `comparison.json`, `provenance.json`, and `scorer-validation.txt` in the run directory. This is a public read-English screen, not proof of personal dictation quality.

After evaluation, the candidate weights, isolated Python environments, downloaded runtime repositories, and temporary build directories were removed at the user's request. `asset-cleanup.json` records the exact directories. The manifest, audio, raw outputs, scores, and provenance are retained; rerunning candidate inference requires downloading its assets again. VoiceInk now offers Cohere locally, OpenAI Live, and xAI.

## Native Cohere baseline

`ModelComparisonBenchmarkTests/benchmarkCohereBaseline` exercises the production native MLX runtime. Build the test bundle using Release with `ENABLE_TESTABILITY=YES`. The test is disabled unless both environment variables below are supplied to the test target:

- `VOICEINK_COMPARISON_MANIFEST`: absolute path to the corpus manifest.
- `VOICEINK_COMPARISON_OUTPUT`: absolute path to a new JSONL output file.
- `VOICEINK_COMPARISON_COHERE_MODEL`: optional absolute model directory, to pin the tested weights.

Set these in the test target's `EnvironmentVariables` in a copy of the generated `.xctestrun` file. Keep that copy next to the original so `__TESTROOT__` paths still resolve. Run only `VoiceInkTests/ModelComparisonBenchmarkTests` with `xcodebuild test-without-building`, `-parallel-testing-enabled NO`, and `-destination 'platform=macOS,arch=arm64'`.

The measured time covers warm native inference, excluding model loading, file decoding, UI, and paste overhead. A real audio clip is used for warmup. Audio truncation fails the test. Raw model output is scored before app formatting, dictionary replacement, or output filtering.

## Local candidates

All candidate inference is local. Downloads require network access; the Python runner then forces Hugging Face and Transformers offline. No reference text is passed to any model. Use separate environments because the candidate runtimes have different dependency requirements. Run inference sequentially, with builds and other model jobs finished first.

The pinned candidates for this experiment are:

- ARK-ASR-3B BF16: `leope/ark-asr-3B-mlx` at `63d9fb8ba352c5c7c65ff2336019048170563d63`. The repository includes its native MLX runtime. Download the full snapshot, then install its package into an isolated Python 3.12 environment with `uv pip install --python <venv>/bin/python -e <snapshot-directory> soundfile`.
- MOSS-Transcribe-preview-2B, 4-bit text decoder and BF16 encoder: `Peacockery/MOSS-Transcribe-preview-2B-MLX` at `f453d019e9efb64f7ed275d67b55999a5d2985c7`, subdirectory `MOSS-Transcribe-preview-2B-text-decoder-4bit-g64`. The full-precision `MOSS-Transcribe-preview-2B-bf16` variant is also tested to check whether quantization explains the outcome. Runtime: `https://github.com/chikingsley/peacock-asr` at `40b0ffde2821f2155bc235c8157c53c5a2e59c7a`. Install `projects/moss-mlx-conversion[mac]` into a separate Python 3.12 environment. This uses the runtime's default greedy MLX-LM generation; PyTorch is used only for preprocessing tensors, with four CPU threads.
- Nemotron Speech Streaming English 0.6B Core ML INT8: `aufklarer/Nemotron-Speech-Streaming-0.6B-CoreML-INT8` at `98641ed95601f5ff6d9ee9d1ec5467877664d0fb`. Download the full snapshot. `LocalASRBenchmark/Package.swift` pins the Swift runtime. This is the English model with 160 ms streaming geometry, using the library's default full-buffer transcription, silence padding, and `.all` compute units. It is not the multilingual 3.5 model.
- Nemotron Speech Streaming English 0.6B, alternative FluidAudio Core ML INT8 conversion: `FluidInference/nemotron-speech-streaming-en-0.6b-coreml` at `e673531caa6d25ab7baf5a8c14c9b99ba1551838`, subdirectory `nemotron_coreml_1120ms`. Runtime: FluidAudio at `0b1f46289fe27d95b5e66ad8be46e64f5ee02ae7`. Uses 1,120 ms chunks, CPU and Neural Engine, the fused decoder/joint graph, and the runtime's native Swift mel frontend. This follow-up distinguishes the unusually poor 160 ms conversion result from the model family; it is not a claim that either port establishes upstream NVIDIA model quality.

Snapshots can be downloaded with `huggingface_hub.snapshot_download(repo_id=..., revision=..., local_dir=...)`; use `allow_patterns=["MOSS-Transcribe-preview-2B-text-decoder-4bit-g64/**", "MOSS-Transcribe-preview-2B-bf16/**"]` for MOSS. The retained provenance records the pinned Hugging Face revisions and verified LFS SHA-256 hashes, alongside Python dependency freezes and Swift package resolution.

For example, after preparing MOSS:

```sh
<moss-venv>/bin/python scripts/benchmark_local_mlx.py \
  --backend moss \
  --model-dir <moss-snapshot>/MOSS-Transcribe-preview-2B-text-decoder-4bit-g64 \
  --model-label moss-2b-mlx-decoder-4bit \
  --revision f453d019e9efb64f7ed275d67b55999a5d2985c7 \
  --runtime-revision 40b0ffde2821f2155bc235c8157c53c5a2e59c7a \
  --manifest .codex-build/model-benchmark-20261002/manifest.json \
  --output .codex-build/model-benchmark-20261002/moss-2b-mlx-decoder-4bit.jsonl
```

ARK uses the same runner with `--backend ark`, its own environment and snapshot directory, and its pinned snapshot revision for both revision arguments. Full-precision MOSS uses `--backend moss`, the BF16 directory, and `--model-label moss-2b-mlx-bf16`. `--limit 3` is available for a smoke run; incomplete runs cannot pass scoring. Both backends use a 256-token generation cap, comfortably above the speech clips' lengths. A speech result reaching that cap is rejected.

Run the native Nemotron harness after building it:

```sh
swift build -c release --package-path scripts/LocalASRBenchmark \
  --scratch-path .codex-build/model-benchmark-20261002/nemotron-build

.codex-build/model-benchmark-20261002/nemotron-build/release/LocalASRBenchmark \
  .codex-build/model-benchmark-20261002/manifest.json \
  <nemotron-snapshot-directory> \
  .codex-build/model-benchmark-20261002/nemotron-english-coreml-int8.jsonl

.codex-build/model-benchmark-20261002/nemotron-build/release/FluidASRBenchmark \
  .codex-build/model-benchmark-20261002/manifest.json \
  <fluid-snapshot>/nemotron_coreml_1120ms \
  .codex-build/model-benchmark-20261002/nemotron-english-fluid-coreml-int8-1120ms.jsonl
```

The runners verify each audio hash and duration, preload PCM, warm up on the same first clip as Cohere, and write one result per input. Python MLX work is synchronized before stopping the timer. Model loading, file decoding, and UI are excluded; feature extraction and generation are included. Results cannot be overwritten accidentally.

## Compare

```sh
uv run scripts/benchmark_models.py score \
  --manifest .codex-build/model-benchmark-20261002/manifest.json \
  --results .codex-build/model-benchmark-20261002/cohere-native-8bit.jsonl \
            .codex-build/model-benchmark-20261002/moss-2b-mlx-decoder-4bit.jsonl \
            .codex-build/model-benchmark-20261002/moss-2b-mlx-bf16.jsonl \
            .codex-build/model-benchmark-20261002/ark-asr-3b-mlx-bf16.jsonl \
            .codex-build/model-benchmark-20261002/nemotron-english-coreml-int8.jsonl \
            .codex-build/model-benchmark-20261002/nemotron-english-fluid-coreml-int8-1120ms.jsonl \
  --output .codex-build/model-benchmark-20261002/comparison.json
```

The first result file is the baseline. Scoring rejects missing/duplicate IDs and failed or truncated inference. It uses EnglishTextNormalizer and pooled word edit distance, with a paired speaker-cluster bootstrap (10,000 resamples). The candidate must reduce WER by at least 10%, have an upper 95% confidence bound below zero for the WER difference, avoid additional no-speech hallucinations, and keep p95 finalization at or below the larger of 1 second and 1.25 times baseline p95.

This is a read-English screening benchmark. It does not establish punctuation quality, personal dictation accuracy, or performance on spontaneous conversation. It compares the available implementations, including their quantization choices, rather than isolating architecture alone. Full-buffer warm inference is not live-streaming finalization or full app end-to-end latency. Silence results are raw model output before VoiceInk's filtering.
