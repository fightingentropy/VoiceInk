# Model admission benchmark

The benchmark uses public human speech with independent references. It never uses saved VoiceInk transcripts as ground truth. Model providers are added to the app only after the candidate passes the comparison gate.

**Shipped local models (since 7 December 2026):** Cohere Transcribe 2, `mlx-community/cohere-transcribe-2.0-8bit` at `062c60e1cbad7fdb2591235b569fb8ba6b709f8b`, is the default local model, in clean mode. Cohere Transcribe 2 Nano, `mlx-community/cohere-transcribe-2.0-nano-8bit` at `a672c2ff33b580749bd81473b4526a1a0b021e9f`, is the optional faster one. Both run on the native Swift MLX runtime in `VoiceInk/Services/CohereTranscribe/`. They replaced Cohere Transcribe 03-2026 (v1), whose runtime was removed; see "Result: 7 December 2026".

## Corpus and scoring

```sh
uv run scripts/benchmark_models.py prepare --output .codex-build/model-benchmark-YYYYMMDD
```

This selects 100 clean and 100 challenging LibriSpeech test clips deterministically, with at most four clips per speaker, and adds four synthetic no-speech checks. The manifest records the dataset revision, audio hashes, selection seed, references, and acceptance criteria. Existing manifests are never overwritten. The reference text must not be sent to the candidate.

The 2 October 2026 run is in `.codex-build/model-benchmark-20261002/`. It contains 200 speech clips from 67 speakers and 3,702 normalized reference words. Model/build provenance, raw results, scored results, and Xcode results are saved alongside the manifest.

### Conversational corpus

LibriSpeech is read speech. A second manifest covers spontaneous and dictation-like English from the Open ASR Leaderboard test sets:

```sh
uv run scripts/benchmark_models.py prepare-conversational \
  --output .codex-build/model-benchmark-YYYYMMDD/conversational --per-source 33 --max-download-gb 8
uv run scripts/benchmark_models.py verify --manifest .codex-build/model-benchmark-YYYYMMDD/conversational/manifest.json
```

It samples `hf-audio/open-asr-leaderboard` at pinned revision `de79e57adf9983993bcc72586d7313460825f5eb`: AMI headset meetings, Earnings-22 and SPGISpeech earnings calls, GigaSpeech podcasts/YouTube, and VoxPopuli parliament speeches. Clips are 2–30 seconds, so every model gets a single window, with at least four reference words and at most three clips per AMI speaker or source recording. Order is by seeded hash. Earnings-22 has only six test calls, so it contributes 18 clips. TED-LIUM is excluded because it was removed upstream for licensing reasons. Selection uses HTTP range reads of the Parquet footers and text columns. Only row groups containing selected clips are downloaded, about 3.8 GB in total. Audio stored above 16 kHz or in stereo is channel-averaged and resampled with soxr, as `datasets` does when decoding. `itemSources` records each clip's shard, row group, row, and source-audio hash. The no-speech checks are identical to the LibriSpeech ones. Reference styles differ by source: some are lowercased, and some drop fillers. Compare only normalized WER, never casing or punctuation. `score` reports one stratum per source.

The 7 December 2026 run is in `.codex-build/model-benchmark-20261207/conversational/`. It has 150 speech clips (20.8 minutes, 114 speaker/recording clusters) and 3,392 normalized reference words.

## Result: 2 October 2026

No candidate passed the admission gate, so none was added to the app. All six configurations completed the same 204 cases: 1,224 measured results, with no missing, failed, or truncated generation.

- Cohere native MLX 8-bit baseline: **2.03% WER**, 131 ms median / 298 ms p95 warm inference, text on 2 of 4 no-speech inputs.
- ARK-ASR-3B MLX BF16: **2.13% WER**, 769 ms / 2,000 ms, text on 3 of 4 no-speech inputs. Accuracy was statistically indistinguishable from Cohere; the speaker-bootstrap 95% interval for the WER difference was −0.34 to +0.55 percentage points. It demonstrated no accuracy gain and was substantially slower.
- MOSS 2B MLX BF16: **2.81% WER**, 507 ms / 1,157 ms, text on all 4 no-speech inputs.
- MOSS 2B MLX 4-bit decoder: **3.35% WER**, 308 ms / 656 ms, text on all 4 no-speech inputs.
- Nemotron English, FluidAudio Core ML INT8 / 1,120 ms: **3.70% WER**, 84 ms / 240 ms, no text on the 4 no-speech inputs. It was faster than Cohere and better on these silence checks, but made 137 word errors versus Cohere's 75, so it failed the accuracy requirement.
- Nemotron English, speech-swift Core ML INT8 / 160 ms: **17.80% WER**, 876 ms / 2,520 ms, no text on the 4 no-speech inputs. Treat this as a poor conversion/runtime configuration, not a model-family verdict. The alternative implementation above was measured because this result was unexpectedly weak.

The scorer's known-answer checks verified exact word errors, improvement/tie decisions, speed and silence gates, and rejection of missing/duplicate samples, truncated audio, token-limit failures, mixed model labels, and invalid timings. Native benchmark executables built in Release. Full details are in `comparison.json`, `provenance.json`, and `scorer-validation.txt` in the run directory. This is a public read-English screen, not proof of personal dictation quality.

After evaluation, the candidate weights, isolated Python environments, downloaded runtime repositories, and temporary build directories were removed at the user's request. `asset-cleanup.json` records the exact directories. The manifest, audio, raw outputs, scores, and provenance are retained; rerunning candidate inference requires downloading its assets again. At the time VoiceInk offered Cohere Transcribe 03-2026 locally, OpenAI Live, and xAI.

## Result: 7 December 2026

Cohere Transcribe 2 replaced v1 as the local model. Full tables are in `.codex-build/model-benchmark-20261207/summary.md`; scored files are next to it. Machine: Apple M4 Pro, 48 GB. Every timed run held `gpu.lock`.

**Python sweep (mlx-audio and other runtimes, both manifests).** Cohere Transcribe 2 2B had the lowest pooled WER of 22 configurations: 3.57% verbatim and 3.67% clean over 7,094 words. Granite Speech 5.0 2B (3.79–3.86%) and Nemotron 3.5 Transcribe 30B-A4B NVFP4 (3.89%) were not significantly different but took 440–800 ms median and 7.5–25 GB, and produced text on 4–8 of 8 no-speech clips. Whisper large-v3 (turbo and fp16), Qwen3-ASR, SOV-Transcribe-1, Nemotron 3.5 8-bit and Parakeet TDT 0.6B v3 were significantly worse on at least one manifest. Among the Cohere 2 builds, bf16 was no more accurate than 8-bit and 20% slower; 6-bit matched 8-bit but was no faster; 4-bit was significantly worse on conversational speech (+0.21 pp). `en` and `auto` were equivalent on English audio.

**Native Swift runtime, against native v1 (`cohere-native-8bit`).** One session, sequential, from a Release test bundle. Δ is WER minus v1's in percentage points, with the paired cluster-bootstrap 95% CI; latency is warm per clip.

| Model | LS WER | LS Δ [95% CI] | LS ms med / p95 | Conv WER | Conv Δ [95% CI] | Conv ms med / p95 | Non-speech clips with text |
|---|---|---|---|---|---|---|---|
| v1 03-2026 8-bit (previous default) | 2.03 | — | 129 / 290 | 5.40 | — | 156 / 299 | 14 / 25 |
| Cohere Transcribe 2, 8-bit clean (default) | 1.89 | −0.14 [−0.57, +0.28] | 127 / 271 | 5.60 | +0.21 [−0.52, +0.90] | 147 / 280 | 1 / 25 |
| Cohere Transcribe 2, 8-bit verbatim | — | — | — | 5.48 | +0.09 [−0.62, +0.74] | 147 / 284 | — |
| Cohere Transcribe 2 Nano, 8-bit clean | 2.84 | +0.81 [+0.28, +1.36] | 43 / 98 | 5.87 | +0.47 [−0.24, +1.16] | 54 / 105 | 1 / 25 |

- **Accuracy.** 2B is statistically indistinguishable from v1 on both sets, so "at least as accurate", not "more accurate". It is much better on Earnings-22 (7.96% vs 10.54%) and SPGISpeech (1.94% vs 2.62%), and worse on AMI (6.54% vs 3.79%) because clean mode drops the fillers AMI's references keep; verbatim narrows that to 4.48%. Clean vs verbatim is not significant (−0.12 pp [−0.57, +0.34] for verbatim). Nano is significantly worse than v1 on read speech.
- **Non-speech.** On the 25-clip manifest v1 inserted text on 14 clips, mostly invented sentences ("I'm not going to lie." on breathing, "Thank you." on keyboard and fan noise, a three-sentence hallucination on mic hiss). 2B and Nano each produced one word on the same 0.4 s mouse tap. On the speech manifests' silence clips v1 said "Thank you." on 4 of 8; v2 on none. VoiceInk has no VAD and pastes any text, so this decided the switch.
- **Latency.** 2B matches v1 (2–6% faster at the median, 7% at p95). Nano is about 3x faster.
- **Port check.** Native v2 transcripts matched mlx-audio v2 on 204/204 (2B and Nano, LibriSpeech) and 151–153/154 conversational clips, with identical WER to two decimals; the differences are punctuation or "eight"/"8". Native runs were about 10% faster per clip. Re-running native v1 reproduced its 2 October transcripts on 204/204 clips.

No candidate passes the formal admission gate, which needs a significant WER gain. Cohere Transcribe 2 was adopted because it is at least as accurate as v1, with the same latency, and stops inventing text when nothing is said. Nano ships as the optional fast model.

## Benchmarking the shipped runtime

`ModelComparisonBenchmarkTests/benchmarkCohereTranscribe` runs the app's Cohere Transcribe 2 runtime. Build the test bundle using Release with `ENABLE_TESTABILITY=YES`; Debug builds are about twice as slow. The test is disabled unless both of the first two environment variables are supplied to the test target:

- `VOICEINK_COMPARISON_MANIFEST`: absolute path to the corpus manifest.
- `VOICEINK_COMPARISON_OUTPUT`: absolute path to a new JSONL output file.
- `VOICEINK_COMPARISON_COHERE_MODEL`: a model directory or a pinned repository (default: the shipped 2B repository, which must already be downloaded). Pass a directory to pin the tested weights.
- `VOICEINK_COMPARISON_LANGUAGE`: `en` (default), `auto`, or `manifest` to use each item's `language`.
- `VOICEINK_COMPARISON_TRANSCRIPT_MODE`: `clean` (default, as in the app) or `verbatim`.
- `VOICEINK_COMPARISON_MODEL_LABEL`: label written to the results.
- `VOICEINK_COMPARISON_LIMIT`: run only the first N items.

Either pass the variables with a `TEST_RUNNER_` prefix in the environment of `xcodebuild test-without-building` (as `scripts/cohere2_parity.py swift` does), or set them in the test target's `EnvironmentVariables` in a copy of the generated `.xctestrun` file, kept next to the original so `__TESTROOT__` paths still resolve. Run only `VoiceInkTests/ModelComparisonBenchmarkTests` with `-parallel-testing-enabled NO` and `-destination 'platform=macOS,arch=arm64'`, holding the GPU lock.

The measured time covers warm native inference, excluding model loading, file decoding, UI, and paste overhead. A real audio clip is used for warmup. Raw model output is scored before app formatting, dictionary replacement, or output filtering. Result rows carry `generationTokens`, `language`, and `transcriptMode` in addition to the scorer's fields and can be passed to `benchmark_models.py score` unchanged. The v1 rows in the run directories (`cohere-native-8bit`) came from the removed v1 runtime and remain the historical baseline.

`CohereTranscribe2SmokeTests` is a quicker end-to-end check of the dictation path (recorder PCM through `CohereTranscribeTranscriptionService`): a short clip, a 45-second dictation that is split and rejoined, and silence. It runs when `VOICEINK_COHERE_SMOKE_MODEL` (model directory or downloaded pinned repository) and `VOICEINK_COHERE_SMOKE_MANIFEST` (a speech manifest) are set.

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

## Cohere Transcribe 2 native runtime

`VoiceInk/Services/CohereTranscribe/CohereTranscribe2*.swift` is a native Swift MLX port of Cohere Transcribe 2 (`cohere_asr_v2`), ported from mlx-audio 0.6.10. One code path runs both pinned 8-bit builds, `mlx-community/cohere-transcribe-2.0-8bit` (2B) and `mlx-community/cohere-transcribe-2.0-nano-8bit` (Nano). Everything that differs between them comes from `config.json`. Given a model directory, the runtime also loads the bf16 MLX conversions and original Hugging Face checkpoints, which have NeMo-style tensor names and PyTorch convolution layouts. Word-timestamp and CTC heads are never loaded.

`scripts/cohere2_parity.py swift` runs `benchmarkCohereTranscribe` from a built bundle. It passes the variables via `TEST_RUNNER_` and holds the GPU lock:

```sh
xcodebuild build-for-testing -project VoiceInk.xcodeproj -scheme VoiceInk -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath .codex-build/<run>/native-build \
  ENABLE_TESTABILITY=YES CODE_SIGNING_ALLOWED=NO
python3 -I scripts/cohere2_parity.py swift \
  --xctestrun .codex-build/<run>/native-build/Build/Products/<generated>.xctestrun \
  --manifest .codex-build/model-benchmark-20261002/manifest.json \
  --model-dir <weights>/cohere2-8bit --label cohere2-native-8bit --language en --transcript-mode verbatim \
  --output .codex-build/<run>/cohere2-native-8bit.jsonl --lock-file .codex-build/<run>/gpu.lock
```

### Parity with mlx-audio (7 December 2026)

The `prepare`, `reference`, and `compare` subcommands of `scripts/cohere2_parity.py` run the parity check. Run `reference` in the mlx-audio environment. Inputs are in `.codex-build/model-benchmark-20261207/parity/`. `all.json` has 90 items:

- The 28 FLEURS clips from `CohereLabs/cohere-transcribe-2.0` `tests/audio` at `48365bd792a8542f8a833ee468c261106a9dc80d`, in their own language.
- The same 28 clips with the `en` prompt.
- The first 30 LibriSpeech items of the 2 October manifest.
- Four recordings of 80–85 seconds, made by joining consecutive LibriSpeech clips. These exercise the long-audio chunking.

Both runtimes used the same weights and PCM, with a 506-token cap per clip.

| Model | Mode | Identical transcripts |
| --- | --- | --- |
| 2B 8-bit | verbatim | 84 / 90 |
| 2B 8-bit | clean | 88 / 90 |
| Nano 8-bit | verbatim | 87 / 90 |
| Nano 8-bit | clean | 88 / 90 |

Every mismatch was traced by re-running the reference decode and recording the margin between the top two logits at each step (`parity/parity-margins.txt`). Each one starts at a token whose top two bf16 logits are within 0.125, at most one bf16 step at that magnitude, and 7 of the 13 are exact ties. The mismatches are punctuation, quoting, or a single word. They come from numeric noise between MLX 0.31.4 (mlx-swift) and MLX 0.32.5 (Python), not from a port error. As an independent check, on the 28 native-language FLEURS clips the Swift 2B output matched the repository's float32 transformers transcripts 52 / 56 times, against 51 / 56 for mlx-audio.

The Release build is as fast as mlx-audio. On the 30 LibriSpeech clips, 2B verbatim, the median was 131 ms against 138 ms, at 205 against 187 generated tokens/s. Debug builds are about twice as slow, so time only Release builds.

## Non-speech hallucination manifest

VoiceInk has no VAD and drops only empty transcripts, so any text a model produces for a recording with no words in it gets inserted. `scripts/prepare_nonspeech.py` builds a 25-clip manifest with `referenceText` "" for every item, and `stratum` set to the sound type. It takes 15 ESC-50 clips (keyboard, mouse clicks, breathing, coughing, footsteps, door knock and creak, plus two 0.4–0.6 s hotkey-tap crops) from the pinned Hugging Face mirror `ashraq/esc50` at `e3e2a63ffff66b9a9735524551e3818e96af03ee`. ESC-50 is licensed CC BY-NC 3.0, so these clips are for local evaluation only. The other 10 clips are generated: fan and HVAC room tone, instrumental music heard through a wall, low-level white and pink noise, microphone hiss, and 0.3 s and 1 s clips. Every clip passes a Silero VAD speech screen (`mlx-community/silero-vad` at `7bc17f22d3c0451bd3a6cd71e759b009271ff49a`, run in the mlx-audio environment). Selection never uses ASR output.

```sh
uv run scripts/prepare_nonspeech.py --output .codex-build/<run>/nonspeech --source-dir <dir with the two shards> \
  --vad-python <mlx-audio venv>/bin/python --vad-model <silero-vad dir> --lock-file .codex-build/<run>/gpu.lock
```

When every reference in a manifest is empty, `benchmark_models.py score` switches to a hallucination report. For each model it gives `clipsWithText` (raw transcript non-empty after trimming, which is what VoiceInk would insert), `clipsWithNormalizedText`, counts by stratum, and every output text. Speech manifests are scored exactly as before.
