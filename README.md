# VoiceInk

This is my fork of [VoiceInk](https://github.com/Beingpax/VoiceInk), a
dictation app for Mac. I wanted to shorten the pause between finishing a
sentence and seeing it appear at the cursor. Most of my work has been on
getting local transcription to run faster on Apple Silicon.

## Benchmarks

I ran each build three times on an M4 Pro with the model already loaded.
Each pass covered 350 clips of read and conversational speech and eight
non-speech checks. The table shows the average time per pass.

| Cohere Transcribe 2 | Build 240 | Build 242 | Time saved |
| --- | ---: | ---: | ---: |
| 2B (default) | 56.034 s | 38.906 s | 30.6% |
| Nano | 22.244 s | 13.156 s | 40.9% |

On the default model, the median time per clip fell from 141 ms to 96 ms.
Both builds produced the same text on 355 of the 358 cases for each model.
The timings exclude loading the audio, starting the GPU and pasting the
text. The optimised version takes longer to start from cold.

The [decoder](VoiceInk/Services/CohereTranscribe/CohereTranscribe2Runtime.swift)
queues the next token on the GPU while the CPU checks the current one.
I also combined several operations into [Metal kernels](VoiceInk/Services/CohereTranscribe/)
adapted from [nanoattention](https://github.com/justrach/nanoattention).
If a kernel fails its numerical checks, VoiceInk falls back to MLX.

See the [benchmark notes](scripts/model-benchmark.md) for the audio sources
and how I score transcription errors.

## Use it

Choose a microphone and a keyboard shortcut, then download a local model.
Hold the shortcut while you speak and release it to paste the text into
the active app. You can also set a shortcut for hands-free dictation.

Local models process audio on your Mac. Cloud models send it to the provider
you select. This fork discards temporary recordings after processing and
keeps no transcript history. It remembers your settings and dictionary.

## Build from source

Use an Apple Silicon Mac with macOS 14.4 or later and Xcode 16 or later.
Open `VoiceInk.xcodeproj` in Xcode, choose the **VoiceInk** scheme and
press **⌘R**. For a Debug build from the terminal, use `make build`.

Grant microphone access to record and Accessibility access to paste.
Run `make check` for the test suite. The [build guide](BUILDING.md) covers
signing, installing in Applications and preparing a release.

[GPLv3](LICENSE) · [Third-party notices](VoiceInk/Resources/ThirdPartyNotices.txt)
