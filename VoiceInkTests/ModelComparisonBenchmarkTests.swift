import Foundation
import Testing
@testable import VoiceInk

/// Opt-in evaluation of the shipped Cohere Transcribe 2 runtime on independently
/// labeled audio. The manifest and output paths must be explicitly supplied by
/// the benchmark runner; see `scripts/model-benchmark.md`.
@Suite(.serialized, .timeLimit(.minutes(60)))
struct ModelComparisonBenchmarkTests {
    /// Runs only when `VOICEINK_COMPARISON_MANIFEST` and `VOICEINK_COMPARISON_OUTPUT`
    /// are set. Optional:
    /// - `VOICEINK_COMPARISON_COHERE_MODEL`: a model directory or a pinned
    ///   repository (default: the 2B model the app ships as its default).
    /// - `VOICEINK_COMPARISON_LANGUAGE`: `en` (default), `auto`, or `manifest`
    ///   for each item's `language`.
    /// - `VOICEINK_COMPARISON_TRANSCRIPT_MODE`: `clean` (default, as in the app) or `verbatim`.
    /// - `VOICEINK_COMPARISON_MODEL_LABEL`: label written to the results.
    /// - `VOICEINK_COMPARISON_LIMIT`: run only the first N items.
    @Test
    func benchmarkCohereTranscribe() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let manifestPath = environment["VOICEINK_COMPARISON_MANIFEST"],
              let outputPath = environment["VOICEINK_COMPARISON_OUTPUT"] else { return }

        let manifest = try JSONDecoder().decode(
            ComparisonManifest.self,
            from: Data(contentsOf: URL(fileURLWithPath: manifestPath))
        )
        let limit = environment["VOICEINK_COMPARISON_LIMIT"].flatMap(Int.init) ?? manifest.items.count
        let items = Array(manifest.items.prefix(limit))
        #expect(!items.isEmpty)
        guard let first = items.first else { return }

        let modelReference = environment["VOICEINK_COMPARISON_COHERE_MODEL"]
            ?? LocalCohereTranscribe2Configuration.standardRepository
        let languageSetting = environment["VOICEINK_COMPARISON_LANGUAGE"] ?? "en"
        let modeSetting = environment["VOICEINK_COMPARISON_TRANSCRIPT_MODE"]
            ?? LocalCohereTranscribe2Configuration.transcriptMode(removesFillerWords: true).rawValue
        let transcriptMode = try #require(CohereTranscribe2TranscriptMode(rawValue: modeSetting))
        let label = environment["VOICEINK_COMPARISON_MODEL_LABEL"] ?? "cohere-transcribe-2-native"
        func language(for item: ComparisonItem) throws -> String {
            guard languageSetting == "manifest" else { return languageSetting }
            return try #require(item.language, "\(item.id) has no language")
        }

        let runtime = CohereTranscribe2Runtime.shared
        await runtime.releaseModels()

        let clock = ContinuousClock()
        let warmupStart = clock.now
        try await runtime.warmupModel(
            modelReference: modelReference, language: language(for: first), transcriptMode: transcriptMode
        )
        let warmupAudio = try TestAudioFileLoader.loadMonoSamples(
            URL(fileURLWithPath: first.audioPath), sampleRate: 16_000
        )
        _ = try await runtime.transcribe(
            audioSamples: warmupAudio, sampleRate: 16_000, modelReference: modelReference,
            language: language(for: first), transcriptMode: transcriptMode
        )
        let warmupSeconds = seconds(warmupStart.duration(to: clock.now))

        let outputURL = URL(fileURLWithPath: outputPath)
        try FileManager.default.createDirectory(at: outputURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        // Refuse to silently replace an earlier experiment.
        #expect(!FileManager.default.fileExists(atPath: outputPath))
        guard !FileManager.default.fileExists(atPath: outputPath) else { return }
        FileManager.default.createFile(atPath: outputPath, contents: nil)
        let output = try FileHandle(forWritingTo: outputURL)
        defer { try? output.close() }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        for (index, item) in items.enumerated() {
            let audio = try TestAudioFileLoader.loadMonoSamples(
                URL(fileURLWithPath: item.audioPath), sampleRate: 16_000
            )
            let itemLanguage = try language(for: item)
            let start = clock.now
            let result = try await runtime.transcribe(
                audioSamples: audio, sampleRate: 16_000, modelReference: modelReference,
                language: itemLanguage, transcriptMode: transcriptMode
            )
            let elapsed = seconds(start.duration(to: clock.now))
            // The runtime chunks long audio instead of truncating it.
            let row = ComparisonResult(
                id: item.id, model: label, modelReference: modelReference,
                transcript: result.text, elapsedSeconds: elapsed,
                audioSeconds: Double(audio.count) / 16_000,
                warmupSeconds: warmupSeconds, stopReason: String(describing: result.stopReason),
                audioWasTruncated: false, generationTokens: result.generatedTokenIDs.count,
                language: itemLanguage, transcriptMode: transcriptMode.rawValue
            )
            try output.write(contentsOf: encoder.encode(row))
            try output.write(contentsOf: Data([10]))
            try output.synchronize()
            print("VOICEINK_COMPARISON_PROGRESS \(index + 1)/\(items.count) \(item.id) \(elapsed)s")
        }
        await runtime.releaseModels()
        print("VOICEINK_COMPARISON_REPORT \(outputPath)")
    }

    private func seconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
    }
}

private struct ComparisonManifest: Decodable {
    let items: [ComparisonItem]
}

private struct ComparisonItem: Decodable {
    let id: String
    let audioPath: String
    let language: String?
}

private struct ComparisonResult: Encodable {
    let id: String
    let model: String
    let modelReference: String
    let transcript: String
    let elapsedSeconds: Double
    let audioSeconds: Double
    let warmupSeconds: Double
    let stopReason: String
    let audioWasTruncated: Bool
    let generationTokens: Int
    let language: String
    let transcriptMode: String
}
