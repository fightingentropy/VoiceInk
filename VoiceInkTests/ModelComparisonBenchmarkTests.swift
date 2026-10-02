import Foundation
import Testing
@testable import VoiceInk

/// Opt-in evaluation of the production Cohere runtime on independently labeled audio.
/// The manifest and output paths must be explicitly supplied by the benchmark runner.
@Suite(.serialized, .timeLimit(.minutes(60)))
struct ModelComparisonBenchmarkTests {
    @Test
    func benchmarkCohereBaseline() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let manifestPath = environment["VOICEINK_COMPARISON_MANIFEST"],
              let outputPath = environment["VOICEINK_COMPARISON_OUTPUT"] else { return }

        let manifest = try JSONDecoder().decode(
            ComparisonManifest.self,
            from: Data(contentsOf: URL(fileURLWithPath: manifestPath))
        )
        #expect(!manifest.items.isEmpty)
        guard let first = manifest.items.first else { return }
        let modelReference = environment["VOICEINK_COMPARISON_COHERE_MODEL"]
            ?? LocalCohereTranscribeConfiguration.nativeModelRepository
        let runtime = CohereNativeRuntime.shared
        await runtime.clearPreparedBootstraps()

        let clock = ContinuousClock()
        let warmupStart = clock.now
        _ = try await runtime.warmupModel(modelReference: modelReference, language: "en")
        let warmupAudio = try CohereNativeFeatureExtractor.loadAudioFile(
            URL(fileURLWithPath: first.audioPath), sampleRate: 16_000
        )
        _ = try await runtime.transcribe(
            audioSamples: warmupAudio, sampleRate: 16_000, modelReference: modelReference, language: "en"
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
        for (index, item) in manifest.items.enumerated() {
            let audio = try CohereNativeFeatureExtractor.loadAudioFile(
                URL(fileURLWithPath: item.audioPath), sampleRate: 16_000
            )
            let start = clock.now
            let result = try await runtime.transcribe(
                audioSamples: audio, sampleRate: 16_000, modelReference: modelReference, language: "en"
            )
            let elapsed = seconds(start.duration(to: clock.now))
            #expect(!result.audioWasTruncated, "Benchmark audio must not be silently truncated: \(item.id)")
            let row = ComparisonResult(
                id: item.id, model: "cohere-native-8bit", modelReference: modelReference,
                transcript: result.text, elapsedSeconds: elapsed,
                audioSeconds: Double(audio.count) / 16_000,
                warmupSeconds: warmupSeconds, stopReason: String(describing: result.stopReason),
                audioWasTruncated: result.audioWasTruncated
            )
            try output.write(contentsOf: encoder.encode(row))
            try output.write(contentsOf: Data([10]))
            try output.synchronize()
            print("VOICEINK_COMPARISON_PROGRESS \(index + 1)/\(manifest.items.count) \(item.id) \(elapsed)s")
        }
        await runtime.clearPreparedBootstraps()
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
}
