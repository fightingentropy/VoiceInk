import Foundation
import Testing
@testable import VoiceInk

/// Opt-in end-to-end check of the app's local transcription path with real
/// weights: recorder PCM goes through `CohereTranscribeTranscriptionService`
/// exactly as in a dictation. Runs only when both variables are set:
/// - `VOICEINK_COHERE_SMOKE_MODEL`: a model directory, or a pinned repository
///   that has already been downloaded.
/// - `VOICEINK_COHERE_SMOKE_MANIFEST`: a benchmark manifest with English
///   speech items (`audioPath`, `referenceText`).
///
/// The language and filler-word settings are the test host's, as in the app.
@Suite(.serialized, .timeLimit(.minutes(10)))
struct CohereTranscribe2SmokeTests {
    @Test
    func transcribesSpeechLongDictationAndSilence() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let modelReference = environment["VOICEINK_COHERE_SMOKE_MODEL"],
              let manifestPath = environment["VOICEINK_COHERE_SMOKE_MANIFEST"] else { return }

        let manifest = try JSONDecoder().decode(
            SmokeManifest.self, from: Data(contentsOf: URL(fileURLWithPath: manifestPath))
        )
        let speechItems = manifest.items.filter { !$0.referenceText.isEmpty }
        try #require(speechItems.count >= 4)

        let model = LocalCohereTranscribeModel(
            name: "cohere-transcribe-smoke",
            displayName: "Cohere Transcribe smoke test",
            repositoryID: modelReference,
            size: "",
            description: "",
            speed: 1,
            accuracy: 1,
            workload: .heavy,
            isMultilingualModel: true,
            supportedLanguages: PredefinedModels.cohereTranscribeLanguages
        )
        let service = CohereTranscribeTranscriptionService()
        await service.cleanup()
        try await service.prepareModel(for: model)

        // A short dictation.
        let first = speechItems[0]
        let firstAudio = try TestAudioFileLoader.loadMonoSamples(URL(fileURLWithPath: first.audioPath), sampleRate: 16_000)
        let firstText = try await service.transcribe(
            recordedPCMBuffer: Self.pcm16(firstAudio), sampleRate: 16_000, model: model
        )
        let firstErrorRate = Self.wordErrorRate(reference: first.referenceText, hypothesis: firstText)
        print("COHERE_SMOKE_SHORT \(first.id) wer=\(firstErrorRate) \(firstText)")
        #expect(firstErrorRate <= 0.2)

        // A dictation longer than one 35 s clip, so it is split and rejoined.
        var longAudio: [Float] = []
        var longReference: [String] = []
        for item in speechItems where longAudio.count < 45 * 16_000 {
            longAudio += try TestAudioFileLoader.loadMonoSamples(URL(fileURLWithPath: item.audioPath), sampleRate: 16_000)
            longAudio += [Float](repeating: 0, count: 8_000)
            longReference.append(item.referenceText)
        }
        try #require(longAudio.count > 35 * 16_000)
        let longText = try await service.transcribe(
            recordedPCMBuffer: Self.pcm16(longAudio), sampleRate: 16_000, model: model
        )
        let longErrorRate = Self.wordErrorRate(reference: longReference.joined(separator: " "), hypothesis: longText)
        print("COHERE_SMOKE_LONG seconds=\(longAudio.count / 16_000) wer=\(longErrorRate)")
        #expect(longErrorRate <= 0.2)

        // Silence must not produce text, since VoiceInk would paste it.
        let silenceText = try await service.transcribe(
            recordedPCMBuffer: Self.pcm16([Float](repeating: 0, count: 2 * 16_000)), sampleRate: 16_000, model: model
        )
        print("COHERE_SMOKE_SILENCE \"\(silenceText)\"")
        #expect(silenceText.isEmpty)

        // Retaining the model in use keeps it; a full cleanup releases it.
        #expect(await service.cleanup(retaining: model) == false)
        #expect(await service.cleanup() == true)
    }

    private static func pcm16(_ samples: [Float]) -> Data {
        var data = Data(capacity: samples.count * 2)
        for sample in samples {
            let value = Int16((max(-1, min(1, sample)) * 32_767).rounded())
            withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
        }
        return data
    }

    private static func words(_ text: String) -> [String] {
        text.uppercased()
            .replacingOccurrences(of: "’", with: "'")
            .components(separatedBy: CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "'")).inverted)
            .filter { !$0.isEmpty }
    }

    private static func wordErrorRate(reference: String, hypothesis: String) -> Double {
        let referenceWords = words(reference)
        let hypothesisWords = words(hypothesis)
        guard !referenceWords.isEmpty else { return hypothesisWords.isEmpty ? 0 : 1 }
        var previous = Array(0 ... hypothesisWords.count)
        for (i, referenceWord) in referenceWords.enumerated() {
            var current = [i + 1] + [Int](repeating: 0, count: hypothesisWords.count)
            for (j, hypothesisWord) in hypothesisWords.enumerated() {
                let substitution = previous[j] + (referenceWord == hypothesisWord ? 0 : 1)
                current[j + 1] = min(substitution, previous[j + 1] + 1, current[j] + 1)
            }
            previous = current
        }
        return Double(previous[hypothesisWords.count]) / Double(referenceWords.count)
    }
}

private struct SmokeManifest: Decodable {
    let items: [SmokeItem]
}

private struct SmokeItem: Decodable {
    let id: String
    let audioPath: String
    let referenceText: String
}
