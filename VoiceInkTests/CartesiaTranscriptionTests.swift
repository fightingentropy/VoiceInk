import Foundation
import Testing
@testable import VoiceInk

struct CartesiaTranscriptionTests {
    @Test
    func exposesCurrentCartesiaModel() {
        let cartesiaModels = PredefinedModels.models.filter { $0.provider == .cartesia }

        #expect(cartesiaModels.count == 1)
        #expect(cartesiaModels.first?.name == CartesiaStreamingProvider.modelName)
        #expect(cartesiaModels.first?.displayName == "Ink 2 (Cartesia)")
        #expect(cartesiaModels.first?.isMultilingualModel == false)
        #expect(cartesiaModels.first?.supportedLanguages == ["en": "English"])
    }

    @Test
    func realtimeURLUsesInk2PCM16AndPinnedAPIVersion() throws {
        let url = try CartesiaStreamingProvider.makeWebSocketURL(language: "en-GB")
        let components = try #require(URLComponents(url: url, resolvingAgainstBaseURL: false))
        let query = Dictionary(uniqueKeysWithValues: (components.queryItems ?? []).map { ($0.name, $0.value) })

        #expect(components.scheme == "wss")
        #expect(components.host == "api.cartesia.ai")
        #expect(components.path == "/stt/websocket")
        #expect(query["model"] == "ink-2")
        #expect(query["encoding"] == "pcm_s16le")
        #expect(query["sample_rate"] == "16000")
        #expect(query["cartesia_version"] == "2026-08-14")
        #expect(query["language"] == "en")
    }

    @Test
    func transcriptDeltasPreserveProviderWhitespace() {
        var accumulator = CartesiaTranscriptAccumulator()

        #expect(accumulator.ingest(text: "Hello", isFinal: false) == .init(snapshot: "Hello", isFinal: false))
        #expect(accumulator.ingest(text: "Hello", isFinal: true) == .init(snapshot: "Hello", isFinal: true))
        #expect(accumulator.ingest(text: ", world", isFinal: false) == .init(snapshot: "Hello, world", isFinal: false))
        #expect(accumulator.ingest(text: ", world.", isFinal: true) == .init(snapshot: "Hello, world.", isFinal: true))
    }

    @Test
    func batchFallbackUsesInkWhisperMultipartRequest() {
        let boundary = "CartesiaTestBoundary"
        let body = CartesiaTranscriptionService.createRequestBody(
            audioData: Data([0x01, 0x02, 0x03]),
            fileName: "recording.wav",
            language: "en",
            boundary: boundary
        )
        let bodyText = String(decoding: body, as: UTF8.self)

        #expect(bodyText.contains("name=\"model\"\r\n\r\nink-whisper\r\n"))
        #expect(bodyText.contains("name=\"language\"\r\n\r\nen\r\n"))
        #expect(bodyText.contains("filename=\"recording.wav\""))
        #expect(bodyText.contains("Content-Type: audio/wav"))
    }
}
