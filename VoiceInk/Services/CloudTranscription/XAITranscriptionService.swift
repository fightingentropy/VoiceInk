import Foundation
import os

final class XAITranscriptionService: @unchecked Sendable {
    private let endpoint = URL(string: "https://api.x.ai/v1/stt")!
    private let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "XAITranscriptionService")

    func transcribe(
        audioData: Data,
        fileName: String,
        apiKey: String,
        language: String?
    ) async throws -> String {
        try await MultipartTranscriptionUpload.transcribe(
            endpoint: endpoint,
            apiKey: apiKey,
            fields: [
                ("format", "true"),
                ("language", normalizeLanguage(language))
            ],
            audioData: audioData,
            fileName: fileName,
            providerName: "xAI",
            logger: logger
        )
    }

    private func normalizeLanguage(_ language: String?) -> String {
        guard let language,
              !language.isEmpty,
              language != "auto" else {
            return "en"
        }

        return language.split(separator: "-").first.map(String.init) ?? "en"
    }
}
