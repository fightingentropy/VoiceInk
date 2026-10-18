import Foundation
import os

final class OpenAITranscriptionService: @unchecked Sendable {
    static let fallbackModel = "gpt-transcribe"

    private let endpoint = URL(string: "https://api.openai.com/v1/audio/transcriptions")!
    private let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "OpenAITranscriptionService")

    func transcribe(
        audioData: Data,
        fileName: String,
        apiKey: String,
        prompt: String?
    ) async throws -> String {
        try await MultipartTranscriptionUpload.transcribe(
            endpoint: endpoint,
            apiKey: apiKey,
            fields: Self.formFields(prompt: prompt),
            audioData: audioData,
            fileName: fileName,
            providerName: "OpenAI",
            logger: logger
        )
    }

    static func createRequestBody(
        audioData: Data,
        fileName: String,
        prompt: String?,
        boundary: String
    ) -> Data {
        MultipartTranscriptionUpload.requestBody(
            fields: formFields(prompt: prompt),
            audioData: audioData,
            fileName: fileName,
            boundary: boundary
        )
    }

    private static func formFields(prompt: String?) -> [MultipartTranscriptionUpload.FormField] {
        var fields: [MultipartTranscriptionUpload.FormField] = [
            ("model", fallbackModel),
            ("response_format", "json")
        ]
        if let prompt, !prompt.isEmpty {
            fields.append(("prompt", prompt))
        }
        return fields
    }
}
