import Foundation
import os

/// Transcribes a finished recording with the ChatGPT dictation service the
/// Codex app uses, signed in with the user's Codex (ChatGPT) login.
final class CodexTranscriptionService: @unchecked Sendable {
    static let endpoint = URL(string: "https://chatgpt.com/backend-api/transcribe")!

    private let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "CodexTranscriptionService")
    private let credentials: @Sendable () throws -> CodexCredentials

    init(credentials: @escaping @Sendable () throws -> CodexCredentials = { try CodexLogin.credentialsForDictation() }) {
        self.credentials = credentials
    }

    func transcribe(audioData: Data, fileName: String, language: String?) async throws -> String {
        let login = try credentials()

        do {
            return try await MultipartTranscriptionUpload.transcribe(
                endpoint: Self.endpoint,
                apiKey: login.accessToken,
                fields: Self.formFields(language: language),
                audioData: audioData,
                fileName: fileName,
                providerName: "Codex",
                logger: logger,
                additionalHeaders: Self.headers(for: login)
            )
        } catch CloudTranscriptionError.invalidAPIKey {
            throw HarnessCredentialError.codexLoginExpired
        }
    }

    static func headers(for login: CodexCredentials) -> [String: String] {
        ["ChatGPT-Account-Id": login.accountID]
    }

    static func formFields(language: String?) -> [MultipartTranscriptionUpload.FormField] {
        guard let language, !language.isEmpty, language != "auto" else { return [] }
        return [("language", language)]
    }
}
