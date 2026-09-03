import Foundation

enum CloudTranscriptionError: Error, LocalizedError {
    case unsupportedProvider
    case missingAPIKey
    case invalidAPIKey
    case audioFileNotFound
    case apiRequestFailed(statusCode: Int, message: String)
    case networkError(Error)
    case noTranscriptionReturned
    case dataEncodingError

    var errorDescription: String? {
        switch self {
        case .unsupportedProvider:
            return "The model provider is not supported by this service."
        case .missingAPIKey:
            return "API key for this service is missing. Please configure it in the settings."
        case .invalidAPIKey:
            return "The provided API key is invalid."
        case .audioFileNotFound:
            return "The audio file to transcribe could not be found."
        case .apiRequestFailed(let statusCode, let message):
            return "The API request failed with status code \(statusCode): \(message)"
        case .networkError(let error):
            return "A network error occurred: \(error.localizedDescription)"
        case .noTranscriptionReturned:
            return "The API returned an empty or invalid response."
        case .dataEncodingError:
            return "Failed to encode the request body."
        }
    }
}

final class CloudTranscriptionService: TranscriptionService, @unchecked Sendable {
    private lazy var openAICompatibleService = OpenAICompatibleTranscriptionService()
    private lazy var openAITranscriptionService = OpenAITranscriptionService()
    private lazy var xAITranscriptionService = XAITranscriptionService()
    private lazy var cartesiaTranscriptionService = CartesiaTranscriptionService()

    init() {}

    func transcribe(audioURL: URL, model: any TranscriptionModel) async throws -> String {
        let audioData = try loadAudioData(from: audioURL)
        let fileName = audioURL.lastPathComponent
        let language = selectedLanguage()

        do {
            switch model.provider {
            case .xAI:
                let apiKey = try requireAPIKey(forProvider: model.provider.apiKeyProviderName)
                return try await xAITranscriptionService.transcribe(
                    audioData: audioData,
                    fileName: fileName,
                    apiKey: apiKey,
                    language: language
                )

            case .openAI:
                let apiKey = try requireAPIKey(forProvider: model.provider.apiKeyProviderName)
                return try await openAITranscriptionService.transcribe(
                    audioData: audioData,
                    fileName: fileName,
                    apiKey: apiKey,
                    prompt: transcriptionPrompt()
                )

            case .cartesia:
                let apiKey = try requireAPIKey(forProvider: model.provider.apiKeyProviderName)
                return try await cartesiaTranscriptionService.transcribe(
                    audioData: audioData,
                    fileName: fileName,
                    apiKey: apiKey,
                    language: language
                )

            case .custom:
                guard let customModel = model as? CustomCloudModel else {
                    throw CloudTranscriptionError.unsupportedProvider
                }
                return try await openAICompatibleService.transcribe(audioURL: audioURL, model: customModel)

            default:
                throw CloudTranscriptionError.unsupportedProvider
            }
        } catch let error as CloudTranscriptionError {
            throw error
        } catch {
            throw CloudTranscriptionError.networkError(error)
        }
    }

    // MARK: - Helpers

    private func loadAudioData(from url: URL) throws -> Data {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw CloudTranscriptionError.audioFileNotFound
        }
        return try Data(contentsOf: url)
    }

    private func requireAPIKey(forProvider provider: String) throws -> String {
        guard let apiKey = APIKeyManager.shared.getAPIKey(forProvider: provider), !apiKey.isEmpty else {
            throw CloudTranscriptionError.missingAPIKey
        }
        return apiKey
    }

    private func selectedLanguage() -> String? {
        let lang = UserDefaults.standard.string(forKey: "SelectedLanguage") ?? "auto"
        return (lang == "auto" || lang.isEmpty) ? nil : lang
    }

    private func transcriptionPrompt() -> String? {
        let prompt = UserDefaults.standard.string(forKey: "TranscriptionPrompt") ?? ""
        return prompt.isEmpty ? nil : prompt
    }

}
