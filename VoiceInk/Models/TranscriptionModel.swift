import Foundation

// Enum to differentiate between model providers
enum ModelProvider: String, Codable, Hashable, CaseIterable, Sendable {
    case cohereTranscribe = "Cohere Transcribe"
    case openAI = "OpenAI"
    case xAI = "xAI"
}

extension ModelProvider {
    var apiKeyProviderName: String {
        rawValue
    }
}

// A unified protocol for any transcription model
protocol TranscriptionModel: Identifiable, Hashable, Sendable {
    var id: UUID { get }
    var name: String { get }
    var displayName: String { get }
    var description: String { get }
    var provider: ModelProvider { get }

    // Language capabilities
    var isMultilingualModel: Bool { get }
    var supportedLanguages: [String: String] { get }

}

extension TranscriptionModel {
    func hash(into hasher: inout Hasher) {
        hasher.combine(id)
    }

    var language: String {
        isMultilingualModel ? "Multilingual" : "English-only"
    }

    // Cohere is a live-recorder path in the current app and does not accept file imports/retranscription.
    var supportsAudioFileTranscription: Bool {
        provider != .cohereTranscribe
    }
}

struct LocalCohereTranscribeModel: TranscriptionModel {
    let id = UUID()
    let name: String
    let displayName: String
    let size: String
    let description: String
    let provider: ModelProvider = .cohereTranscribe
    let speed: Double
    let accuracy: Double
    let isMultilingualModel: Bool
    let supportedLanguages: [String: String]
}

// A new struct for cloud models
struct CloudModel: TranscriptionModel {
    let id: UUID
    let name: String
    let displayName: String
    let description: String
    let provider: ModelProvider
    let speed: Double
    let accuracy: Double
    let isMultilingualModel: Bool
    let supportedLanguages: [String: String]

    init(id: UUID = UUID(), name: String, displayName: String, description: String, provider: ModelProvider, speed: Double, accuracy: Double, isMultilingual: Bool, supportedLanguages: [String: String]) {
        self.id = id
        self.name = name
        self.displayName = displayName
        self.description = description
        self.provider = provider
        self.speed = speed
        self.accuracy = accuracy
        self.isMultilingualModel = isMultilingual
        self.supportedLanguages = supportedLanguages
    }
}
