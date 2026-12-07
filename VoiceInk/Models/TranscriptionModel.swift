import Foundation

// Enum to differentiate between model providers
enum ModelProvider: String, Codable, Hashable, CaseIterable, Sendable {
    case cohereTranscribe = "Cohere Transcribe"
    case openAI = "OpenAI"
    case xAI = "xAI"
    case claudeCode = "Claude Code"
    case codex = "Codex"
}

extension ModelProvider {
    var apiKeyProviderName: String {
        rawValue
    }

    /// Providers that sign in with a coding harness's saved login instead of
    /// an API key stored in VoiceInk.
    var usesHarnessLogin: Bool {
        self == .claudeCode || self == .codex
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

    // Cohere and Claude Code are live-recorder paths and do not accept file imports/retranscription.
    var supportsAudioFileTranscription: Bool {
        provider != .cohereTranscribe && provider != .claudeCode
    }
}

/// A Cohere Transcribe 2 checkpoint that runs on the Mac.
struct LocalCohereTranscribeModel: TranscriptionModel {
    let id = UUID()
    let name: String
    let displayName: String
    /// The pinned Hugging Face repository the weights download from.
    let repositoryID: String
    let size: String
    let description: String
    let provider: ModelProvider = .cohereTranscribe
    let speed: Double
    let accuracy: Double
    /// How hard the model works the Mac, for the thermal advisory and idle unload.
    let workload: SystemResourceGuard.Workload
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
