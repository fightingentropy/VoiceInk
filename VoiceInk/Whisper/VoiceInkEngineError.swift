import Foundation

enum VoiceInkEngineError: Error, Identifiable {
    case transcriptionFailed

    var id: String { UUID().uuidString }
}

extension VoiceInkEngineError: LocalizedError {
    var errorDescription: String? {
        switch self {
        case .transcriptionFailed:
            return "Failed to transcribe the audio."
        }
    }

    var recoverySuggestion: String? {
        switch self {
        case .transcriptionFailed:
            return "Check the default model and try again. If the problem persists, try a different model."
        }
    }
}
