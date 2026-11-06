import Foundation
import SwiftUI
import os

@MainActor
class TranscriptionServiceRegistry {
    private let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "TranscriptionServiceRegistry")

    private(set) lazy var cloudTranscriptionService = CloudTranscriptionService()
    private(set) lazy var cohereTranscribeTranscriptionService = CohereTranscribeTranscriptionService()

    private func fileService(for model: any TranscriptionModel) throws -> any TranscriptionService {
        switch model.provider {
        case .cohereTranscribe, .claudeCode:
            throw TranscriptionCapabilityError.audioFileInputUnsupported(modelName: model.displayName)
        case .openAI, .xAI, .codex:
            return cloudTranscriptionService
        }
    }

    private func recorderService(for model: any TranscriptionModel) throws -> any RecorderTranscriptionService {
        switch model.provider {
        case .cohereTranscribe:
            return cohereTranscribeTranscriptionService
        case .openAI, .xAI, .codex:
            return cloudTranscriptionService
        case .claudeCode:
            // Claude Code is streaming-only; createSession never asks for this.
            throw TranscriptionCapabilityError.audioFileInputUnsupported(modelName: model.displayName)
        }
    }

    func transcribe(audioURL: URL, model: any TranscriptionModel) async throws -> String {
        guard model.supportsAudioFileTranscription else {
            throw TranscriptionCapabilityError.audioFileInputUnsupported(modelName: model.displayName)
        }
        let service = try fileService(for: model)
        logger.debug("Transcribing with \(model.displayName, privacy: .public) using \(String(describing: type(of: service)), privacy: .public)")
        let text = try await service.transcribe(audioURL: audioURL, model: model)

        return text
    }

    /// Creates a streaming or file-based session depending on the model's capabilities.
    func createSession(for model: any TranscriptionModel, onPartialTranscript: (@Sendable (String) -> Void)? = nil) throws -> TranscriptionSession {
        if supportsStreaming(model: model) {
            let streamingService = StreamingTranscriptionService(
                onPartialTranscript: onPartialTranscript
            )
            let fallbackService = model.supportsAudioFileTranscription ? try fileService(for: model) : nil
            return StreamingTranscriptionSession(
                streamingService: streamingService,
                fallbackService: fallbackService
            )
        } else {
            return FileTranscriptionSession(service: try recorderService(for: model))
        }
    }

    /// Whether the given model supports streaming transcription
    private func supportsStreaming(model: any TranscriptionModel) -> Bool {
        switch model.provider {
        case .xAI:
            return model.name == "xai-stt"
        case .openAI:
            return model.name == "gpt-live-transcribe"
        case .claudeCode:
            return true
        case .cohereTranscribe, .codex:
            return false
        }
    }

    func cleanup() {
        // The registry's callers do not await the actor's cleanup.
        let cohere = cohereTranscribeTranscriptionService
        Task {
            await cohere.cleanup()
        }
    }
}
