import Foundation
import os

enum CohereTranscribeServiceError: LocalizedError {
    case unsupportedModel

    var errorDescription: String? {
        switch self {
        case .unsupportedModel:
            return "Unsupported Cohere Transcribe model."
        }
    }
}

/// The model most recently asked to load. The runtime keeps one model
/// resident and releases the previous one when another loads, so while the
/// requested model is retained nothing else needs releasing.
///
/// A request that fails is forgotten: a failed load leaves the previous model
/// resident, so a later cleanup has to ask the runtime.
final class CohereTranscribeRequestedModel: Sendable {
    private let reference = OSAllocatedUnfairLock<String?>(initialState: nil)

    func whileRequesting<Result>(
        _ modelReference: String,
        _ body: () async throws -> Result
    ) async throws -> Result {
        reference.withLock { $0 = modelReference }
        do {
            return try await body()
        } catch {
            reference.withLock { if $0 == modelReference { $0 = nil } }
            throw error
        }
    }

    /// True when retaining `retainedReference` can't leave another model
    /// resident, so the runtime need not be asked.
    func makesReleaseUnnecessary(retaining retainedReference: String?) -> Bool {
        guard let retainedReference else { return false }
        return reference.withLock { $0 } == retainedReference
    }
}

/// Transcribes recorder PCM with the local Cohere Transcribe 2 models.
final class CohereTranscribeTranscriptionService: PCMBufferTranscriptionService, Sendable {
    private let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "CohereTranscribe")
    private let runtime = CohereTranscribe2Runtime.shared
    private let requestedModel = CohereTranscribeRequestedModel()

    /// Loads `model` and warms it up if it isn't resident yet.
    func prepareModel(for model: LocalCohereTranscribeModel) async throws {
        try await requestedModel.whileRequesting(model.repositoryID) {
            try await runtime.warmupModel(
                modelReference: model.repositoryID,
                language: Self.selectedLanguage(),
                transcriptMode: Self.selectedTranscriptMode()
            )
        }
    }

    /// Releases every loaded model except `retainedModel`. Returns whether a
    /// loaded model was released.
    @discardableResult
    func cleanup(retaining retainedModel: LocalCohereTranscribeModel? = nil) async -> Bool {
        let retainedReference = retainedModel?.repositoryID
        // Called after every dictation with the model in use; skip the actor
        // hop, which would wait behind a model that is still loading.
        if requestedModel.makesReleaseUnnecessary(retaining: retainedReference) {
            return false
        }
        return await runtime.releaseModels(except: retainedReference)
    }

    func transcribe(recordedPCMBuffer: Data, sampleRate: Int, model: any TranscriptionModel) async throws -> String {
        guard let cohereModel = model as? LocalCohereTranscribeModel else {
            throw CohereTranscribeServiceError.unsupportedModel
        }

        let audioSamples = try CohereTranscribeAudio.decodePCM16Mono(recordedPCMBuffer)
        let result = try await requestedModel.whileRequesting(cohereModel.repositoryID) {
            try await runtime.transcribe(
                audioSamples: audioSamples,
                sampleRate: sampleRate,
                modelReference: cohereModel.repositoryID,
                language: Self.selectedLanguage(),
                transcriptMode: Self.selectedTranscriptMode()
            )
        }
        logger.notice(
            "\(cohereModel.displayName, privacy: .public) finished with stop reason \(String(describing: result.stopReason), privacy: .public) after \(result.generatedTokenIDs.count, privacy: .public) tokens"
        )
        if result.stopReason == .maxNewTokens {
            logger.warning("Cohere Transcribe reached the decoder token limit; the end of the dictation may be missing")
        }
        return result.text
    }

    /// The dictation language setting. The runtime detects the language for
    /// `auto` and for anything the model doesn't support.
    static func selectedLanguage(defaults: UserDefaults = .standard) -> String {
        defaults.string(forKey: "SelectedLanguage") ?? CohereTranscribe2PromptBuilder.automaticLanguage
    }

    static func selectedTranscriptMode(
        fillerWordManager: FillerWordManager = .shared
    ) -> CohereTranscribe2TranscriptMode {
        LocalCohereTranscribe2Configuration.transcriptMode(removesFillerWords: fillerWordManager.isEnabled)
    }
}
