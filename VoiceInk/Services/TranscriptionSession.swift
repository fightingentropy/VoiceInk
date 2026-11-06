import Foundation
import os

/// Encapsulates a single recording-to-transcription lifecycle (streaming or file-based).
@MainActor
protocol TranscriptionSession: AnyObject {
    /// Whether `transcribe(audioURL:)` may read the recorded WAV. When false the
    /// recorder skips writing it and the session works from streamed PCM alone.
    var needsRecordedAudioFile: Bool { get }

    /// Prepares the session. Returns an audio chunk callback for streaming, or nil for file-based.
    func prepare(model: any TranscriptionModel) async throws -> (@Sendable (Data) -> Void)?

    /// Called after recording stops. Returns the final transcribed text.
    func transcribe(audioURL: URL) async throws -> String

    /// Cancel the session and clean up resources.
    func cancel()
}

// MARK: - File-Based Session

/// File-based session: records to file, uploads after stop.
@MainActor
final class FileTranscriptionSession: TranscriptionSession {
    private static let recorderChunkSampleRate = 16_000

    private let service: any RecorderTranscriptionService
    private var model: (any TranscriptionModel)?
    private let pcmAccumulator = RecordedPCMAccumulator()
    private var isCancelled = false
    private var transcriptionTask: Task<String, Error>?

    init(service: any RecorderTranscriptionService) {
        self.service = service
    }

    var needsRecordedAudioFile: Bool {
        !(service is PCMBufferTranscriptionService)
    }

    func prepare(model: any TranscriptionModel) async throws -> (@Sendable (Data) -> Void)? {
        self.model = model
        isCancelled = false
        pcmAccumulator.reset()

        guard service is PCMBufferTranscriptionService else {
            return nil
        }

        return { [pcmAccumulator] data in
            pcmAccumulator.append(data)
        }
    }

    func transcribe(audioURL: URL) async throws -> String {
        guard !isCancelled else {
            throw CancellationError()
        }
        guard let model = model else {
            throw VoiceInkEngineError.transcriptionFailed
        }

        if let optimizedService = service as? PCMBufferTranscriptionService {
            let recordedPCMBuffer = pcmAccumulator.drain()
            guard !recordedPCMBuffer.isEmpty else {
                throw VoiceInkEngineError.transcriptionFailed
            }

            let task = Task {
                try await optimizedService.transcribe(
                    recordedPCMBuffer: recordedPCMBuffer,
                    sampleRate: Self.recorderChunkSampleRate,
                    model: model
                )
            }
            transcriptionTask = task
            defer { transcriptionTask = nil }
            let text = try await task.value
            guard !isCancelled else { throw CancellationError() }
            return text
        }

        guard let fileService = service as? TranscriptionService else {
            throw VoiceInkEngineError.transcriptionFailed
        }

        let task = Task {
            try await fileService.transcribe(audioURL: audioURL, model: model)
        }
        transcriptionTask = task
        defer { transcriptionTask = nil }
        let text = try await task.value
        guard !isCancelled else { throw CancellationError() }
        return text
    }

    func cancel() {
        isCancelled = true
        transcriptionTask?.cancel()
        transcriptionTask = nil
        pcmAccumulator.reset()
    }
}

// MARK: - Streaming Session

/// Streaming session with automatic fallback to file-based transcription when available.
@MainActor
final class StreamingTranscriptionSession: TranscriptionSession {
    private let streamingService: StreamingTranscriptionService
    private let fallbackService: (any TranscriptionService)?
    private var model: (any TranscriptionModel)?
    private var streamingFailed = false
    private var streamingError: Error?
    private var isCancelled = false
    private var fallbackTask: Task<String, Error>?
    private let reportStartupFailure: @MainActor (String) -> Void
    private let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "StreamingTranscriptionSession")

    init(
        streamingService: StreamingTranscriptionService,
        fallbackService: (any TranscriptionService)?,
        reportStartupFailure: @escaping @MainActor (String) -> Void = { message in
            NotificationManager.shared.showNotification(title: message, type: .error, duration: 5)
        }
    ) {
        self.streamingService = streamingService
        self.fallbackService = fallbackService
        self.reportStartupFailure = reportStartupFailure
    }

    var needsRecordedAudioFile: Bool {
        fallbackService != nil
    }

    func prepare(model: any TranscriptionModel) async throws -> (@Sendable (Data) -> Void)? {
        self.model = model
        isCancelled = false
        streamingError = nil
        do {
            try await streamingService.startStreaming(model: model)
            logger.notice("Streaming connected for \(model.displayName, privacy: .public)")
        } catch {
            logger.error("❌ Failed to start streaming, will fall back to batch: \(error.localizedDescription, privacy: .public)")
            streamingFailed = true
            streamingError = error
            // Without a batch fallback this dictation cannot succeed, so say
            // why now rather than after the user has finished speaking.
            if fallbackService == nil, !isCancelled, !(error is CancellationError) {
                reportStartupFailure(Self.message(for: error))
            }
            return nil
        }

        let service = streamingService
        return { [weak service] data in
            service?.sendAudioChunk(data)
        }
    }

    func transcribe(audioURL: URL) async throws -> String {
        guard !isCancelled else {
            throw CancellationError()
        }
        guard let model = model else {
            throw VoiceInkEngineError.transcriptionFailed
        }

        if !streamingFailed {
            do {
                let text = try await streamingService.stopAndGetFinalText()
                logger.notice("Streaming transcript received")
                return text
            } catch {
                if isCancelled || error is CancellationError {
                    throw CancellationError()
                }
                logger.error("❌ Streaming failed, falling back to batch: \(error.localizedDescription, privacy: .public)")
                streamingError = error
                streamingService.cancel()
            }
        } else {
            streamingService.cancel()
        }

        guard !isCancelled else {
            throw CancellationError()
        }
        guard let fallbackService else {
            if let streamingError {
                throw StreamingTranscriptionSessionError.liveTranscriptionFailed(
                    modelName: model.displayName,
                    reason: Self.message(for: streamingError)
                )
            }
            throw StreamingTranscriptionSessionError.batchFallbackUnavailable(modelName: model.displayName)
        }
        logger.notice("Using file-based fallback for \(model.displayName, privacy: .public)")
        let task = Task {
            try await fallbackService.transcribe(audioURL: audioURL, model: model)
        }
        fallbackTask = task
        defer { fallbackTask = nil }
        let text = try await task.value
        guard !isCancelled else { throw CancellationError() }
        return text
    }

    func cancel() {
        isCancelled = true
        fallbackTask?.cancel()
        fallbackTask = nil
        streamingService.cancel()
    }

    private static func message(for error: Error) -> String {
        (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
    }
}

enum StreamingTranscriptionSessionError: LocalizedError {
    case batchFallbackUnavailable(modelName: String)
    case liveTranscriptionFailed(modelName: String, reason: String)

    var errorDescription: String? {
        switch self {
        case let .batchFallbackUnavailable(modelName):
            return "\(modelName) is streaming-only. If live transcription startup fails, there is no batch fallback available for this model."
        case let .liveTranscriptionFailed(modelName, reason):
            return "\(modelName) live transcription failed: \(reason)"
        }
    }
}

private final class RecordedPCMAccumulator: @unchecked Sendable {
    private let lock = NSLock()
    private var buffer = Data()

    func append(_ data: Data) {
        lock.lock()
        buffer.append(data)
        lock.unlock()
    }

    func drain() -> Data {
        lock.lock()
        defer { lock.unlock() }
        let drained = buffer
        buffer.removeAll(keepingCapacity: false)
        return drained
    }

    func reset() {
        lock.lock()
        buffer.removeAll(keepingCapacity: false)
        lock.unlock()
    }
}
