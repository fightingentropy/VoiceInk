import Foundation

/// Events emitted by a streaming transcription provider
enum StreamingTranscriptionEvent {
    case sessionStarted
    /// Text for the provider's current segment only.
    case partial(text: String)
    /// A finalized segment that follows any previously committed segments.
    case committed(text: String)
    /// A finalized snapshot containing the complete transcript so far.
    case committedSnapshot(text: String)
    /// The provider has definitively finished emitting transcript segments for
    /// the most recent manual audio commit.
    case finalized
    case error(Error)
}

/// Errors specific to streaming transcription
enum StreamingTranscriptionError: LocalizedError {
    case missingAPIKey
    case connectionFailed(String)
    case timeout
    case serverError(String)
    case notConnected
    case audioBufferOverflow
    case unsupportedProvider(String)

    var errorDescription: String? {
        switch self {
        case .missingAPIKey:
            return "API key not configured for streaming transcription"
        case .connectionFailed(let message):
            return "Streaming connection failed: \(message)"
        case .timeout:
            return "Streaming transcription timed out waiting for final result"
        case .serverError(let message):
            return "Streaming server error: \(message)"
        case .notConnected:
            return "Not connected to streaming transcription service"
        case .audioBufferOverflow:
            return "Streaming audio could not be delivered without dropping buffered samples"
        case .unsupportedProvider(let provider):
            return "Streaming is not supported for provider: \(provider)"
        }
    }
}

/// Protocol for streaming transcription providers. After `commit()`, a provider
/// emits `.finalized` once every transcript segment for the commit has arrived.
protocol StreamingTranscriptionProvider: AnyObject, Sendable {
    /// Connect to the streaming transcription endpoint
    func connect(model: any TranscriptionModel, language: String?) async throws

    /// Send a chunk of raw PCM audio data (16-bit, 16kHz, mono, little-endian)
    func sendAudioChunk(_ data: Data) async throws

    /// Commit the current audio buffer to finalize transcription
    func commit() async throws

    /// Disconnect from the streaming endpoint
    func disconnect() async

    /// Stream of transcription events from the provider
    var transcriptionEvents: AsyncStream<StreamingTranscriptionEvent> { get }
}
