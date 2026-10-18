import Foundation

/// WebSocket plumbing shared by the OpenAI and xAI streaming providers.
enum StreamingWebSocket {
    private static let handshakeTimeoutNanoseconds: UInt64 = 10_000_000_000

    /// Runs a provider's session handshake, failing with `.timeout` if it does
    /// not complete within 10 seconds.
    static func withHandshakeTimeout(_ handshake: @escaping @Sendable () async throws -> Void) async throws {
        try await withThrowingTaskGroup(of: Void.self) { group in
            group.addTask {
                try await handshake()
            }

            group.addTask {
                try await Task.sleep(nanoseconds: handshakeTimeoutNanoseconds)
                throw StreamingTranscriptionError.timeout
            }

            defer { group.cancelAll() }
            try await group.next()
        }
    }

    /// Decodes a JSON event from a text or binary frame.
    static func decodeEvent<Payload: Decodable>(
        _ type: Payload.Type,
        from message: URLSessionWebSocketTask.Message,
        providerName: String
    ) throws -> Payload {
        let data: Data
        switch message {
        case .data(let payload):
            data = payload
        case .string(let string):
            guard let encoded = string.data(using: .utf8) else {
                throw StreamingTranscriptionError.connectionFailed("Invalid \(providerName) text frame")
            }
            data = encoded
        @unknown default:
            throw StreamingTranscriptionError.connectionFailed("Unsupported \(providerName) WebSocket frame")
        }

        do {
            return try JSONDecoder().decode(Payload.self, from: data)
        } catch {
            throw StreamingTranscriptionError.connectionFailed("Invalid \(providerName) streaming response")
        }
    }

    /// Maps URL-loading failures to a streaming connection error, passing
    /// streaming errors through unchanged.
    static func mapConnectionError(_ error: Error) -> Error {
        if let streamingError = error as? StreamingTranscriptionError {
            return streamingError
        }

        let nsError = error as NSError
        if nsError.domain == NSURLErrorDomain {
            return StreamingTranscriptionError.connectionFailed(nsError.localizedDescription)
        }

        return error
    }
}
