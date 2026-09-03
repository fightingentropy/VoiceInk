import Foundation

actor CartesiaStreamingProvider: StreamingTranscriptionProvider {
    static let modelName = "ink-2"
    static let inputSampleRate = 16_000
    static let inputEncoding = "pcm_s16le"
    static let apiVersion = "2026-08-14"

    private var webSocketTask: URLSessionWebSocketTask?
    private var receiveTask: Task<Void, Never>?
    private var isConnected = false
    private var isAwaitingFinalization = false
    private var transcriptAccumulator = CartesiaTranscriptAccumulator()
    private nonisolated let eventsContinuation: AsyncStream<StreamingTranscriptionEvent>.Continuation

    nonisolated let finalizationMode: StreamingFinalizationMode = .providerSignal
    nonisolated let transcriptionEvents: AsyncStream<StreamingTranscriptionEvent>

    init() {
        (transcriptionEvents, eventsContinuation) = AsyncStream.makeStream(
            of: StreamingTranscriptionEvent.self
        )
    }

    deinit {
        receiveTask?.cancel()
        webSocketTask?.cancel(with: .goingAway, reason: nil)
        eventsContinuation.finish()
    }

    func connect(model: any TranscriptionModel, language: String?) async throws {
        guard model.name == Self.modelName else {
            throw StreamingTranscriptionError.unsupportedProvider(model.name)
        }
        guard let apiKey = APIKeyManager.shared.getAPIKey(forProvider: model.provider.apiKeyProviderName),
              !apiKey.isEmpty else {
            throw StreamingTranscriptionError.missingAPIKey
        }

        receiveTask?.cancel()
        webSocketTask?.cancel(with: .goingAway, reason: nil)
        transcriptAccumulator.reset()
        isAwaitingFinalization = false

        var request = URLRequest(url: try Self.makeWebSocketURL(language: language))
        request.setValue(apiKey, forHTTPHeaderField: "X-API-Key")

        let task = URLSession.shared.webSocketTask(with: request)
        webSocketTask = task
        task.resume()

        do {
            try await waitUntilConnected(on: task)
            isConnected = true
            eventsContinuation.yield(.sessionStarted)
            startReceiveLoop(on: task)
        } catch {
            task.cancel(with: .goingAway, reason: nil)
            webSocketTask = nil
            isConnected = false
            throw mapConnectionError(error)
        }
    }

    func sendAudioChunk(_ data: Data) async throws {
        guard isConnected, let webSocketTask else {
            throw StreamingTranscriptionError.notConnected
        }

        try await webSocketTask.send(.data(data))
    }

    func commit() async throws {
        guard isConnected, let webSocketTask else {
            throw StreamingTranscriptionError.notConnected
        }

        isAwaitingFinalization = true
        do {
            try await webSocketTask.send(.string("finalize"))
        } catch {
            isAwaitingFinalization = false
            throw error
        }
    }

    func disconnect() async {
        isConnected = false
        receiveTask?.cancel()
        receiveTask = nil

        if let webSocketTask {
            try? await webSocketTask.send(.string("close"))
            webSocketTask.cancel(with: .goingAway, reason: nil)
        }
        webSocketTask = nil
        isAwaitingFinalization = false
        transcriptAccumulator.reset()
        eventsContinuation.finish()
    }

    static func makeWebSocketURL(language: String?) throws -> URL {
        var components = URLComponents()
        components.scheme = "wss"
        components.host = "api.cartesia.ai"
        components.path = "/stt/websocket"
        components.queryItems = [
            URLQueryItem(name: "model", value: modelName),
            URLQueryItem(name: "encoding", value: inputEncoding),
            URLQueryItem(name: "sample_rate", value: String(inputSampleRate)),
            URLQueryItem(name: "cartesia_version", value: apiVersion),
            URLQueryItem(name: "language", value: normalizeLanguage(language))
        ]

        guard let url = components.url else {
            throw StreamingTranscriptionError.connectionFailed("Invalid Cartesia streaming URL")
        }
        return url
    }

    // Ink 2 is currently English-only. Keep accepting the app's persisted
    // language value so switching models cannot produce an invalid URL.
    static func normalizeLanguage(_ language: String?) -> String {
        _ = language
        return "en"
    }

    // MARK: - Private

    private func waitUntilConnected(on task: URLSessionWebSocketTask) async throws {
        try await withThrowingTaskGroup(of: Void.self) { group in
            group.addTask {
                try await Self.sendPing(on: task)
            }
            group.addTask {
                try await Task.sleep(nanoseconds: 10_000_000_000)
                throw StreamingTranscriptionError.timeout
            }

            do {
                try await group.next()
                group.cancelAll()
            } catch {
                group.cancelAll()
                throw error
            }
        }
    }

    private nonisolated static func sendPing(on task: URLSessionWebSocketTask) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            task.sendPing { error in
                if let error {
                    continuation.resume(throwing: error)
                } else {
                    continuation.resume()
                }
            }
        }
    }

    private func startReceiveLoop(on task: URLSessionWebSocketTask) {
        receiveTask = Task { [weak self, weak task] in
            guard let self, let task else { return }
            await self.receiveEvents(on: task)
        }
    }

    private func receiveEvents(on task: URLSessionWebSocketTask) async {
        while !Task.isCancelled {
            do {
                let event = try decodeEvent(from: try await task.receive())
                handleEvent(event)
            } catch {
                if !Task.isCancelled, isConnected {
                    eventsContinuation.yield(.error(mapConnectionError(error)))
                }
                break
            }
        }
    }

    private func handleEvent(_ event: EventPayload) {
        switch event.type {
        case "transcript":
            guard let text = event.text else { return }
            let update = transcriptAccumulator.ingest(
                text: text,
                isFinal: event.isFinal == true
            )
            if update.isFinal {
                eventsContinuation.yield(.committedSnapshot(text: update.snapshot))
            } else {
                eventsContinuation.yield(.partialSnapshot(text: update.snapshot))
            }
        case "flush_done":
            if isAwaitingFinalization {
                isAwaitingFinalization = false
                eventsContinuation.yield(.finalized)
            }
        case "done":
            if isAwaitingFinalization {
                isAwaitingFinalization = false
                eventsContinuation.yield(.finalized)
            }
        case "error":
            eventsContinuation.yield(
                .error(StreamingTranscriptionError.serverError(event.message ?? event.title ?? "Cartesia streaming error"))
            )
        default:
            break
        }
    }

    private func decodeEvent(from message: URLSessionWebSocketTask.Message) throws -> EventPayload {
        let data: Data
        switch message {
        case .data(let payload):
            data = payload
        case .string(let string):
            guard let encoded = string.data(using: .utf8) else {
                throw StreamingTranscriptionError.connectionFailed("Invalid Cartesia text frame")
            }
            data = encoded
        @unknown default:
            throw StreamingTranscriptionError.connectionFailed("Unsupported Cartesia WebSocket frame")
        }

        do {
            return try JSONDecoder().decode(EventPayload.self, from: data)
        } catch {
            throw StreamingTranscriptionError.connectionFailed("Invalid Cartesia streaming response")
        }
    }

    private func mapConnectionError(_ error: Error) -> Error {
        if let streamingError = error as? StreamingTranscriptionError {
            return streamingError
        }

        let nsError = error as NSError
        if nsError.domain == NSURLErrorDomain {
            return StreamingTranscriptionError.connectionFailed(nsError.localizedDescription)
        }
        return error
    }

    private struct EventPayload: Decodable {
        let type: String
        let isFinal: Bool?
        let text: String?
        let title: String?
        let message: String?

        private enum CodingKeys: String, CodingKey {
            case type
            case isFinal = "is_final"
            case text
            case title
            case message
        }
    }
}

struct CartesiaTranscriptAccumulator {
    struct Update: Equatable {
        let snapshot: String
        let isFinal: Bool
    }

    private(set) var finalizedText = ""

    mutating func ingest(text: String, isFinal: Bool) -> Update {
        if isFinal {
            finalizedText += text
            return Update(snapshot: finalizedText, isFinal: true)
        }

        return Update(snapshot: finalizedText + text, isFinal: false)
    }

    mutating func reset() {
        finalizedText = ""
    }
}
