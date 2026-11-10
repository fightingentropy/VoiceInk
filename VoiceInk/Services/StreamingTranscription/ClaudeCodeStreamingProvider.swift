import Foundation

/// Streams dictation to the speech-to-text service behind Claude Code's
/// `/voice` mode, signed in with the user's Claude Code login.
///
/// Protocol (as Claude Code speaks it): raw 16 kHz mono PCM16 in binary frames,
/// `{"type":"KeepAlive"}` every 8 s, and `{"type":"CloseStream"}` to finish.
/// The server answers with `TranscriptText` (the current segment so far),
/// `TranscriptEndpoint` (that segment is final) and `TranscriptError`.
actor ClaudeCodeStreamingProvider: StreamingTranscriptionProvider {
    static let supportedLanguageCodes: Set<String> = [
        "en", "es", "fr", "ja", "de", "pt", "it", "ko", "hi", "id",
        "ru", "pl", "tr", "nl", "uk", "el", "cs", "da", "sv", "no",
    ]

    static let keepAliveMessage = #"{"type":"KeepAlive"}"#
    static let closeStreamMessage = #"{"type":"CloseStream"}"#

    private static let keepAliveIntervalNanoseconds: UInt64 = 8_000_000_000
    /// After CloseStream, finish once the server has been quiet this long…
    private static let defaultFinalizeNoDataNanoseconds: UInt64 = 1_500_000_000
    /// …and never wait longer than this overall.
    private static let defaultFinalizeSafetyNanoseconds: UInt64 = 5_000_000_000

    typealias TokenProvider = @Sendable () async throws -> String

    private let tokenProvider: TokenProvider
    private let finalizeNoDataNanoseconds: UInt64
    private let finalizeSafetyNanoseconds: UInt64
    private var webSocketTask: URLSessionWebSocketTask?
    private var receiveTask: Task<Void, Never>?
    private var keepAliveTask: Task<Void, Never>?
    private var noDataTimer: Task<Void, Never>?
    private var safetyTimer: Task<Void, Never>?
    private var isConnected = false
    private var hasSentCloseStream = false
    private var hasFinalized = false
    private var pendingSegment = ""
    private nonisolated let eventsContinuation: AsyncStream<StreamingTranscriptionEvent>.Continuation

    nonisolated let transcriptionEvents: AsyncStream<StreamingTranscriptionEvent>

    init(
        tokenProvider: @escaping TokenProvider = ClaudeCodeStreamingProvider.signedInAccessToken,
        finalizeNoDataNanoseconds: UInt64 = ClaudeCodeStreamingProvider.defaultFinalizeNoDataNanoseconds,
        finalizeSafetyNanoseconds: UInt64 = ClaudeCodeStreamingProvider.defaultFinalizeSafetyNanoseconds
    ) {
        self.tokenProvider = tokenProvider
        self.finalizeNoDataNanoseconds = finalizeNoDataNanoseconds
        self.finalizeSafetyNanoseconds = finalizeSafetyNanoseconds
        (transcriptionEvents, eventsContinuation) = AsyncStream.makeStream(
            of: StreamingTranscriptionEvent.self
        )
    }

    deinit {
        receiveTask?.cancel()
        keepAliveTask?.cancel()
        noDataTimer?.cancel()
        safetyTimer?.cancel()
        webSocketTask?.cancel(with: .goingAway, reason: nil)
        eventsContinuation.finish()
    }

    func connect(model: any TranscriptionModel, language: String?) async throws {
        let accessToken = try await tokenProvider()

        receiveTask?.cancel()
        keepAliveTask?.cancel()
        webSocketTask?.cancel(with: .goingAway, reason: nil)
        hasSentCloseStream = false
        hasFinalized = false
        pendingSegment = ""

        var request = URLRequest(url: try Self.makeStreamingURL(language: language))
        request.setValue("Bearer \(accessToken)", forHTTPHeaderField: "Authorization")
        request.setValue(Self.userAgent, forHTTPHeaderField: "User-Agent")

        let task = URLSession.shared.webSocketTask(with: request)
        webSocketTask = task
        task.resume()

        do {
            // The service sends nothing until it hears audio, so the first
            // KeepAlive doubles as the handshake: it only completes once the
            // upgrade succeeded, and fails fast on a rejected sign-in.
            try await StreamingWebSocket.withHandshakeTimeout(
                onTimeout: { task.cancel(with: .goingAway, reason: nil) }
            ) {
                try await task.send(.string(Self.keepAliveMessage))
            }
        } catch {
            let statusCode = (task.response as? HTTPURLResponse)?.statusCode
            task.cancel(with: .goingAway, reason: nil)
            webSocketTask = nil
            isConnected = false
            throw Self.connectionError(error, statusCode: statusCode)
        }

        isConnected = true
        eventsContinuation.yield(.sessionStarted)
        startReceiveLoop(on: task)
        startKeepAlive(on: task)
    }

    func sendAudioChunk(_ data: Data) async throws {
        guard isConnected, let webSocketTask else {
            throw StreamingTranscriptionError.notConnected
        }
        guard !hasSentCloseStream else { return }

        try await webSocketTask.send(.data(data))
    }

    func commit() async throws {
        guard isConnected, let webSocketTask else {
            throw StreamingTranscriptionError.notConnected
        }

        markCloseStreamSent()
        try await webSocketTask.send(.string(Self.closeStreamMessage))
        startFinalizeTimers()
    }

    func disconnect() async {
        isConnected = false
        receiveTask?.cancel()
        receiveTask = nil
        keepAliveTask?.cancel()
        keepAliveTask = nil
        noDataTimer?.cancel()
        noDataTimer = nil
        safetyTimer?.cancel()
        safetyTimer = nil
        webSocketTask?.cancel(with: .normalClosure, reason: nil)
        webSocketTask = nil
        eventsContinuation.finish()
    }

    static func signedInAccessToken() async throws -> String {
        try await ClaudeCodeLogin.shared.accessTokenForDictation()
    }

    // MARK: - Request

    static func makeStreamingURL(language: String?) throws -> URL {
        var components = URLComponents()
        components.scheme = "wss"
        components.host = "api.anthropic.com"
        components.path = "/api/ws/speech_to_text/voice_stream"
        components.queryItems = [
            URLQueryItem(name: "encoding", value: "linear16"),
            URLQueryItem(name: "sample_rate", value: "16000"),
            URLQueryItem(name: "channels", value: "1"),
            URLQueryItem(name: "endpointing_ms", value: "300"),
            URLQueryItem(name: "utterance_end_ms", value: "1000"),
            URLQueryItem(name: "language", value: languageCode(for: language)),
            URLQueryItem(name: "use_conversation_engine", value: "true"),
        ]

        guard let url = components.url else {
            throw StreamingTranscriptionError.connectionFailed("Invalid Claude Code voice URL")
        }
        return url
    }

    /// Claude Code dictation takes a fixed set of languages and uses English
    /// for everything else, including auto-detect.
    static func languageCode(for language: String?) -> String {
        guard let language = language?.lowercased(), !language.isEmpty, language != "auto" else {
            return "en"
        }
        let baseCode = language.split(separator: "-").first.map(String.init) ?? language
        return supportedLanguageCodes.contains(baseCode) ? baseCode : "en"
    }

    static func connectionError(_ error: Error, statusCode: Int?) -> Error {
        switch statusCode {
        case 401:
            return HarnessCredentialError.claudeCodeLoginExpired
        case .some(let code) where code >= 400:
            return StreamingTranscriptionError.connectionFailed("Claude Code voice refused the connection (HTTP \(code))")
        default:
            return StreamingWebSocket.mapConnectionError(error)
        }
    }

    private static var userAgent: String {
        let version = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "dev"
        return "VoiceInk/\(version)"
    }

    // MARK: - Events

    private func startReceiveLoop(on task: URLSessionWebSocketTask) {
        receiveTask = Task { [weak self, weak task] in
            guard let self, let task else { return }
            await self.receiveEvents(on: task)
        }
    }

    private func startKeepAlive(on task: URLSessionWebSocketTask) {
        keepAliveTask = Task { [weak task] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: Self.keepAliveIntervalNanoseconds)
                guard !Task.isCancelled, let task else { return }
                try? await task.send(.string(Self.keepAliveMessage))
            }
        }
    }

    private func receiveEvents(on task: URLSessionWebSocketTask) async {
        while !Task.isCancelled {
            do {
                let message = try await task.receive()
                guard let event = try? StreamingWebSocket.decodeEvent(
                    EventPayload.self,
                    from: message,
                    providerName: "Claude Code"
                ) else { continue }
                handle(event)
            } catch {
                guard !Task.isCancelled else { return }
                if hasSentCloseStream {
                    // The service closes the socket once it has flushed the
                    // final segment.
                    finalize()
                } else {
                    promotePendingSegment()
                    eventsContinuation.yield(.error(StreamingWebSocket.mapConnectionError(error)))
                }
                return
            }
        }
    }

    func handle(_ event: EventPayload) {
        switch event.type {
        case "TranscriptText", "TranscriptInterim":
            guard let text = event.data,
                  !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
            pendingSegment = text
            eventsContinuation.yield(.partial(text: text))
            if hasSentCloseStream, !hasFinalized {
                // Still talking: restart the quiet period instead of ending it.
                startNoDataTimer()
            }
        case "TranscriptEndpoint":
            promotePendingSegment()
            if hasSentCloseStream {
                finalize()
            }
        case "TranscriptError", "error":
            let message = event.description ?? event.message ?? event.errorCode ?? "Claude Code voice error"
            promotePendingSegment()
            if hasSentCloseStream {
                finalize()
            } else {
                eventsContinuation.yield(.error(StreamingTranscriptionError.serverError(message)))
            }
        default:
            break
        }
    }

    private func promotePendingSegment() {
        guard !pendingSegment.isEmpty else { return }
        eventsContinuation.yield(.committed(text: pendingSegment))
        pendingSegment = ""
    }

    func markCloseStreamSent() {
        hasSentCloseStream = true
        keepAliveTask?.cancel()
        keepAliveTask = nil
    }

    private func startNoDataTimer() {
        noDataTimer?.cancel()
        let quietPeriod = finalizeNoDataNanoseconds
        noDataTimer = Task { [weak self] in
            try? await Task.sleep(nanoseconds: quietPeriod)
            guard !Task.isCancelled else { return }
            await self?.finalize()
        }
    }

    func startFinalizeTimers() {
        startNoDataTimer()
        safetyTimer?.cancel()
        let safetyPeriod = finalizeSafetyNanoseconds
        safetyTimer = Task { [weak self] in
            try? await Task.sleep(nanoseconds: safetyPeriod)
            guard !Task.isCancelled else { return }
            await self?.finalize()
        }
    }

    private func finalize() {
        guard hasSentCloseStream, !hasFinalized else { return }
        hasFinalized = true
        noDataTimer?.cancel()
        noDataTimer = nil
        safetyTimer?.cancel()
        safetyTimer = nil
        promotePendingSegment()
        eventsContinuation.yield(.finalized)
    }

    struct EventPayload: Decodable {
        let type: String
        let data: String?
        let description: String?
        let message: String?
        let errorCode: String?

        enum CodingKeys: String, CodingKey {
            case type
            case data
            case description
            case message
            case errorCode = "error_code"
        }

        init(type: String, data: String? = nil, description: String? = nil, message: String? = nil, errorCode: String? = nil) {
            self.type = type
            self.data = data
            self.description = description
            self.message = message
            self.errorCode = errorCode
        }

        // Only `type` is guaranteed; other fields are read when they are strings
        // so an unexpected shape never drops the whole event.
        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            type = try container.decode(String.self, forKey: .type)
            data = try? container.decode(String.self, forKey: .data)
            description = try? container.decode(String.self, forKey: .description)
            message = try? container.decode(String.self, forKey: .message)
            errorCode = try? container.decode(String.self, forKey: .errorCode)
        }
    }
}
