import Foundation
import Testing
@testable import VoiceInk

@MainActor
struct HarnessTranscriptionTests {
    // MARK: - Claude Code sign-in

    @Test
    func parsesClaudeCodeKeychainCredentials() throws {
        let json = #"{"claudeAiOauth":{"accessToken":"sk-ant-oat01-test","refreshToken":"r","expiresAt":1800000000000,"scopes":["user:inference"]}}"#
        let credentials = try #require(ClaudeCodeCredentials.parse(Data(json.utf8)))

        #expect(credentials.accessToken == "sk-ant-oat01-test")
        #expect(credentials.expiresAt == Date(timeIntervalSince1970: 1_800_000_000))
    }

    @Test
    func aHungKeychainReadIsCutOffInsteadOfBlockingForever() async {
        let started = Date()
        let output = await ClaudeCodeLogin.runCapturingOutput(
            executable: "/bin/sleep",
            arguments: ["30"],
            timeout: 0.3
        )

        #expect(output == nil)
        #expect(Date().timeIntervalSince(started) < 10)
    }

    @Test
    func aFinishedKeychainReadReturnsItsOutput() async {
        let output = await ClaudeCodeLogin.runCapturingOutput(
            executable: "/bin/echo",
            arguments: ["signed-in"],
            timeout: 5
        )

        #expect(output.map { String(decoding: $0, as: UTF8.self) } == "signed-in\n")
    }

    @Test(arguments: [
        #"{}"#,
        #"{"claudeAiOauth":{}}"#,
        #"{"claudeAiOauth":{"accessToken":""}}"#,
        // What Claude Code leaves when its sign-in has ended: signed out, not expired.
        #"{"claudeAiOauth":{"accessToken":"","refreshToken":"","expiresAt":0,"refreshTokenExpiresAt":1796597843234}}"#,
        #"not json"#,
    ])
    func rejectsClaudeCodeCredentialsWithoutAToken(_ json: String) {
        #expect(ClaudeCodeCredentials.parse(Data(json.utf8)) == nil)
    }

    @Test
    func claudeCodeKeychainReadNamesTheAccountLikeClaudeCode() {
        // Without -a, `security` can return a stale item another Claude Code left.
        #expect(ClaudeCodeLogin.keychainReadArguments(account: "someone") ==
            ["find-generic-password", "-a", "someone", "-s", "Claude Code-credentials", "-w"])
    }

    @Test
    func claudeCodeTokenIsUnusableShortlyBeforeExpiry() {
        let now = Date(timeIntervalSince1970: 1_000_000)
        let fresh = ClaudeCodeCredentials(accessToken: "t", expiresAt: now.addingTimeInterval(3600))
        let nearlyExpired = ClaudeCodeCredentials(accessToken: "t", expiresAt: now.addingTimeInterval(30))
        let expired = ClaudeCodeCredentials(accessToken: "t", expiresAt: now.addingTimeInterval(-1))

        #expect(fresh.isUsable(at: now))
        #expect(!nearlyExpired.isUsable(at: now))
        #expect(!expired.isUsable(at: now))
    }

    // MARK: - Codex sign-in

    @Test
    func parsesCodexChatGPTSignIn() throws {
        let token = makeJWT(["exp": 1_900_000_000, "https://api.openai.com/auth": ["chatgpt_account_id": "from-jwt"]])
        let json = """
        {"auth_mode":"chatgpt","OPENAI_API_KEY":null,"tokens":{"id_token":"i","access_token":"\(token)","refresh_token":"r","account_id":"acct-1"},"last_refresh":"2026-11-02T19:01:29Z"}
        """
        let credentials = try CodexCredentials.parse(Data(json.utf8))

        #expect(credentials.accessToken == token)
        #expect(credentials.accountID == "acct-1")
        #expect(credentials.expiresAt == Date(timeIntervalSince1970: 1_900_000_000))
    }

    @Test
    func codexAccountIDFallsBackToTheTokenClaim() throws {
        let token = makeJWT(["exp": 1_900_000_000, "https://api.openai.com/auth": ["chatgpt_account_id": "from-jwt"]])
        let json = #"{"auth_mode":"chatgpt","tokens":{"access_token":"\#(token)"}}"#

        #expect(try CodexCredentials.parse(Data(json.utf8)).accountID == "from-jwt")
    }

    @Test
    func codexAPIKeySignInIsReportedAsSuch() {
        let json = #"{"auth_mode":"apikey","OPENAI_API_KEY":"sk-test","tokens":null}"#

        #expect(throws: HarnessCredentialError.codexUsesAPIKey) {
            try CodexCredentials.parse(Data(json.utf8))
        }
    }

    @Test
    func codexTokenPastItsExpiryIsUnusable() throws {
        let token = makeJWT(["exp": 1_000, "https://api.openai.com/auth": ["chatgpt_account_id": "a"]])
        let credentials = try CodexCredentials.parse(Data(#"{"tokens":{"access_token":"\#(token)"}}"#.utf8))

        #expect(!credentials.isUsable(at: Date(timeIntervalSince1970: 2_000)))
    }

    @Test
    func codexUploadSendsAccountHeaderAndOnlyAnExplicitLanguage() {
        let login = CodexCredentials(accessToken: "t", accountID: "acct-1", expiresAt: nil)

        #expect(CodexTranscriptionService.headers(for: login) == ["ChatGPT-Account-Id": "acct-1"])
        #expect(CodexTranscriptionService.formFields(language: nil).isEmpty)
        #expect(CodexTranscriptionService.formFields(language: "auto").isEmpty)
        #expect(CodexTranscriptionService.formFields(language: "de").map(\.value) == ["de"])
    }

    // MARK: - Claude Code voice stream

    @Test
    func claudeCodeStreamMatchesClaudeCodesVoiceRequest() throws {
        let url = try ClaudeCodeStreamingProvider.makeStreamingURL(language: "de")
        let components = try #require(URLComponents(url: url, resolvingAgainstBaseURL: false))
        let query = Dictionary(uniqueKeysWithValues: (components.queryItems ?? []).map { ($0.name, $0.value ?? "") })

        #expect(components.scheme == "wss")
        #expect(components.host == "api.anthropic.com")
        #expect(components.path == "/api/ws/speech_to_text/voice_stream")
        #expect(query["encoding"] == "linear16")
        #expect(query["sample_rate"] == "16000")
        #expect(query["channels"] == "1")
        #expect(query["language"] == "de")
    }

    @Test(arguments: [
        ("auto", "en"),
        ("", "en"),
        ("pt-BR", "pt"),
        ("JA", "ja"),
        ("fi", "en"),
        ("nn", "en"),
    ])
    func claudeCodeLanguageFallsBackToEnglish(_ language: String, _ expected: String) {
        #expect(ClaudeCodeStreamingProvider.languageCode(for: language) == expected)
    }

    @Test
    func rejectedClaudeCodeSignInBecomesALoginError() {
        let error = ClaudeCodeStreamingProvider.connectionError(URLError(.badServerResponse), statusCode: 401)
        #expect(error as? HarnessCredentialError == .claudeCodeLoginExpired)
    }

    @Test
    func claudeCodeSegmentsArePartialUntilTheirEndpoint() async {
        let provider = ClaudeCodeStreamingProvider(tokenProvider: { "unused" })
        var events = provider.transcriptionEvents.makeAsyncIterator()

        await provider.handle(.init(type: "TranscriptText", data: "Hello"))
        await provider.handle(.init(type: "TranscriptText", data: "Hello there"))
        await provider.handle(.init(type: "TranscriptEndpoint"))
        // An endpoint with nothing pending must not commit an empty segment.
        await provider.handle(.init(type: "TranscriptEndpoint"))
        await provider.handle(.init(type: "TranscriptError", description: "boom"))
        await provider.disconnect()

        var received: [String] = []
        while let event = await events.next() {
            switch event {
            case .partial(let text): received.append("partial:\(text)")
            case .committed(let text): received.append("committed:\(text)")
            case .error(let error): received.append("error:\(error.localizedDescription)")
            default: received.append("other")
            }
        }

        #expect(received == [
            "partial:Hello",
            "partial:Hello there",
            "committed:Hello there",
            "error:Streaming server error: boom",
        ])
    }

    @Test
    func claudeCodeFinalizesAfterTheServerGoesQuietEvenWhenALatePartialArrives() async throws {
        let provider = ClaudeCodeStreamingProvider(
            tokenProvider: { "unused" },
            finalizeNoDataNanoseconds: 200_000_000,
            finalizeSafetyNanoseconds: 3_000_000_000
        )
        var events = provider.transcriptionEvents.makeAsyncIterator()

        await provider.markCloseStreamSent()
        await provider.startFinalizeTimers()
        try await Task.sleep(nanoseconds: 100_000_000)
        await provider.handle(.init(type: "TranscriptText", data: "late words"))

        // The quiet period restarts at the partial, so finalization follows
        // well before the safety timer (3 s) would end the wait.
        let started = Date()
        var sawFinalized = false
        while let event = await events.next() {
            if case .finalized = event {
                sawFinalized = true
                break
            }
        }

        #expect(sawFinalized)
        #expect(Date().timeIntervalSince(started) < 1.5)
        await provider.disconnect()
    }

    @Test
    func claudeCodeStartupFailureIsReportedImmediatelyAndOnStop() async throws {
        let model = try #require(PredefinedModels.models.first { $0.provider == .claudeCode })
        let streamingService = StreamingTranscriptionService(providerFactory: { _ in
            ClaudeCodeStreamingProvider(tokenProvider: { throw HarnessCredentialError.claudeCodeNotSignedIn })
        })
        let reported = ReportedMessages()
        let session = StreamingTranscriptionSession(
            streamingService: streamingService,
            fallbackService: nil,
            reportStartupFailure: { reported.messages.append($0) }
        )

        let callback = try await session.prepare(model: model)
        #expect(callback == nil)
        #expect(reported.messages == [HarnessCredentialError.claudeCodeNotSignedIn.errorDescription!])

        do {
            _ = try await session.transcribe(audioURL: URL(fileURLWithPath: "/dev/null"))
            Issue.record("Expected the dictation to fail")
        } catch let error as StreamingTranscriptionSessionError {
            #expect(error.localizedDescription.contains("isn't signed in"))
        }
    }

    // MARK: - Catalog and routing

    @Test
    func harnessModelsNeedTheirSignInNotAnAPIKey() {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let manager = TranscriptionModelManager(
            userDefaults: defaults,
            hasAPIKey: { _ in false },
            hasHarnessLogin: { $0 == .codex },
            isLocalModelDownloaded: { _ in false }
        )

        #expect(manager.usableModels.map(\.name) == ["codex-dictation"])
    }

    @Test
    func onlyCodexAcceptsAudioFiles() throws {
        let claudeCode = try #require(PredefinedModels.models.first { $0.provider == .claudeCode })
        let codex = try #require(PredefinedModels.models.first { $0.provider == .codex })

        #expect(!claudeCode.supportsAudioFileTranscription)
        #expect(codex.supportsAudioFileTranscription)
        #expect(ModelProvider.claudeCode.usesHarnessLogin)
        #expect(ModelProvider.codex.usesHarnessLogin)
        #expect(!ModelProvider.openAI.usesHarnessLogin)
    }

    // MARK: - Helpers

    @MainActor
    private final class ReportedMessages {
        var messages: [String] = []
    }

    private func makeJWT(_ claims: [String: Any]) -> String {
        func encode(_ object: Any) -> String {
            let data = try! JSONSerialization.data(withJSONObject: object)
            return data.base64EncodedString()
                .replacingOccurrences(of: "+", with: "-")
                .replacingOccurrences(of: "/", with: "_")
                .replacingOccurrences(of: "=", with: "")
        }
        return "\(encode(["alg": "none"])).\(encode(claims)).sig"
    }

    private func makeIsolatedDefaults() -> (UserDefaults, String) {
        let suiteName = "HarnessTranscriptionTests.\(UUID().uuidString)"
        return (UserDefaults(suiteName: suiteName)!, suiteName)
    }
}
