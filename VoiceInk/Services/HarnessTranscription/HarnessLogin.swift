import AppKit
import Foundation
import os

// VoiceInk can dictate through the speech-to-text service of a coding harness
// the user is already signed in to (Claude Code or Codex), reusing that
// harness's own saved sign-in. VoiceInk only ever reads those sign-ins: it never
// renews or rewrites them itself, because both harnesses rotate refresh tokens
// under their own cross-process locks and a racing writer could sign the user
// out. When Claude Code's short-lived token runs out, VoiceInk asks Claude Code
// to renew it through its own code path.

enum HarnessCredentialError: LocalizedError, Equatable {
    case claudeCodeNotSignedIn
    case claudeCodeLoginExpired
    case claudeCodeRenewingLogin
    case codexNotSignedIn
    case codexUsesAPIKey
    case codexLoginExpired

    var errorDescription: String? {
        switch self {
        case .claudeCodeNotSignedIn:
            return "Claude Code isn't signed in on this Mac. Run `claude` in Terminal and sign in with your Claude account."
        case .claudeCodeLoginExpired:
            return "Claude Code's sign-in has expired. Run `claude` in Terminal once to renew it."
        case .claudeCodeRenewingLogin:
            return "Renewing your Claude Code sign-in. Try again in about 30 seconds."
        case .codexNotSignedIn:
            return "Codex isn't signed in on this Mac. Open Codex and sign in with ChatGPT."
        case .codexUsesAPIKey:
            return "Codex is signed in with an API key, not ChatGPT. Sign in to Codex with ChatGPT, or use the OpenAI model with your key."
        case .codexLoginExpired:
            return "Codex's sign-in has expired. Open Codex once to renew it."
        }
    }
}

// MARK: - Claude Code

struct ClaudeCodeCredentials: Equatable, Sendable {
    let accessToken: String
    let expiresAt: Date?

    /// Parses the JSON Claude Code keeps in its "Claude Code-credentials"
    /// Keychain item: `{"claudeAiOauth": {"accessToken": …, "expiresAt": <ms>}}`.
    static func parse(_ data: Data) -> ClaudeCodeCredentials? {
        struct Envelope: Decodable {
            struct OAuth: Decodable {
                let accessToken: String?
                let expiresAt: Double?
            }
            let claudeAiOauth: OAuth?
        }

        guard let oauth = (try? JSONDecoder().decode(Envelope.self, from: data))?.claudeAiOauth,
              let accessToken = oauth.accessToken,
              !accessToken.isEmpty else {
            return nil
        }

        return ClaudeCodeCredentials(
            accessToken: accessToken,
            expiresAt: oauth.expiresAt.map { Date(timeIntervalSince1970: $0 / 1000) }
        )
    }

    func isUsable(at now: Date, leeway: TimeInterval = 60) -> Bool {
        guard let expiresAt else { return true }
        return expiresAt.timeIntervalSince(now) > leeway
    }
}

enum HarnessLoginState: Equatable {
    case signedIn
    case renewing
    case expired
    case notSignedIn
}

actor ClaudeCodeLogin {
    static let shared = ClaudeCodeLogin()

    static let keychainService = "Claude Code-credentials"
    /// Claude Code only renews a token that is about to expire, so VoiceInk asks
    /// for a renewal inside this window rather than hours ahead.
    static let renewalWindow: TimeInterval = 4 * 60
    private static let minimumRenewalSpacing: TimeInterval = 120
    private static let renewalTimeout: TimeInterval = 120
    private static let keychainReadTimeout: TimeInterval = 3

    private let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "ClaudeCodeLogin")
    private var renewalTask: Task<Bool, Never>?
    private var lastRenewalAttempt: Date?

    var isRenewing: Bool { renewalTask != nil }

    /// True when the `claude` command is installed. Cheap enough for UI checks.
    nonisolated static func isInstalled() -> Bool {
        claudeExecutableURL() != nil
    }

    /// Reads Claude Code's saved sign-in through `/usr/bin/security`, the same
    /// tool Claude Code uses, so macOS does not ask VoiceInk for Keychain access.
    /// The read runs off the actor and is cut off after a few seconds, so a
    /// locked Keychain or an unanswered prompt cannot stall dictation start or
    /// the renewal loop; a read that times out counts as not signed in.
    /// Claude Code keeps its item under the macOS account name, so the read names
    /// it too: without `-a`, `security` returns whichever item with this service
    /// it finds first, which can be a stale one an older Claude Code left behind.
    func readCredentials() async -> ClaudeCodeCredentials? {
        let logger = logger
        guard let data = await Self.runCapturingOutput(
            executable: "/usr/bin/security",
            arguments: Self.keychainReadArguments(account: NSUserName()),
            timeout: Self.keychainReadTimeout,
            logger: logger
        ) else { return nil }

        let trimmed = Data(String(decoding: data, as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines).utf8)
        return ClaudeCodeCredentials.parse(trimmed)
    }

    nonisolated static func keychainReadArguments(account: String) -> [String] {
        ["find-generic-password", "-a", account, "-s", keychainService, "-w"]
    }

    /// Runs a command and returns its standard output, or nil when it cannot be
    /// started, exits unsuccessfully, or is still running after `timeout`
    /// seconds (in which case it is terminated).
    nonisolated static func runCapturingOutput(
        executable: String,
        arguments: [String],
        timeout: TimeInterval,
        logger: Logger? = nil
    ) async -> Data? {
        await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                let process = Process()
                process.executableURL = URL(fileURLWithPath: executable)
                process.arguments = arguments
                let output = Pipe()
                process.standardOutput = output
                process.standardError = FileHandle.nullDevice
                process.standardInput = FileHandle.nullDevice

                do {
                    try process.run()
                } catch {
                    logger?.error("Could not run \(executable, privacy: .public): \(error.localizedDescription, privacy: .public)")
                    continuation.resume(returning: nil)
                    return
                }

                let killer = DispatchWorkItem {
                    if process.isRunning { process.terminate() }
                }
                DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + timeout, execute: killer)

                let data = output.fileHandleForReading.readDataToEndOfFile()
                process.waitUntilExit()
                killer.cancel()
                continuation.resume(returning: process.terminationStatus == 0 ? data : nil)
            }
        }
    }

    func state(now: Date = Date()) async -> HarnessLoginState {
        guard let credentials = await readCredentials() else { return .notSignedIn }
        if credentials.isUsable(at: now) { return .signedIn }
        return isRenewing ? .renewing : .expired
    }

    /// Returns a usable access token for a dictation. Never waits for a renewal
    /// (which takes ~30 s); it starts one in the background and fails fast.
    func accessTokenForDictation(now: Date = Date()) async throws -> String {
        guard let credentials = await readCredentials() else {
            throw HarnessCredentialError.claudeCodeNotSignedIn
        }
        if credentials.isUsable(at: now) {
            return credentials.accessToken
        }

        guard Self.isInstalled() else {
            throw HarnessCredentialError.claudeCodeLoginExpired
        }
        startRenewal()
        throw HarnessCredentialError.claudeCodeRenewingLogin
    }

    /// Renews the sign-in when it is inside the renewal window and returns how
    /// long to wait before checking again.
    func maintain(now: Date = Date()) async -> TimeInterval {
        guard let credentials = await readCredentials() else { return 30 * 60 }
        guard let expiresAt = credentials.expiresAt else { return 60 * 60 }

        let remaining = expiresAt.timeIntervalSince(now)
        if remaining > Self.renewalWindow {
            return min(remaining - Self.renewalWindow, 30 * 60)
        }

        if let lastRenewalAttempt, now.timeIntervalSince(lastRenewalAttempt) < Self.minimumRenewalSpacing {
            return Self.minimumRenewalSpacing
        }

        _ = await renew()
        return 60
    }

    @discardableResult
    func renew() async -> Bool {
        if let renewalTask {
            return await renewalTask.value
        }

        lastRenewalAttempt = Date()
        let logger = logger
        let task = Task.detached(priority: .utility) {
            await Self.runRenewalCommand(logger: logger)
        }
        renewalTask = task
        let ranCleanly = await task.value
        renewalTask = nil

        var renewed = false
        if ranCleanly {
            renewed = await readCredentials()?.isUsable(at: Date()) ?? false
        }
        if renewed {
            logger.notice("Claude Code sign-in renewed")
        } else {
            logger.error("Claude Code sign-in renewal did not produce a usable token")
        }
        return renewed
    }

    private func startRenewal() {
        guard renewalTask == nil else { return }
        if let lastRenewalAttempt, Date().timeIntervalSince(lastRenewalAttempt) < Self.minimumRenewalSpacing {
            return
        }
        Task { await self.renew() }
    }

    /// `claude -p /usage` needs a valid sign-in but runs no model, so Claude
    /// Code renews its token under its own lock without spending usage.
    private static func runRenewalCommand(logger: Logger) async -> Bool {
        guard let executable = claudeExecutableURL() else { return false }

        let workingDirectory = AppStoragePaths.applicationSupportDirectory
            .appendingPathComponent("ClaudeCodeLogin", isDirectory: true)
        try? FileManager.default.createDirectory(at: workingDirectory, withIntermediateDirectories: true)

        let process = Process()
        process.executableURL = executable
        process.arguments = ["-p", "/usage"]
        process.currentDirectoryURL = workingDirectory
        process.environment = cleanEnvironment()
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice

        logger.notice("Asking Claude Code to renew its sign-in")
        return await withCheckedContinuation { continuation in
            process.terminationHandler = { finished in
                continuation.resume(returning: finished.terminationStatus == 0)
            }
            do {
                try process.run()
            } catch {
                process.terminationHandler = nil
                logger.error("Could not launch Claude Code: \(error.localizedDescription, privacy: .public)")
                continuation.resume(returning: false)
                return
            }
            DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + renewalTimeout) {
                if process.isRunning {
                    process.terminate()
                }
            }
        }
    }

    private nonisolated static func cleanEnvironment() -> [String: String] {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        var environment = [
            "HOME": home,
            "USER": NSUserName(),
            "LOGNAME": NSUserName(),
            "PATH": "\(home)/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            "TERM": "dumb",
            "LANG": "en_US.UTF-8",
        ]
        if let configDirectory = ProcessInfo.processInfo.environment["CLAUDE_CONFIG_DIR"], !configDirectory.isEmpty {
            environment["CLAUDE_CONFIG_DIR"] = configDirectory
        }
        return environment
    }

    nonisolated static func claudeExecutableURL() -> URL? {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let candidates = [
            "\(home)/.local/bin/claude",
            "\(home)/.claude/local/claude",
            "/opt/homebrew/bin/claude",
            "/usr/local/bin/claude",
            "\(home)/.bun/bin/claude",
            "\(home)/.npm-global/bin/claude",
        ]
        return candidates
            .first { FileManager.default.isExecutableFile(atPath: $0) }
            .map { URL(fileURLWithPath: $0) }
    }
}

/// Keeps Claude Code's short-lived (about 8 hours) sign-in fresh while Claude
/// Code is the selected dictation model, so a dictation never has to wait for
/// a renewal.
@MainActor
final class ClaudeCodeLoginKeeper {
    static let shared = ClaudeCodeLoginKeeper()

    private var isClaudeCodeSelected: () -> Bool = { false }
    private var loopTask: Task<Void, Never>?
    private var observers: [(NotificationCenter, NSObjectProtocol)] = []

    private init() {}

    func start(isClaudeCodeSelected: @escaping () -> Bool) {
        self.isClaudeCodeSelected = isClaudeCodeSelected
        guard observers.isEmpty else {
            refresh()
            return
        }

        let appCenter = NotificationCenter.default
        let workspaceCenter = NSWorkspace.shared.notificationCenter
        observers = [
            (appCenter, appCenter.addObserver(forName: .didChangeModel, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.refresh() }
            }),
            (workspaceCenter, workspaceCenter.addObserver(forName: NSWorkspace.didWakeNotification, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.refresh() }
            }),
        ]
        refresh()
    }

    private func refresh() {
        loopTask?.cancel()
        loopTask = nil
        guard isClaudeCodeSelected() else { return }

        loopTask = Task.detached(priority: .utility) {
            while !Task.isCancelled {
                let delay = await ClaudeCodeLogin.shared.maintain()
                try? await Task.sleep(nanoseconds: UInt64(max(delay, 30) * 1_000_000_000))
            }
        }
    }
}

// MARK: - Codex

struct CodexCredentials: Equatable, Sendable {
    let accessToken: String
    let accountID: String
    let expiresAt: Date?

    /// Parses Codex's `auth.json`. Only ChatGPT sign-ins carry the tokens the
    /// ChatGPT dictation service accepts.
    static func parse(_ data: Data) throws -> CodexCredentials {
        struct AuthFile: Decodable {
            struct Tokens: Decodable {
                let accessToken: String?
                let accountID: String?

                enum CodingKeys: String, CodingKey {
                    case accessToken = "access_token"
                    case accountID = "account_id"
                }
            }
            let authMode: String?
            let apiKey: String?
            let tokens: Tokens?

            enum CodingKeys: String, CodingKey {
                case authMode = "auth_mode"
                case apiKey = "OPENAI_API_KEY"
                case tokens
            }
        }

        guard let file = try? JSONDecoder().decode(AuthFile.self, from: data) else {
            throw HarnessCredentialError.codexNotSignedIn
        }

        guard let accessToken = file.tokens?.accessToken, !accessToken.isEmpty else {
            if file.authMode == "apikey" || !(file.apiKey ?? "").isEmpty {
                throw HarnessCredentialError.codexUsesAPIKey
            }
            throw HarnessCredentialError.codexNotSignedIn
        }

        let claims = jwtClaims(accessToken)
        let accountID = file.tokens?.accountID ?? claims?.auth?.chatgptAccountID
        guard let accountID, !accountID.isEmpty else {
            throw HarnessCredentialError.codexNotSignedIn
        }

        return CodexCredentials(
            accessToken: accessToken,
            accountID: accountID,
            expiresAt: claims?.exp.map { Date(timeIntervalSince1970: $0) }
        )
    }

    func isUsable(at now: Date, leeway: TimeInterval = 60) -> Bool {
        guard let expiresAt else { return true }
        return expiresAt.timeIntervalSince(now) > leeway
    }

    private struct Claims: Decodable {
        struct Auth: Decodable {
            let chatgptAccountID: String?

            enum CodingKeys: String, CodingKey {
                case chatgptAccountID = "chatgpt_account_id"
            }
        }
        let exp: Double?
        let auth: Auth?

        enum CodingKeys: String, CodingKey {
            case exp
            case auth = "https://api.openai.com/auth"
        }
    }

    private static func jwtClaims(_ token: String) -> Claims? {
        let parts = token.split(separator: ".")
        guard parts.count >= 2 else { return nil }
        var payload = String(parts[1])
            .replacingOccurrences(of: "-", with: "+")
            .replacingOccurrences(of: "_", with: "/")
        payload += String(repeating: "=", count: (4 - payload.count % 4) % 4)
        guard let data = Data(base64Encoded: payload) else { return nil }
        return try? JSONDecoder().decode(Claims.self, from: data)
    }
}

enum CodexLogin {
    static var authFileURL: URL {
        if let codexHome = ProcessInfo.processInfo.environment["CODEX_HOME"], !codexHome.isEmpty {
            return URL(fileURLWithPath: codexHome, isDirectory: true).appendingPathComponent("auth.json")
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".codex", isDirectory: true)
            .appendingPathComponent("auth.json")
    }

    /// True when Codex has saved a sign-in. Cheap enough for UI checks.
    static func hasStoredLogin() -> Bool {
        FileManager.default.fileExists(atPath: authFileURL.path)
    }

    /// Codex renews its own tokens (they last about 10 days), so VoiceInk only
    /// reads the file and reports when the token has run out.
    static func credentialsForDictation(now: Date = Date()) throws -> CodexCredentials {
        guard let data = try? Data(contentsOf: authFileURL) else {
            throw HarnessCredentialError.codexNotSignedIn
        }
        let credentials = try CodexCredentials.parse(data)
        guard credentials.isUsable(at: now) else {
            throw HarnessCredentialError.codexLoginExpired
        }
        return credentials
    }

    static func state(now: Date = Date()) -> HarnessLoginState {
        do {
            _ = try credentialsForDictation(now: now)
            return .signedIn
        } catch HarnessCredentialError.codexLoginExpired {
            return .expired
        } catch {
            return .notSignedIn
        }
    }
}
