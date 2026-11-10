import Foundation
import AppKit
import SwiftData
import os

/// Handles the full post-recording pipeline:
/// transcribe -> filter -> format -> word-replace -> paste/dismiss
@MainActor
class TranscriptionPipeline {
    private let modelContext: ModelContext
    private let serviceRegistry: TranscriptionServiceRegistry
    private let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "TranscriptionPipeline")

    init(
        modelContext: ModelContext,
        serviceRegistry: TranscriptionServiceRegistry
    ) {
        self.modelContext = modelContext
        self.serviceRegistry = serviceRegistry
    }

    /// Run the full pipeline for a given transcription record.
    /// - Parameters:
    ///   - audioURL: The recorded audio file.
    ///   - model: The transcription model to use.
    ///   - session: An active streaming session if one was prepared, otherwise nil.
    ///   - shouldCancel: Returns true if the user requested cancellation.
    ///   - onCleanup: Called when cancellation is detected to release model resources.
    ///   - onDismiss: Called at the end to dismiss the recorder panel.
    func run(
        audioURL: URL,
        model: any TranscriptionModel,
        session: TranscriptionSession?,
        shouldCancel: () -> Bool,
        onCleanup: @escaping () async -> Void,
        onDismiss: @escaping () async -> Void
    ) async {
        defer {
            let discarded = EphemeralTranscriptionPolicy.discardRecording(at: audioURL)
            if discarded {
                logger.notice("Discarded the temporary recording")
            } else if FileManager.default.fileExists(atPath: audioURL.path) {
                logger.error("Could not discard the temporary recording")
            }
        }

        if shouldCancel() {
            await onCleanup()
            return
        }

        Task {
            let isSystemMuteEnabled = UserDefaults.standard.bool(forKey: "isSystemMuteEnabled")
            if isSystemMuteEnabled {
                try? await Task.sleep(nanoseconds: 200_000_000)
            }
            SoundManager.shared.playStopSound()
        }

        var finalPastedText: String?

        logger.notice("🔄 Starting transcription...")

        do {
            var text: String
            if let session {
                text = try await session.transcribe(audioURL: audioURL)
            } else {
                text = try await serviceRegistry.transcribe(audioURL: audioURL, model: model)
            }
            logger.notice("📝 Transcript received (\(text.count, privacy: .public) characters)")
            text = TranscriptionOutputFilter.filter(text)
            logger.notice("📝 Output filter completed (\(text.count, privacy: .public) characters)")

            if shouldCancel() { await onCleanup(); return }

            text = text.trimmingCharacters(in: .whitespacesAndNewlines)

            if UserDefaults.standard.bool(forKey: "IsTextFormattingEnabled") {
                text = WhisperTextFormatter.format(text)
                logger.notice("📝 Transcript formatting completed")
            }

            let frontmostAppContext = Self.frontmostAppContext()

            if UserDefaults.standard.bool(forKey: "ConvertSpokenPunctuation") {
                text = SpokenPunctuationFormatter.apply(text, frontmostAppContext: frontmostAppContext)
                logger.notice("📝 Spoken punctuation conversion completed")
            }

            if UserDefaults.standard.bool(forKey: "ConvertLiteralDictationTokens") {
                text = DictationLiteralFormatter.apply(text, frontmostAppContext: frontmostAppContext)
                logger.notice("📝 Literal dictation conversion completed")
            }

            text = WordReplacementService.shared.applyReplacements(to: text, using: modelContext)
            logger.notice("📝 Word replacement completed")
            finalPastedText = text

        } catch is CancellationError {
            logger.notice("Transcription cancelled")
            await onCleanup()
            return
        } catch {
            let errorDescription = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
            let recoverySuggestion = (error as? LocalizedError)?.recoverySuggestion ?? ""
            let fullErrorText = recoverySuggestion.isEmpty ? errorDescription : "\(errorDescription) \(recoverySuggestion)"
            logger.error("❌ Transcription failed: \(fullErrorText, privacy: .public)")
            // Nothing is pasted after a failure, so say why. Otherwise the
            // panel just closes and the dictation is lost without a word.
            if let notice = Self.failureNotice(for: error, cancelled: shouldCancel()) {
                NotificationManager.shared.showNotification(title: notice, type: .error, duration: 5)
            }
        }

        if shouldCancel() { await onCleanup(); return }

        if let textToPaste = finalPastedText, Self.hasTextToPaste(textToPaste) {
            try? await Task.sleep(nanoseconds: 50_000_000)
            if shouldCancel() {
                await onCleanup()
                return
            }

            let appendSpace = UserDefaults.standard.bool(forKey: "AppendTrailingSpace")
            var pasteText = textToPaste + (appendSpace ? " " : "")
            if UserDefaults.standard.bool(forKey: "ConvertLiteralDictationTokens") {
                pasteText = DictationLiteralFormatter.applyTerminalLiteralAutocompleteSpacing(
                    pasteText,
                    frontmostAppContext: Self.frontmostAppContext()
                )
            }
            CursorPaster.pasteAtCursor(pasteText)
        }

        await onDismiss()
        logger.notice("Transcription completed without history persistence")
    }

    /// An empty or whitespace-only transcript (silence, an accidental hotkey
    /// tap) has nothing to paste. Pasting it would type a stray trailing space
    /// and overwrite the user's clipboard.
    nonisolated static func hasTextToPaste(_ text: String) -> Bool {
        !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    /// The message to show when transcription fails, or nil when the user
    /// cancelled. A cancelled request can surface as a wrapped network error
    /// rather than a CancellationError, so the cancel flag is checked too.
    nonisolated static func failureNotice(for error: Error, cancelled: Bool) -> String? {
        if cancelled || error is CancellationError { return nil }

        let localized = error as? LocalizedError
        let description = (localized?.errorDescription ?? error.localizedDescription)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let suggestion = (localized?.recoverySuggestion ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let notice = [description, suggestion].filter { !$0.isEmpty }.joined(separator: " ")
        return notice.isEmpty ? "Transcription failed. Nothing was pasted." : notice
    }

    /// Gating haystack for app-aware formatting rules: app name plus bundle
    /// ID, because some bundle IDs don't contain the product name (Cursor is
    /// com.todesktop.230313mzl4w4u92, ChatGPT is com.openai.chat).
    nonisolated private static func frontmostAppContext() -> String? {
        guard let app = NSWorkspace.shared.frontmostApplication else { return nil }
        return [app.localizedName, app.bundleIdentifier].compactMap { $0 }.joined(separator: " ")
    }
}
