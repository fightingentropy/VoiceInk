import Foundation
import Testing
@testable import VoiceInk

struct TranscriptionPipelineTests {
    @MainActor
    @Test
    func clipboardIsNotRestoredWhenAccessibilityBlocksThePaste() {
        #expect(CursorPaster.shouldRestoreClipboard(setting: true, accessibilityTrusted: true))
        #expect(!CursorPaster.shouldRestoreClipboard(setting: true, accessibilityTrusted: false))
        #expect(!CursorPaster.shouldRestoreClipboard(setting: false, accessibilityTrusted: true))
    }

    @Test
    func everyTranscriptionFailureProducesANotice() {
        #expect(
            TranscriptionPipeline.failureNotice(for: CloudTranscriptionError.missingAPIKey, cancelled: false)
                == "API key for this service is missing. Please configure it in the settings."
        )
        #expect(
            TranscriptionPipeline.failureNotice(
                for: CloudTranscriptionError.networkError(URLError(.notConnectedToInternet)),
                cancelled: false
            )?.hasPrefix("A network error occurred:") == true
        )
        #expect(
            TranscriptionPipeline.failureNotice(
                for: StreamingTranscriptionSessionError.liveTranscriptionFailed(
                    modelName: "Scribe",
                    reason: "socket closed"
                ),
                cancelled: false
            ) == "Scribe live transcription failed: socket closed"
        )
        #expect(
            TranscriptionPipeline.failureNotice(for: HarnessCredentialError.codexLoginExpired, cancelled: false)
                == HarnessCredentialError.codexLoginExpired.errorDescription
        )
    }

    @Test
    func failureNoticeIncludesTheRecoverySuggestion() {
        #expect(
            TranscriptionPipeline.failureNotice(for: VoiceInkEngineError.transcriptionFailed, cancelled: false)
                == "Failed to transcribe the audio. Check the default model and try again. "
                + "If the problem persists, try a different model."
        )
    }

    @Test
    func failureNoticeFallsBackWhenTheErrorHasNoDescription() {
        #expect(
            TranscriptionPipeline.failureNotice(for: BlankError(), cancelled: false)
                == "Transcription failed. Nothing was pasted."
        )
    }

    @Test
    func emptyTranscriptHasNothingToPaste() {
        #expect(!TranscriptionPipeline.hasTextToPaste(""))
        #expect(!TranscriptionPipeline.hasTextToPaste(" \n\t"))
        #expect(TranscriptionPipeline.hasTextToPaste("hello"))
    }

    @Test
    func cancellationProducesNoNotice() {
        #expect(TranscriptionPipeline.failureNotice(for: CancellationError(), cancelled: false) == nil)
        // A cancelled URLSession request reaches the pipeline as a wrapped
        // network error, not as a CancellationError.
        #expect(
            TranscriptionPipeline.failureNotice(
                for: CloudTranscriptionError.networkError(URLError(.cancelled)),
                cancelled: true
            ) == nil
        )
    }
}

private struct BlankError: LocalizedError {
    var errorDescription: String? { "  " }
}
