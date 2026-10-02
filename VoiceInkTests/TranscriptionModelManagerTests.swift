import Foundation
import Testing
@testable import VoiceInk

@MainActor
struct TranscriptionModelManagerTests {
    @Test
    func selectsOpenAIAsDefaultWhenConfigured() {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let manager = TranscriptionModelManager(
            whisperModelManager: WhisperModelManager(),
            userDefaults: defaults,
            hasAPIKey: { $0.lowercased() == "openai" },
            isCohereDownloaded: { false }
        )

        manager.refreshAllAvailableModels()
        manager.loadCurrentTranscriptionModel()

        #expect(manager.currentTranscriptionModel?.name == "gpt-live-transcribe")
    }

    @Test
    func doesNotSelectOpenAIWithoutConfiguredKey() {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let manager = TranscriptionModelManager(
            whisperModelManager: WhisperModelManager(),
            userDefaults: defaults,
            hasAPIKey: { _ in false },
            isCohereDownloaded: { false }
        )

        manager.refreshAllAvailableModels()
        manager.loadCurrentTranscriptionModel()

        #expect(manager.currentTranscriptionModel == nil)
    }

    @Test
    func fallsBackToXAIWhenOpenAIIsNotConfigured() {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let manager = TranscriptionModelManager(
            whisperModelManager: WhisperModelManager(),
            userDefaults: defaults,
            hasAPIKey: { $0.lowercased() == "xai" },
            isCohereDownloaded: { false }
        )

        manager.refreshAllAvailableModels()
        manager.loadCurrentTranscriptionModel()

        #expect(manager.currentTranscriptionModel?.name == "xai-stt")
    }

    @Test
    func retiredProviderKeyDoesNotMakeAModelAvailable() {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let manager = TranscriptionModelManager(
            whisperModelManager: WhisperModelManager(),
            userDefaults: defaults,
            hasAPIKey: { $0.lowercased() == "cartesia" },
            isCohereDownloaded: { false }
        )

        manager.refreshAllAvailableModels()
        manager.loadCurrentTranscriptionModel()

        #expect(manager.currentTranscriptionModel == nil)
        #expect(manager.usableModels.isEmpty)
    }

    @Test
    func refreshReplacesAnUnavailableCurrentModelWithAUsableFallback() {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let fallback = CloudModel(
            name: "xai-stt",
            displayName: "xAI Speech-to-Text",
            description: "Fallback",
            provider: .xAI,
            speed: 1,
            accuracy: 1,
            isMultilingual: true,
            supportedLanguages: ["en": "English"]
        )
        let deletedModel = CloudModel(
            name: "deleted-custom-model",
            displayName: "Deleted Custom Model",
            description: "Removed",
            provider: .custom,
            speed: 1,
            accuracy: 1,
            isMultilingual: true,
            supportedLanguages: ["en": "English"]
        )
        let manager = TranscriptionModelManager(
            whisperModelManager: WhisperModelManager(),
            userDefaults: defaults,
            hasAPIKey: { $0.lowercased() == "xai" },
            isCohereDownloaded: { false },
            availableModels: { [fallback] }
        )

        manager.currentTranscriptionModel = deletedModel
        manager.refreshAllAvailableModels()

        #expect(manager.currentTranscriptionModel?.name == "xai-stt")
        #expect(defaults.string(forKey: "CurrentTranscriptionModel") == "xai-stt")
    }

    @Test
    func catalogContainsOnlyTheThreeRetainedModels() {
        #expect(PredefinedModels.models.map(\.name) == [
            "cohere-transcribe-03-2026-local", "gpt-live-transcribe", "xai-stt"
        ])
        #expect(PredefinedModels.models.map(\.provider) == [.cohereTranscribe, .openAI, .xAI])
    }

    @Test(arguments: ["ink-2", "apple-speech", "voxtral-mini-realtime-local", "old-custom-model"])
    func retiredSavedSelectionMigratesToDownloadedCohere(_ savedName: String) {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }
        defaults.set(savedName, forKey: "CurrentTranscriptionModel")
        let manager = TranscriptionModelManager(
            whisperModelManager: WhisperModelManager(),
            userDefaults: defaults,
            hasAPIKey: { _ in true },
            isCohereDownloaded: { true }
        )

        manager.loadCurrentTranscriptionModel()

        #expect(manager.currentTranscriptionModel?.name == "cohere-transcribe-03-2026-local")
        #expect(defaults.string(forKey: "CurrentTranscriptionModel") == "cohere-transcribe-03-2026-local")
    }

    @Test
    func retiredSavedSelectionFallsBackToConfiguredCloudWithoutCohere() {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }
        defaults.set("ink-2", forKey: "CurrentTranscriptionModel")
        let manager = TranscriptionModelManager(
            whisperModelManager: WhisperModelManager(),
            userDefaults: defaults,
            hasAPIKey: { $0.lowercased() == "openai" },
            isCohereDownloaded: { false }
        )

        manager.loadCurrentTranscriptionModel()

        #expect(manager.currentTranscriptionModel?.name == "gpt-live-transcribe")
        #expect(defaults.string(forKey: "CurrentTranscriptionModel") == "gpt-live-transcribe")
    }

    @Test(arguments: ["gpt-live-transcribe", "xai-stt"])
    func retainedSavedCloudSelectionIsPreserved(_ savedName: String) {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }
        defaults.set(savedName, forKey: "CurrentTranscriptionModel")
        let manager = TranscriptionModelManager(
            whisperModelManager: WhisperModelManager(),
            userDefaults: defaults,
            hasAPIKey: { _ in true },
            isCohereDownloaded: { true }
        )

        manager.loadCurrentTranscriptionModel()

        #expect(manager.currentTranscriptionModel?.name == savedName)
    }

    @Test
    func retiredModelCannotReplaceTheCurrentSelection() {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }
        let manager = TranscriptionModelManager(
            whisperModelManager: WhisperModelManager(),
            userDefaults: defaults,
            hasAPIKey: { _ in false },
            isCohereDownloaded: { true }
        )
        manager.loadCurrentTranscriptionModel()
        let retiredModel = CloudModel(
            name: "ink-2", displayName: "Ink 2", description: "Removed",
            provider: .cartesia, speed: 1, accuracy: 1,
            isMultilingual: false, supportedLanguages: ["en": "English"]
        )

        manager.setDefaultTranscriptionModel(retiredModel)

        #expect(manager.currentTranscriptionModel?.provider == .cohereTranscribe)
        #expect(defaults.string(forKey: "CurrentTranscriptionModel") == "cohere-transcribe-03-2026-local")
    }

    private func makeIsolatedDefaults() -> (UserDefaults, String) {
        let suiteName = "VoiceInk.TranscriptionModelManagerTests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defaults.removePersistentDomain(forName: suiteName)
        return (defaults, suiteName)
    }
}
