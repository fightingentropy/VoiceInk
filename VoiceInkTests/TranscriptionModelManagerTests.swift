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
            userDefaults: defaults,
            hasAPIKey: { $0.lowercased() == "openai" },
            isLocalModelDownloaded: { _ in false }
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
            userDefaults: defaults,
            hasAPIKey: { _ in false },
            isLocalModelDownloaded: { _ in false }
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
            userDefaults: defaults,
            hasAPIKey: { $0.lowercased() == "xai" },
            isLocalModelDownloaded: { _ in false }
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
            userDefaults: defaults,
            hasAPIKey: { $0.lowercased() == "cartesia" },
            hasHarnessLogin: { _ in false },
            isLocalModelDownloaded: { _ in false }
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
            provider: .openAI,
            speed: 1,
            accuracy: 1,
            isMultilingual: true,
            supportedLanguages: ["en": "English"]
        )
        let manager = TranscriptionModelManager(
            userDefaults: defaults,
            hasAPIKey: { $0.lowercased() == "xai" },
            isLocalModelDownloaded: { _ in false },
            availableModels: { [fallback] }
        )

        manager.currentTranscriptionModel = deletedModel
        manager.refreshAllAvailableModels()

        #expect(manager.currentTranscriptionModel?.name == "xai-stt")
        #expect(defaults.string(forKey: "CurrentTranscriptionModel") == "xai-stt")
    }

    @Test
    func catalogContainsTheRetainedAndHarnessModels() {
        #expect(PredefinedModels.models.map(\.name) == [
            "cohere-transcribe-2-local", "cohere-transcribe-2-nano-local", "gpt-live-transcribe", "xai-stt",
            "claude-code-voice", "codex-dictation"
        ])
        #expect(PredefinedModels.models.map(\.provider) == [
            .cohereTranscribe, .cohereTranscribe, .openAI, .xAI, .claudeCode, .codex
        ])
    }

    @Test(arguments: ["ink-2", "apple-speech", "voxtral-mini-realtime-local", "old-custom-model"])
    func retiredSavedSelectionMigratesToDownloadedCohere(_ savedName: String) {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }
        defaults.set(savedName, forKey: "CurrentTranscriptionModel")
        let manager = TranscriptionModelManager(
            userDefaults: defaults,
            hasAPIKey: { _ in true },
            isLocalModelDownloaded: { _ in true }
        )

        manager.loadCurrentTranscriptionModel()

        #expect(manager.currentTranscriptionModel?.name == "cohere-transcribe-2-local")
        #expect(defaults.string(forKey: "CurrentTranscriptionModel") == "cohere-transcribe-2-local")
    }

    @Test
    func retiredSavedSelectionFallsBackToConfiguredCloudWithoutCohere() {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }
        defaults.set("ink-2", forKey: "CurrentTranscriptionModel")
        let manager = TranscriptionModelManager(
            userDefaults: defaults,
            hasAPIKey: { $0.lowercased() == "openai" },
            isLocalModelDownloaded: { _ in false }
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
            userDefaults: defaults,
            hasAPIKey: { _ in true },
            isLocalModelDownloaded: { _ in true }
        )

        manager.loadCurrentTranscriptionModel()

        #expect(manager.currentTranscriptionModel?.name == savedName)
    }

    @Test
    func retiredModelCannotReplaceTheCurrentSelection() {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }
        let manager = TranscriptionModelManager(
            userDefaults: defaults,
            hasAPIKey: { _ in false },
            isLocalModelDownloaded: { _ in true }
        )
        manager.loadCurrentTranscriptionModel()
        let retiredModel = CloudModel(
            name: "ink-2", displayName: "Ink 2", description: "Removed",
            provider: .xAI, speed: 1, accuracy: 1,
            isMultilingual: false, supportedLanguages: ["en": "English"]
        )

        manager.setDefaultTranscriptionModel(retiredModel)

        #expect(manager.currentTranscriptionModel?.provider == .cohereTranscribe)
        #expect(defaults.string(forKey: "CurrentTranscriptionModel") == "cohere-transcribe-2-local")
    }

    @Test
    func nanoIsTheLocalFallbackWhenOnlyItIsDownloaded() {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }
        let manager = TranscriptionModelManager(
            userDefaults: defaults,
            hasAPIKey: { _ in true },
            isLocalModelDownloaded: { $0.name == PredefinedModels.cohereTranscribe2NanoModelName }
        )

        manager.loadCurrentTranscriptionModel()

        #expect(manager.currentTranscriptionModel?.name == "cohere-transcribe-2-nano-local")
        #expect(manager.usableModels.map(\.name).contains("cohere-transcribe-2-local") == false)
    }

    @Test(arguments: [false, true])
    func retiredLocalModelSelectionMovesToTheNewDefault(_ isReplacementDownloaded: Bool) {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }
        defaults.set("cohere-transcribe-03-2026-local", forKey: "CurrentTranscriptionModel")
        var downloadedModels: [String] = []
        let manager = TranscriptionModelManager(
            userDefaults: defaults,
            hasAPIKey: { _ in true },
            isLocalModelDownloaded: { _ in isReplacementDownloaded },
            downloadLocalModel: { downloadedModels.append($0.repositoryID) }
        )

        manager.loadCurrentTranscriptionModel()

        #expect(manager.currentTranscriptionModel?.name == "cohere-transcribe-2-local")
        #expect(defaults.string(forKey: "CurrentTranscriptionModel") == "cohere-transcribe-2-local")
        #expect(downloadedModels == (isReplacementDownloaded ? [] : [LocalCohereTranscribe2Configuration.standardRepository]))
    }

    @Test
    func savedSelectionOfAnUndownloadedLocalModelIsNotDownloadedAutomatically() {
        let (defaults, suiteName) = makeIsolatedDefaults()
        defer { defaults.removePersistentDomain(forName: suiteName) }
        defaults.set("cohere-transcribe-2-nano-local", forKey: "CurrentTranscriptionModel")
        var downloadCount = 0
        let manager = TranscriptionModelManager(
            userDefaults: defaults,
            hasAPIKey: { _ in false },
            isLocalModelDownloaded: { _ in false },
            downloadLocalModel: { _ in downloadCount += 1 }
        )

        manager.loadCurrentTranscriptionModel()

        #expect(manager.currentTranscriptionModel?.name == "cohere-transcribe-2-nano-local")
        #expect(downloadCount == 0)
    }

    private func makeIsolatedDefaults() -> (UserDefaults, String) {
        let suiteName = "VoiceInk.TranscriptionModelManagerTests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defaults.removePersistentDomain(forName: suiteName)
        return (defaults, suiteName)
    }
}
