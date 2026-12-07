import Foundation
import SwiftUI
import os

@MainActor
class TranscriptionModelManager: ObservableObject {
    private static let preferredDefaultModelNames = [
        PredefinedModels.cohereTranscribe2ModelName,
        PredefinedModels.cohereTranscribe2NanoModelName,
        "gpt-live-transcribe",
        "xai-stt"
    ]

    /// Saved selections of models that were replaced, mapped to their successor.
    static let retiredModelReplacements = [
        "cohere-transcribe-03-2026-local": PredefinedModels.defaultLocalModelName
    ]

    @Published var currentTranscriptionModel: (any TranscriptionModel)?
    @Published var allAvailableModels: [any TranscriptionModel]

    private var cohereAvailabilityObserverTask: Task<Void, Never>?
    private let userDefaults: UserDefaults
    private let hasAPIKey: (String) -> Bool
    private let hasHarnessLogin: (ModelProvider) -> Bool
    private let isLocalModelDownloaded: (LocalCohereTranscribeModel) -> Bool
    private let downloadLocalModel: (LocalCohereTranscribeModel) -> Void
    private let availableModels: () -> [any TranscriptionModel]

    private let logger = Logger(subsystem: "com.fightingentropy.voiceink", category: "TranscriptionModelManager")

    init(
        userDefaults: UserDefaults = .standard,
        hasAPIKey: @escaping (String) -> Bool = { provider in
            APIKeyManager.shared.hasAPIKey(forProvider: provider)
        },
        hasHarnessLogin: @escaping (ModelProvider) -> Bool = { provider in
            switch provider {
            case .claudeCode:
                return ClaudeCodeLogin.isInstalled()
            case .codex:
                return CodexLogin.hasStoredLogin()
            default:
                return false
            }
        },
        isLocalModelDownloaded: @escaping (LocalCohereTranscribeModel) -> Bool = { model in
            CohereTranscribeModelManager.shared.isModelDownloaded(for: model.repositoryID)
        },
        downloadLocalModel: @escaping (LocalCohereTranscribeModel) -> Void = { model in
            // A test host shares the installed app's model folder.
            guard !KeychainService.isHostingTests() else { return }
            Task { await CohereTranscribeModelManager.shared.downloadModelIfNeeded(model.repositoryID) }
        },
        availableModels: @escaping () -> [any TranscriptionModel] = { PredefinedModels.models }
    ) {
        self.userDefaults = userDefaults
        self.hasAPIKey = hasAPIKey
        self.hasHarnessLogin = hasHarnessLogin
        self.isLocalModelDownloaded = isLocalModelDownloaded
        self.downloadLocalModel = downloadLocalModel
        self.availableModels = availableModels
        self.allAvailableModels = availableModels()

        cohereAvailabilityObserverTask = Task { [weak self] in
            for await _ in NotificationCenter.default.notifications(named: .cohereTranscribeAvailabilityDidChange) {
                guard !Task.isCancelled else { break }
                await MainActor.run {
                    self?.refreshAllAvailableModels()
                }
            }
        }
    }

    // MARK: - Computed: usable models

    var usableModels: [any TranscriptionModel] {
        allAvailableModels.filter { model in
            switch model.provider {
            case .cohereTranscribe:
                return (model as? LocalCohereTranscribeModel).map(isLocalModelDownloaded) ?? false
            case .openAI, .xAI:
                return hasAPIKey(model.provider.apiKeyProviderName)
            case .claudeCode, .codex:
                return hasHarnessLogin(model.provider)
            }
        }
    }

    // MARK: - Model loading from UserDefaults

    func loadCurrentTranscriptionModel() {
        guard var savedModelName = userDefaults.string(forKey: "CurrentTranscriptionModel") else {
            selectPreferredDefaultModelIfNeeded()
            return
        }

        let replacementModelName = Self.retiredModelReplacements[savedModelName]
        if let replacementModelName {
            logger.notice("Moving the saved model selection from retired \(savedModelName, privacy: .public) to \(replacementModelName, privacy: .public)")
            savedModelName = replacementModelName
            userDefaults.set(replacementModelName, forKey: "CurrentTranscriptionModel")
        }

        guard let savedModel = allAvailableModels.first(where: { $0.name == savedModelName }) else {
            currentTranscriptionModel = nil
            userDefaults.removeObject(forKey: "CurrentTranscriptionModel")
            selectPreferredDefaultModelIfNeeded()
            return
        }

        currentTranscriptionModel = savedModel

        // The installed app removes the retired model's files at launch, so
        // fetch its replacement to keep dictating locally.
        if replacementModelName != nil,
           let localModel = savedModel as? LocalCohereTranscribeModel,
           !isLocalModelDownloaded(localModel) {
            logger.notice("Downloading \(localModel.displayName, privacy: .public) to replace the retired local model")
            downloadLocalModel(localModel)
        }
    }

    // MARK: - Set default model

    func setDefaultTranscriptionModel(_ model: any TranscriptionModel) {
        guard let availableModel = allAvailableModels.first(where: {
            $0.name == model.name && $0.provider == model.provider
        }) else { return }
        setDefaultTranscriptionModel(
            availableModel,
            previousModelName: currentTranscriptionModel?.name
        )
    }

    private func setDefaultTranscriptionModel(
        _ model: any TranscriptionModel,
        previousModelName: String?
    ) {
        self.currentTranscriptionModel = model
        userDefaults.set(model.name, forKey: "CurrentTranscriptionModel")

        postModelChange(previousModelName: previousModelName, newModelName: model.name)
    }

    // MARK: - Refresh all available models

    func refreshAllAvailableModels() {
        let currentModelName = currentTranscriptionModel?.name
        allAvailableModels = availableModels()

        if let currentName = currentModelName,
           let updatedModel = allAvailableModels.first(where: { $0.name == currentName }) {
            setDefaultTranscriptionModel(updatedModel, previousModelName: currentName)
        } else if let currentModelName {
            if let fallbackModel = preferredDefaultModel() {
                setDefaultTranscriptionModel(
                    fallbackModel,
                    previousModelName: currentModelName
                )
            } else {
                currentTranscriptionModel = nil
                userDefaults.removeObject(forKey: "CurrentTranscriptionModel")
                postModelChange(previousModelName: currentModelName, newModelName: nil)
            }
        }
    }

    // MARK: - Clear current model

    func clearCurrentTranscriptionModel() {
        let previousModelName = currentTranscriptionModel?.name
        currentTranscriptionModel = nil
        userDefaults.removeObject(forKey: "CurrentTranscriptionModel")
        postModelChange(previousModelName: previousModelName, newModelName: nil)
    }

    private func postModelChange(previousModelName: String?, newModelName: String?) {
        var userInfo: [String: Any] = [:]
        if let previousModelName {
            userInfo["previousModelName"] = previousModelName
        }
        if let newModelName {
            userInfo["modelName"] = newModelName
        }

        NotificationCenter.default.post(
            name: .didChangeModel,
            object: nil,
            userInfo: userInfo.isEmpty ? nil : userInfo
        )
        NotificationCenter.default.post(name: .AppSettingsDidChange, object: nil)
    }

    deinit {
        cohereAvailabilityObserverTask?.cancel()
    }

    private func selectPreferredDefaultModelIfNeeded() {
        guard currentTranscriptionModel == nil else { return }

        if let preferredModel = preferredDefaultModel() {
            setDefaultTranscriptionModel(preferredModel)
        }
    }

    private func preferredDefaultModel() -> (any TranscriptionModel)? {
        for preferredName in Self.preferredDefaultModelNames {
            if let preferredModel = usableModels.first(where: { $0.name == preferredName }) {
                return preferredModel
            }
        }
        return nil
    }
}
