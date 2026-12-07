import Foundation

enum AppDefaults {
    static func registerDefaults(clearingRemovedValues: Bool = true) {
        if clearingRemovedValues {
            clearRemovedFeatureValues(in: .standard)
        }

        UserDefaults.standard.register(defaults: [
            // Onboarding & General
            "hasCompletedOnboarding": false,

            // Clipboard
            "restoreClipboardAfterPaste": true,
            "clipboardRestoreDelay": 2.0,

            // Audio & Media
            "isSystemMuteEnabled": true,
            "audioResumptionDelay": 0.0,
            "isPauseMediaEnabled": false,
            "isSoundFeedbackEnabled": true,

            // Recording & Transcription
            "IsTextFormattingEnabled": true,
            "RemoveFillerWords": true,
            "ConvertSpokenPunctuation": true,
            "ConvertLiteralDictationTokens": true,
            "SelectedLanguage": "en",
            "AppendTrailingSpace": true,

            // Model
            "PrewarmModelOnWake": false,
            "LocalModelWarmRetentionSeconds": LocalModelWarmRetention.fiveMinutes.rawValue,
        ])
    }

    static func clearRemovedFeatureValues(in defaults: UserDefaults) {
        let keys = [
            "isAIEnhancementEnabled",
            "useClipboardContext",
            "useScreenCaptureContext",
            "customPrompts",
            "selectedPromptId",
            "selectedAIProvider",
            "OpenAISelectedModel",
            "isToggleEnhancementShortcutEnabled",
            "powerModeAutoRestoreEnabled",
            "powerModeUIFlag",
            "powerModeConfigurationsV2",
            "powerModeActiveSession.v1",
            "customPowerModeEmojis",
            "useAppleScriptPaste",
            "CustomVocabularyItems",
            "isMiddleClickToggleEnabled",
            "middleClickActivationDelay",
            "PasteLiveTranscriptImmediately",
            "RecorderType",
            "LocalVoxtralModelName",
            "LocalCohereTranscribeRepository",
            "LocalCohereTranscribeRevision",
            "CurrentModel",
            "IsTranscriptionCleanupEnabled",
            "TranscriptionRetentionMinutes",
            "IsAudioCleanupEnabled",
            "AudioRetentionPeriod",
            "HasMigratedDictionaryToSwiftData_v2",
            "APIKeyMigrationToKeychainCompleted_v2"
        ]

        for key in keys {
            defaults.removeObject(forKey: key)
        }
    }
}
