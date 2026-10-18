import SwiftUI

struct LanguageSelectionView: View {
    @ObservedObject var transcriptionModelManager: TranscriptionModelManager
    @AppStorage("SelectedLanguage") private var selectedLanguage: String = "en"
    @ObservedObject var whisperPrompt: WhisperPrompt

    private func updateLanguage(_ language: String) {
        // Update UI state - the UserDefaults updating is now automatic with @AppStorage
        selectedLanguage = language

        // Force the prompt to update for the new language
        whisperPrompt.updateTranscriptionPrompt()

        // Post notification for language change
        NotificationCenter.default.post(name: .languageDidChange, object: nil)
        NotificationCenter.default.post(name: .AppSettingsDidChange, object: nil)
    }

    // Function to check if current model is multilingual
    private func isMultilingualModel() -> Bool {
        guard let currentModel = transcriptionModelManager.currentTranscriptionModel else {
            return false
        }
        return currentModel.isMultilingualModel
    }

    private func defaultLanguage(for model: any TranscriptionModel) -> String {
        if model.supportedLanguages["en"] != nil {
            return "en"
        }

        return model.supportedLanguages.keys.sorted().first ?? "en"
    }

    private func ensureSupportedLanguageSelection() {
        guard let currentModel = transcriptionModelManager.currentTranscriptionModel else {
            return
        }

        guard currentModel.isMultilingualModel else {
            if selectedLanguage != "en" {
                updateLanguage("en")
            }
            return
        }

        if currentModel.supportedLanguages[selectedLanguage] == nil {
            updateLanguage(defaultLanguage(for: currentModel))
        }
    }

    var body: some View {
        languageSelectionSection
            .onAppear {
                ensureSupportedLanguageSelection()
            }
            .onChange(of: transcriptionModelManager.currentTranscriptionModel?.name) { _, _ in
                ensureSupportedLanguageSelection()
            }
    }
    
    private var languageSelectionSection: some View {
        HStack(spacing: 8) {
            Text("Language")
                .font(.system(size: 13, weight: .regular, design: .rounded))
                .fontWidth(.condensed)
                .foregroundStyle(.secondary)
            Spacer()

            if let currentModel = transcriptionModelManager.currentTranscriptionModel {
                if isMultilingualModel() {
                    Picker("", selection: $selectedLanguage) {
                        ForEach(
                            currentModel.supportedLanguages.sorted(by: {
                                if $0.key == "auto" { return true }
                                if $1.key == "auto" { return false }
                                return $0.value < $1.value
                            }), id: \.key
                        ) { key, value in
                            Text(value).tag(key)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(MenuPickerStyle())
                    .font(.system(size: 13, weight: .medium, design: .rounded))
                    .fontWidth(.condensed)
                    .controlSize(.small)
                    .fixedSize()
                    .onChange(of: selectedLanguage) { oldValue, newValue in
                        updateLanguage(newValue)
                    }
                } else {
                    Text("English")
                        .font(.system(size: 13, weight: .semibold, design: .rounded))
                        .fontWidth(.condensed)
                        .onAppear { updateLanguage("en") }
                }
            } else {
                Text("No model selected")
                    .font(.system(size: 13, weight: .regular, design: .rounded))
                    .fontWidth(.condensed)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 16)
        .frame(minHeight: 48)
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}
