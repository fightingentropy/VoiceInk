import SwiftUI

struct ModelManagementView: View {
    @EnvironmentObject private var transcriptionModelManager: TranscriptionModelManager
    @StateObject private var whisperPrompt = WhisperPrompt()

    @State private var isShowingSettings = false
    
    // State for the unified alert
    @State private var isShowingDeleteAlert = false
    @State private var alertTitle = ""
    @State private var alertMessage = ""
    @State private var deleteActionClosure: () -> Void = {}

    var body: some View {
        VStack(alignment: .leading, spacing: Spacing.section) {
            modelPreferencesSection
            availableModelsSection
        }
        .alert(isPresented: $isShowingDeleteAlert) {
            Alert(
                title: Text(alertTitle),
                message: Text(alertMessage),
                primaryButton: .destructive(Text("Delete"), action: deleteActionClosure),
                secondaryButton: .cancel()
            )
        }
    }

    private var modelPreferencesSection: some View {
        SettingsSection("Dictation") {
            defaultModelSection

            MonochromeDivider(inset: Spacing.iconRowInset)

            languageSelectionSection
        }
    }

    private var defaultModelSection: some View {
        SettingsRow(
            icon: "waveform",
            title: "Default model",
            subtitle: "Used for every dictation"
        ) {
            Text(transcriptionModelManager.currentTranscriptionModel?.displayName ?? "No model selected")
                .font(.rowTitleEmphasized)
                .foregroundStyle(
                    transcriptionModelManager.currentTranscriptionModel == nil
                        ? MonochromeStyle.secondaryText
                        : MonochromeStyle.primaryText
                )
                .lineLimit(1)
        }
    }

    private var languageSelectionSection: some View {
        LanguageSelectionView(
            transcriptionModelManager: transcriptionModelManager,
            whisperPrompt: whisperPrompt
        )
    }
    
    private var availableModelsSection: some View {
        VStack(alignment: .leading, spacing: Spacing.m) {
            SectionHeader(title: isShowingSettings ? "Formatting" : "Available models") {
                Picker("View", selection: Binding(
                    get: { isShowingSettings },
                    set: { newValue in
                        withAnimation(.easeInOut(duration: 0.2)) {
                            isShowingSettings = newValue
                        }
                    }
                )) {
                    Text("Models").tag(false)
                    Text("Formatting").tag(true)
                }
                .labelsHidden()
                .pickerStyle(.segmented)
                .fixedSize()
            }

            if isShowingSettings {
                ModelSettingsView(whisperPrompt: whisperPrompt)
            } else {
                VStack(spacing: Spacing.m) {
                    ForEach(displayedModels, id: \.id) { model in
                        ModelCardRowView(
                            model: model,
                            isCurrent: transcriptionModelManager.currentTranscriptionModel?.name == model.name,
                            deleteAction: {
                                alertTitle = "Delete Model"
                                alertMessage = "Delete the local MLX model files for '\(model.displayName)'?"
                                deleteActionClosure = {
                                    guard let localModel = model as? LocalCohereTranscribeModel else { return }
                                    Task {
                                        await CohereTranscribeModelManager.shared.deleteManagedAssets(for: localModel.repositoryID)
                                        if transcriptionModelManager.currentTranscriptionModel?.name == model.name {
                                            transcriptionModelManager.clearCurrentTranscriptionModel()
                                        }
                                    }
                                }
                                isShowingDeleteAlert = true
                            },
                            setDefaultAction: {
                                transcriptionModelManager.setDefaultTranscriptionModel(model)
                            }
                        )
                    }
                }
            }
        }
    }

    private var displayedModels: [any TranscriptionModel] {
        let preferredOrder = [
            PredefinedModels.cohereTranscribe2ModelName,
            PredefinedModels.cohereTranscribe2NanoModelName,
            "gpt-live-transcribe",
            "xai-stt",
            "claude-code-voice",
            "codex-dictation"
        ]
        let currentModelName = transcriptionModelManager.currentTranscriptionModel?.name
        
        return transcriptionModelManager.allAvailableModels.sorted { model1, model2 in
            let isCurrent1 = model1.name == currentModelName
            let isCurrent2 = model2.name == currentModelName

            if isCurrent1 != isCurrent2 {
                return isCurrent1
            }

            let index1 = preferredOrder.firstIndex(of: model1.name) ?? Int.max
            let index2 = preferredOrder.firstIndex(of: model2.name) ?? Int.max
            
            if index1 != index2 {
                return index1 < index2
            }
            
            if model1.provider != model2.provider {
                return model1.provider.rawValue < model2.provider.rawValue
            }
            
            return model1.displayName.localizedStandardCompare(model2.displayName) == .orderedAscending
        }
    }
}
