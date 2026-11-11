import SwiftUI
import AppKit

// MARK: - Cloud Model Card View
struct CloudModelCardView: View {
    let model: CloudModel
    let isCurrent: Bool
    var setDefaultAction: () -> Void
    
    @EnvironmentObject private var transcriptionModelManager: TranscriptionModelManager
    @State private var isExpanded = false
    @State private var apiKey = ""
    @State private var isKeySaved = false
    @State private var isConfiguredState: Bool = false
    @State private var harnessState: HarnessLoginState?

    private var isConfigured: Bool {
        APIKeyManager.shared.hasAPIKey(forProvider: providerKey)
    }

    private var usesHarnessLogin: Bool {
        model.provider.usesHarnessLogin
    }

    private var providerKey: String {
        model.provider.apiKeyProviderName
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Main card content
            HStack(alignment: .top, spacing: Spacing.l) {
                VStack(alignment: .leading, spacing: Spacing.s) {
                    headerSection
                    metadataSection
                    descriptionSection
                    ModelMetricsRow(speed: model.speed, accuracy: model.accuracy)
                        .padding(.top, Spacing.xxs)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                
                actionSection
            }
            .padding(Spacing.card)
            
            // Expandable configuration section
            if isExpanded {
                MonochromeDivider()
                    .padding(.horizontal, Spacing.card)
                
                configurationSection
                    .padding(Spacing.card)
            }
        }
        .surfaceCard(isSelected: isCurrent)
        .onAppear {
            if usesHarnessLogin {
                refreshHarnessState()
            } else {
                loadSavedAPIKey()
                isConfiguredState = isConfigured
            }
        }
    }
    
    private var headerSection: some View {
        ModelCardHeader(title: model.displayName) {
            statusBadge
        }
    }
    
    @ViewBuilder
    private var statusBadge: some View {
        if usesHarnessLogin, !isCurrent {
            StatusBadge(
                text: harnessStatusText,
                systemImage: harnessState == .signedIn ? "checkmark" : nil,
                style: harnessState == .signedIn ? .positive : .neutral
            )
        } else if isCurrent {
            StatusBadge(text: "Default", systemImage: "checkmark", style: .prominent)
        } else if isConfiguredState {
            StatusBadge(text: "Configured", style: .positive)
        } else {
            StatusBadge(text: "Setup Required")
        }
    }
    
    private var metadataSection: some View {
        HStack(spacing: Spacing.l) {
            ModelMetaLabel(text: model.provider.rawValue, systemImage: usesHarnessLogin ? "terminal" : "cloud")
            ModelMetaLabel(text: model.language, systemImage: "globe")
        }
    }
    
    private var descriptionSection: some View {
        ModelDescriptionText(text: model.description)
    }
    
    private var actionSection: some View {
        HStack(spacing: Spacing.xs) {
            if isCurrent {
                EmptyView()
            } else if isConfiguredState {
                Button("Set as Default", action: setDefaultAction)
                    .buttonStyle(.primaryAction(size: .small))
            } else {
                Button(action: {
                    withAnimation(.interpolatingSpring(stiffness: 170, damping: 20)) {
                        isExpanded.toggle()
                    }
                }) {
                    Label(isExpanded ? "Close" : "Configure", systemImage: isExpanded ? "chevron.up" : "gearshape")
                }
                .buttonStyle(.secondaryAction(size: .small))
            }
            
            if isConfiguredState && !usesHarnessLogin {
                ModelOverflowMenu {
                    Button {
                        clearAPIKey()
                    } label: {
                        Label("Remove API Key", systemImage: "trash")
                    }
                }
            }
        }
    }
    
    @ViewBuilder
    private var configurationSection: some View {
        if usesHarnessLogin {
            harnessConfigurationSection
        } else {
            apiKeyConfigurationSection
        }
    }

    private var harnessConfigurationSection: some View {
        VStack(alignment: .leading, spacing: Spacing.m) {
            HStack(spacing: Spacing.m) {
                IconTile(systemName: "terminal")

                Text("Uses your \(model.provider.rawValue) sign-in")
                    .font(.rowTitleEmphasized)
                    .foregroundStyle(MonochromeStyle.primaryText)
            }

            Text(LocalizedStringKey(harnessSetupInstructions))
                .font(.rowDetail)
                .foregroundStyle(MonochromeStyle.secondaryText)
                .lineSpacing(2)
                .fixedSize(horizontal: false, vertical: true)

            Button(action: refreshHarnessState) {
                Label("Check Again", systemImage: "arrow.clockwise")
            }
            .buttonStyle(.secondaryAction(size: .small))
        }
    }

    private var harnessSetupInstructions: String {
        switch model.provider {
        case .claudeCode:
            return "Install Claude Code, run `claude` in Terminal and sign in with your Claude account. VoiceInk reads that sign-in from your Keychain and asks Claude Code to renew it when it runs out; it never changes it."
        case .codex:
            return "Open Codex (or run `codex login`) and sign in with ChatGPT. VoiceInk reads that sign-in from ~/.codex/auth.json and never changes it."
        default:
            return ""
        }
    }

    private var harnessStatusText: String {
        switch harnessState {
        case .signedIn:
            return "Signed In"
        case .renewing:
            return "Renewing Sign-In"
        case .expired:
            return "Sign-In Expired"
        case .notSignedIn:
            return "Not Signed In"
        case nil:
            return "Checking…"
        }
    }

    private func refreshHarnessState() {
        let provider = model.provider
        Task {
            let state: HarnessLoginState
            switch provider {
            case .claudeCode:
                state = await ClaudeCodeLogin.shared.state()
            default:
                state = CodexLogin.state()
            }
            harnessState = state
            // An expired Claude Code sign-in is renewable, so it still counts
            // as set up; the dictation path renews it in the background.
            isConfiguredState = state != .notSignedIn

            if provider == .claudeCode, state == .expired {
                harnessState = .renewing
                let renewed = await ClaudeCodeLogin.shared.renew()
                harnessState = renewed ? .signedIn : .expired
            }
        }
    }

    private var apiKeyConfigurationSection: some View {
        VStack(alignment: .leading, spacing: Spacing.m) {
            Text("API Key")
                .font(.rowTitleEmphasized)
                .foregroundStyle(MonochromeStyle.primaryText)
            
            HStack(spacing: Spacing.s) {
                SecureField("Enter your \(model.provider.rawValue) API key", text: $apiKey)
                    .appTextField()
                
                Button(action: saveAPIKey) {
                    Label("Save", systemImage: isKeySaved ? "checkmark" : "checkmark.shield")
                }
                .buttonStyle(.primaryAction)
                .disabled(apiKey.isEmpty)
            }
            
            if isKeySaved {
                Label("API key saved", systemImage: "checkmark.circle.fill")
                    .font(.rowDetail)
                    .foregroundStyle(MonochromeStyle.secondaryText)
            }
        }
    }
    
    private func loadSavedAPIKey() {
        if let savedKey = APIKeyManager.shared.getAPIKey(forProvider: providerKey) {
            apiKey = savedKey
            isKeySaved = true
        }
    }
    
    private func saveAPIKey() {
        guard !apiKey.isEmpty else { return }

        // On failure the keychain error is already shown; keep the card unsaved.
        guard APIKeyManager.shared.saveAPIKey(apiKey, forProvider: providerKey) else { return }
        isKeySaved = true
        isConfiguredState = true

        withAnimation(.easeInOut(duration: 0.3)) {
            isExpanded = false
        }
    }
    
    private func clearAPIKey() {
        // On failure the keychain error is already shown and the key is still
        // in use; keep the card showing it as saved.
        guard APIKeyManager.shared.deleteAPIKey(forProvider: providerKey) else { return }
        apiKey = ""
        isKeySaved = false
        isConfiguredState = false

        // If this model is currently the default, clear it
        if isCurrent {
            Task {
                await MainActor.run {
                    transcriptionModelManager.clearCurrentTranscriptionModel()
                }
            }
        }

        withAnimation(.easeInOut(duration: 0.3)) {
            isExpanded = false
        }
    }
}
