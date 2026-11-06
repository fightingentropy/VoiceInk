import SwiftUI
import SwiftData
import KeyboardShortcuts
import LaunchAtLogin

struct SettingsView: View {
    @Environment(\.modelContext) private var modelContext
    @EnvironmentObject private var hotkeyManager: HotkeyManager
    @ObservedObject private var soundManager = SoundManager.shared
    @ObservedObject private var mediaController = MediaController.shared
    @ObservedObject private var playbackController = PlaybackController.shared
    @AppStorage("hasCompletedOnboarding") private var hasCompletedOnboarding = true
    @AppStorage("restoreClipboardAfterPaste") private var restoreClipboardAfterPaste = true
    @AppStorage("clipboardRestoreDelay") private var clipboardRestoreDelay = 2.0

    @State private var showResetOnboardingAlert = false
    @State private var isCustomCancelEnabled = KeyboardShortcuts.getShortcut(for: .cancelRecorder) != nil
    @State private var isCustomCancelExpanded = false
    @State private var isSoundFeedbackExpanded = false
    @State private var isMuteSystemExpanded = false
    @State private var isRestoreClipboardExpanded = false
    @State private var isPauseMediaExpanded = false
    @State private var isMaintenanceExpanded = false

    var body: some View {
        VStack(alignment: .leading, spacing: Spacing.section) {
            shortcutsSection
            recordingSection
            applicationSection
            maintenanceSection
        }
        .alert("Reset Onboarding", isPresented: $showResetOnboardingAlert) {
            Button("Cancel", role: .cancel) { }
            Button("Reset", role: .destructive) {
                DispatchQueue.main.async {
                    hasCompletedOnboarding = false
                }
            }
        } message: {
            Text("You'll see the introduction screens again the next time you launch the app.")
        }
    }

    private var shortcutsSection: some View {
        SettingsSection("Shortcuts") {
            SettingsRow(
                icon: "command",
                title: "Primary shortcut",
                subtitle: "Starts and stops the recorder from anywhere"
            ) {
                HStack(spacing: Spacing.s) {
                    hotkeyPicker(binding: $hotkeyManager.selectedHotkey1)
                    if hotkeyManager.selectedHotkey1 == .custom {
                        KeyboardShortcuts.Recorder(for: .toggleMiniRecorder)
                    }
                }
            }

            if hotkeyManager.selectedHotkey2 != .none {
                MonochromeDivider(inset: Spacing.iconRowInset)

                SettingsRow(
                    icon: "plus.square.on.square",
                    title: "Secondary shortcut",
                    subtitle: "A second key for the same action"
                ) {
                    HStack(spacing: Spacing.s) {
                        hotkeyPicker(binding: $hotkeyManager.selectedHotkey2)
                        if hotkeyManager.selectedHotkey2 == .custom {
                            KeyboardShortcuts.Recorder(for: .toggleMiniRecorder2)
                        }
                        Button {
                            withAnimation(.easeOut(duration: 0.16)) {
                                hotkeyManager.selectedHotkey2 = .none
                            }
                        } label: {
                            Image(systemName: "minus")
                        }
                        .buttonStyle(MonochromeIconButtonStyle())
                        .help("Remove secondary shortcut")
                    }
                }
            } else if hotkeyManager.selectedHotkey1 != .none {
                MonochromeDivider(inset: Spacing.iconRowInset)

                HStack {
                    Button {
                        withAnimation(.easeOut(duration: 0.16)) {
                            hotkeyManager.selectedHotkey2 = .rightOption
                        }
                    } label: {
                        Label("Add shortcut", systemImage: "plus")
                    }
                    .buttonStyle(.secondaryAction(size: .small))

                    Spacer()
                }
                .padding(.leading, Spacing.iconRowInset)
                .frame(minHeight: 52)
            }

            MonochromeDivider(inset: Spacing.iconRowInset)

            ExpandableSettingsRow(
                isExpanded: $isCustomCancelExpanded,
                isEnabled: $isCustomCancelEnabled,
                icon: "escape",
                label: "Custom cancel",
                subtitle: "Use your own shortcut to cancel a recording"
            ) {
                SettingsSubRow(title: "Shortcut") {
                    KeyboardShortcuts.Recorder(for: .cancelRecorder)
                }
            }
            .onChange(of: isCustomCancelEnabled) { _, isEnabled in
                if !isEnabled {
                    KeyboardShortcuts.setShortcut(nil, for: .cancelRecorder)
                    isCustomCancelExpanded = false
                }
            }
        }
    }

    private var recordingSection: some View {
        SettingsSection("Recording") {
            ExpandableSettingsRow(
                isExpanded: $isSoundFeedbackExpanded,
                isEnabled: $soundManager.isEnabled,
                icon: "speaker.wave.2",
                label: "Sound feedback",
                subtitle: "Play a sound when recording starts and stops"
            ) {
                CustomSoundSettingsView()
            }

            MonochromeDivider(inset: Spacing.iconRowInset)

            ExpandableSettingsRow(
                isExpanded: $isMuteSystemExpanded,
                isEnabled: $mediaController.isSystemMuteEnabled,
                icon: "speaker.slash",
                label: "Mute system audio",
                subtitle: "Silence other sounds while you dictate"
            ) {
                SettingsSubRow(title: "Resume delay") {
                    delayPicker(selection: $mediaController.audioResumptionDelay)
                }
            }

            MonochromeDivider(inset: Spacing.iconRowInset)

            ExpandableSettingsRow(
                isExpanded: $isRestoreClipboardExpanded,
                isEnabled: $restoreClipboardAfterPaste,
                icon: "doc.on.clipboard",
                label: "Restore clipboard",
                subtitle: "Put your previous clipboard back after pasting"
            ) {
                SettingsSubRow(title: "Restore after") {
                    Picker("Restore after", selection: $clipboardRestoreDelay) {
                        Text("250 ms").tag(0.25)
                        Text("500 ms").tag(0.5)
                        Text("1 sec").tag(1.0)
                        Text("2 sec").tag(2.0)
                        Text("3 sec").tag(3.0)
                        Text("4 sec").tag(4.0)
                        Text("5 sec").tag(5.0)
                    }
                    .labelsHidden()
                    .pickerStyle(.menu)
                    .fixedSize()
                }
            }

            MonochromeDivider(inset: Spacing.iconRowInset)

            ExpandableSettingsRow(
                isExpanded: $isPauseMediaExpanded,
                isEnabled: $playbackController.isPauseMediaEnabled,
                icon: "pause.circle",
                label: "Pause playing media",
                subtitle: "Pauses media during recording and resumes it afterwards"
            ) {
                SettingsSubRow(title: "Resume delay") {
                    delayPicker(selection: $mediaController.audioResumptionDelay)
                }
            }
        }
    }

    private var applicationSection: some View {
        SettingsSection("App") {
            SettingsRow(
                icon: "power",
                title: "Launch at login",
                subtitle: "Open VoiceInk automatically when you log in"
            ) {
                LaunchAtLogin.Toggle("Launch at login")
                    .labelsHidden()
                    .appSwitch()
            }

            MonochromeDivider(inset: Spacing.iconRowInset)

            SettingsRow(
                icon: "sparkles",
                title: "Onboarding",
                subtitle: "Show the welcome screens again on next launch"
            ) {
                Button("Reset") {
                    showResetOnboardingAlert = true
                }
                .buttonStyle(.secondaryAction(size: .small))
            }
        }
    }

    private var maintenanceSection: some View {
        SettingsSection("Maintenance") {
            Button {
                withAnimation(.easeOut(duration: 0.16)) {
                    isMaintenanceExpanded.toggle()
                }
            } label: {
                SettingsRow(
                    icon: "wrench.and.screwdriver",
                    title: "Backup & diagnostics",
                    subtitle: "Export or import settings, logs, and system info"
                ) {
                    Image(systemName: "chevron.forward")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(.tertiary)
                        .rotationEffect(.degrees(isMaintenanceExpanded ? 90 : 0))
                        .frame(width: 28, height: 28)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if isMaintenanceExpanded {
                VStack(alignment: .leading, spacing: 0) {
                    MonochromeDivider()

                    SettingsSubRow(title: "Settings backup") {
                        HStack(spacing: Spacing.s) {
                            Button("Export") {
                                ImportExportService.shared.exportSettings(
                                    hotkeyManager: hotkeyManager,
                                    mediaController: mediaController,
                                    playbackController: playbackController,
                                    soundManager: soundManager,
                                    modelContext: modelContext
                                )
                            }

                            Button("Import") {
                                ImportExportService.shared.importSettings(
                                    hotkeyManager: hotkeyManager,
                                    mediaController: mediaController,
                                    playbackController: playbackController,
                                    soundManager: soundManager,
                                    modelContext: modelContext
                                )
                            }
                        }
                        .buttonStyle(.secondaryAction(size: .small))
                    }

                    MonochromeDivider()

                    DiagnosticsSettingsView()
                }
                .padding(.leading, Spacing.iconRowInset)
                .padding(.bottom, Spacing.s)
            }
        }
    }

    private func hotkeyPicker(
        binding: Binding<HotkeyManager.HotkeyOption>
    ) -> some View {
        Picker("Shortcut", selection: binding) {
            ForEach(HotkeyManager.HotkeyOption.allCases, id: \.self) { option in
                Text(option.displayName).tag(option)
            }
        }
        .labelsHidden()
        .pickerStyle(.menu)
        .fixedSize()
    }

    private func delayPicker(
        selection: Binding<Double>
    ) -> some View {
        Picker("Resume delay", selection: selection) {
            Text("0 sec").tag(0.0)
            Text("1 sec").tag(1.0)
            Text("2 sec").tag(2.0)
            Text("3 sec").tag(3.0)
            Text("4 sec").tag(4.0)
            Text("5 sec").tag(5.0)
        }
        .labelsHidden()
        .pickerStyle(.menu)
        .fixedSize()
    }

}

struct ExpandableSettingsRow<Content: View>: View {
    @Binding var isExpanded: Bool
    @Binding var isEnabled: Bool
    var icon: String? = nil
    let label: String
    var subtitle: String? = nil
    var infoMessage: String? = nil
    @ViewBuilder let content: () -> Content

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            SettingsRow(icon: icon, title: label, subtitle: subtitle, infoMessage: infoMessage) {
                HStack(spacing: Spacing.s) {
                    Toggle(label, isOn: $isEnabled)
                        .labelsHidden()
                        .appSwitch()

                    Button {
                        guard isEnabled else { return }
                        withAnimation(.easeOut(duration: 0.16)) {
                            isExpanded.toggle()
                        }
                    } label: {
                        Image(systemName: "chevron.forward")
                            .rotationEffect(.degrees(isEnabled && isExpanded ? 90 : 0))
                    }
                    .buttonStyle(MonochromeIconButtonStyle())
                    .disabled(!isEnabled)
                    .help(isExpanded ? "Hide options" : "Show options")
                }
            }

            if isEnabled && isExpanded {
                VStack(alignment: .leading, spacing: 0) {
                    MonochromeDivider()
                    content()
                }
                .padding(.leading, icon == nil ? 0 : Spacing.iconRowInset)
                .padding(.bottom, Spacing.s)
                .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
        .onChange(of: isEnabled) { _, newValue in
            withAnimation(.easeOut(duration: 0.16)) {
                isExpanded = newValue
            }
        }
    }
}
