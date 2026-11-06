import SwiftUI
import AVFoundation
import Cocoa

@MainActor
final class PermissionManager: ObservableObject {
    @Published var audioPermissionStatus = AVCaptureDevice.authorizationStatus(for: .audio)
    @Published var isAccessibilityEnabled = false
    
    init() {
        // Start observing system events that might indicate permission changes
        setupNotificationObservers()
        
        // Initial permission checks
        checkAllPermissions()
    }
    
    
    deinit {
        NotificationCenter.default.removeObserver(self)
    }
    
    private func setupNotificationObservers() {
        // Only observe when app becomes active, as this is a likely time for permissions to have changed
        NotificationCenter.default.addObserver(
            self,
            selector: #selector(applicationDidBecomeActive),
            name: NSApplication.didBecomeActiveNotification,
            object: nil
        )
    }
    
    @objc private func applicationDidBecomeActive() {
        checkAllPermissions()
    }
    
    func checkAllPermissions() {
        checkAccessibilityPermissions()
        checkAudioPermissionStatus()
    }
    
    func checkAccessibilityPermissions() {
        let options = ["AXTrustedCheckOptionPrompt" as CFString: false] as CFDictionary
        isAccessibilityEnabled = AXIsProcessTrustedWithOptions(options)
    }
    
    func checkAudioPermissionStatus() {
        audioPermissionStatus = AVCaptureDevice.authorizationStatus(for: .audio)
    }
    
    func requestAudioPermission() {
        AVCaptureDevice.requestAccess(for: .audio) { [weak self] granted in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.audioPermissionStatus = granted ? .authorized : .denied
            }
        }
    }
    }

struct PermissionCard: View {
    let icon: String
    let title: String
    let description: String
    let isGranted: Bool
    let buttonTitle: String
    let buttonAction: () -> Void
    let checkPermission: () -> Void
    var infoTipMessage: String?
    @State private var isRefreshing = false

    var body: some View {
        HStack(alignment: .top, spacing: 14) {
            IconTile(systemName: isGranted ? "\(icon).fill" : icon, size: 36, isProminent: isGranted)

            VStack(alignment: .leading, spacing: Spacing.m) {
                RowLabel(
                    title: title,
                    subtitle: description,
                    infoMessage: infoTipMessage,
                    titleFont: .rowTitleEmphasized
                )

                if !isGranted {
                    Button(action: buttonAction) {
                        HStack(spacing: Spacing.xs) {
                            Text(buttonTitle)
                            Image(systemName: "arrow.right")
                                .font(.system(size: 11, weight: .bold))
                        }
                    }
                    .buttonStyle(.primaryAction(size: .small))
                }
            }

            Spacer(minLength: Spacing.l)

            // Status indicator with refresh
            HStack(spacing: Spacing.xs) {
                Button(action: {
                    withAnimation(.easeInOut(duration: 0.5)) {
                        isRefreshing = true
                    }
                    checkPermission()
                    
                    // Reset the animation after a delay
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
                        isRefreshing = false
                    }
                }) {
                    Image(systemName: "arrow.clockwise")
                        .rotationEffect(.degrees(isRefreshing ? 360 : 0))
                }
                .buttonStyle(MonochromeIconButtonStyle())
                .help("Check again")

                if isGranted {
                    StatusBadge(text: "Granted", systemImage: "checkmark", style: .positive)
                } else {
                    StatusBadge(text: "Not granted")
                }
            }
        }
        .padding(.vertical, Spacing.l)
    }
}

struct PermissionsView: View {
    @EnvironmentObject private var hotkeyManager: HotkeyManager
    @StateObject private var permissionManager = PermissionManager()
    
    var body: some View {
        VStack(alignment: .leading, spacing: Spacing.m) {
            SectionHeader(
                "Required access",
                subtitle: "\(grantedCount) of 3 ready. VoiceInk needs these to record and paste your dictation."
            )

            VStack(alignment: .leading, spacing: 0) {
                // Keyboard Shortcut Permission
                PermissionCard(
                    icon: "keyboard",
                    title: "Keyboard Shortcut",
                    description: "Set up a keyboard shortcut to use VoiceInk anywhere",
                    isGranted: hotkeyManager.selectedHotkey1 != .none,
                    buttonTitle: "Configure Shortcut",
                    buttonAction: {
                        NotificationCenter.default.post(
                            name: .navigateToDestination,
                            object: nil,
                            userInfo: ["destination": "Settings"]
                        )
                    },
                    // Granted state follows the hotkey manager directly.
                    checkPermission: {}
                )

                MonochromeDivider(inset: 50)

                // Audio Permission
                PermissionCard(
                    icon: "mic",
                    title: "Microphone Access",
                    description: "Allow VoiceInk to record your voice for transcription",
                    isGranted: permissionManager.audioPermissionStatus == .authorized,
                    buttonTitle: permissionManager.audioPermissionStatus == .notDetermined ? "Request Permission" : "Open System Settings",
                    buttonAction: {
                        if permissionManager.audioPermissionStatus == .notDetermined {
                            permissionManager.requestAudioPermission()
                        } else {
                            if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone") {
                                NSWorkspace.shared.open(url)
                            }
                        }
                    },
                    checkPermission: { permissionManager.checkAudioPermissionStatus() }
                )

                MonochromeDivider(inset: 50)

                // Accessibility Permission
                PermissionCard(
                    icon: "hand.raised",
                    title: "Accessibility Access",
                    description: "Allow VoiceInk to paste transcribed text directly at your cursor position",
                    isGranted: permissionManager.isAccessibilityEnabled,
                    buttonTitle: "Open System Settings",
                    buttonAction: {
                        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
                            NSWorkspace.shared.open(url)
                        }
                    },
                    checkPermission: { permissionManager.checkAccessibilityPermissions() },
                    infoTipMessage: "VoiceInk uses Accessibility permissions to paste the transcribed text directly into other applications at your cursor's position. This allows for a seamless dictation experience across your Mac."
                )
            }
            .padding(.horizontal, Spacing.card)
            .surfaceCard()
        }
        .onAppear {
            permissionManager.checkAllPermissions()
        }
    }

    private var grantedCount: Int {
        [
            hotkeyManager.selectedHotkey1 != .none,
            permissionManager.audioPermissionStatus == .authorized,
            permissionManager.isAccessibilityEnabled
        ]
        .filter { $0 }
        .count
    }
}

#Preview {
    PermissionsView()
} 
